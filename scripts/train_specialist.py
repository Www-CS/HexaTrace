"""Train the binary HWT/HLT specialist using a fixed router and official training data."""
import argparse
import gc
import os
import random
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
from src.paths import WORK,configuration
from prepare import SPLIT_SHA
BASE=WORK/"router"

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoTokenizer, XLMRobertaConfig, set_seed
from src.common.config import load_config
from src.common.data import load_records
from src.inputs.processor import encode_batch, encode_texts
from src.learning.strategy import XLMRobertaForTaskClassification, load_model
from src.training import trainer
from scripts.evaluate import calculate_metrics
from src.routing import (read, record, require, sha, route, tune, get_validation, compare,
                     display, SEED, BINARY_LABELS, THRESHOLDS)

TRAIN=WORK/"train.jsonl"
DEV=WORK/"validation.jsonl"
MAXLEN = 512
BATCH = 4
ACCUM = 8
EPOCHS = 3
PRETRAINED_HASH = "6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb"


def index_groups(records):
    table = {}
    for i,r in enumerate(records):
        pair = table.setdefault(r["group_id"], {})
        require(r["label"] not in pair, "Duplicate group member")
        pair[r["label"]] = i
    require(all(set(x)=={0,1,2} for x in table.values()), "Incomplete triples")
    return table


def binary_training(rows, groups):
    # Exclude original label 1. Only the specialist uses internal label 1 for HLT.
    return [dict(text=rows[group[k]]["text"], label=k//2)
            for group in groups.values() for k in (0,2)]


class PairSampler:
    def __init__(self, size):
        require(size > 0 and size % BATCH == 0 and BATCH % 2 == 0,"Incomplete pairs")
        self.size, self.epoch = size, 0

    def __len__(self):
        return self.size//BATCH

    def __iter__(self):
        order = list(range(self.size//2))
        random.Random(SEED+self.epoch).shuffle(order)
        self.epoch += 1
        for start in range(0,len(order),BATCH//2):
            yield [2*j+k for j in order[start:start+BATCH//2] for k in (0,1)]


def prepare():
    require(all(sha(WORK/(k+".jsonl"))==v for k,v in SPLIT_SHA.items()),"Split mismatch")
    ref = read(BASE/"run_config.json")
    hashes = ref["data_sha256"]
    for file, key in [(TRAIN,"train"),(DEV,"validation"),(HERE/"evaluate.py","evaluator")]:
        require(sha(file)==hashes[key],f"File changed: {key}")
    for f in [SRC/"learning/strategy.py",SRC/"inputs/processor.py",SRC/"training/trainer.py"]:
        require(sha(f)==ref["code_sha256"][f.name],"Changed training dependency: "+f.name)
    cfg = configuration()
    saved = load_config(BASE/"config.yaml")
    require(all(cfg[k]==saved[k] for k in ("input","learning","training")), "Configuration changed")
    pretrained = Path(cfg["model"]["pretrained_dir"])
    require(sha(pretrained/"model.safetensors")==PRETRAINED_HASH,"Wrong pretrained weights")
    require(sha(pretrained/"tokenizer.json")=="a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c",
            "Wrong pretrained tokenizer")
    require(cfg["input"]=={"max_length":MAXLEN} and cfg["learning"]["loss"]=="cross_entropy"
            and cfg["learning"]["class_weights"] is None, "Wrong input or loss")
    cfg["training"].update(batch_size=BATCH,gradient_accumulation_steps=ACCUM,epochs=EPOCHS)
    trainer.validate_config(cfg["training"])
    train,dev=load_records(TRAIN),load_records(DEV)
    train_g,dev_g=index_groups(train),index_groups(dev)
    require((len(train_g),len(dev_g))==(15360,1920) and train_g.keys().isdisjoint(dev_g),
            "Train/validation size or overlap failure")
    binary=binary_training(train,train_g)
    require(len(binary)==30720 and all(r['label']==i%2 for i,r in enumerate(binary)),
            "Unexpected binary training rows")
    validation=get_validation(WORK, dev, hashes["validation"])
    print("PASS: 15360 train groups, 1920 validation groups, no overlap")
    print("PASS: frozen router validation gate and labels reproduced")
    print("Stage 2: 15360 HWT + 15360 HLT, no LGT training rows")
    return cfg,hashes,binary,dev,validation


def binary_config(config):
    config.num_labels=2
    config.id2label=BINARY_LABELS.copy()
    config.label2id={v:k for k,v in BINARY_LABELS.items()}
    config.classifier_head="mlp"
    config.classifier_hidden_size=256
    config.classifier_dropout=0.1
    config.problem_type="single_label_classification"
    config.task_model="specialist_binary"
    config.task_input_config={"max_length":MAXLEN}
    config.external_label_ids=[0,2]
    return config


def new_model(path):
    config=binary_config(AutoConfig.from_pretrained(path,local_files_only=True))
    model,info=XLMRobertaForTaskClassification.from_pretrained(
        path,config=config,local_files_only=True,use_safetensors=True,output_loading_info=True)
    require(set(info["missing_keys"])=={"classifier."+k for k in ("dense.weight","dense.bias",
            "out_proj.weight","out_proj.bias")} and not info["mismatched_keys"],"Unexpected base model loading")
    return model


@torch.inference_mode()
def predict_margins(net,tok,rows,indices,first,device):
    # Indexing uses router predictions only. Ground truth never decides who is sent to stage 2.
    net.eval()
    require(net.config.id2label==BINARY_LABELS and net.config.external_label_ids==[0,2],
            "Wrong stage 2 checkpoint")
    pos=np.flatnonzero(first[indices]!=1)
    margins=np.zeros(len(indices),dtype=np.float64)
    for i in range(0,len(pos),BATCH):
        b=pos[i:i+BATCH]
        texts=[rows[j]["text"] for j in indices[b]]
        inp=encode_texts(texts,tok,net.config.task_input_config)
        z=net(**{k:v.to(device) for k,v in inp.items()}).logits.float().cpu().numpy().astype(np.float64)
        require(z.shape==(len(b),2) and np.isfinite(z).all(),"Invalid binary scores")
        margins[b]=z[:,1]-z[:,0]
    return margins


def compare_run(dest,validation,hashes):
    meta=read(dest/"run_config.json")
    require(meta["experiment"]=="specialist" and meta["stage1_sha256"]==read(BASE/"run_config.json")["checkpoint_sha256"]
            and meta["data_sha256"]==hashes and meta["global_step"]==2880,"Incompatible run")
    require(sha(dest/"checkpoint/model.safetensors")==meta["checkpoint_sha256"]
            and sha(dest/"validation_scores.npz")==meta["scores_sha256"],"Checkpoint or scores changed")
    y,first,ids,masks=validation
    with np.load(dest/"validation_scores.npz",allow_pickle=False) as f:
        margins=f["margins"]
        require(np.array_equal(first,f["first"]) and np.array_equal(f["group_ids"],ids)
                and np.array_equal(f["labels"],y),"Validation order changed")
    cal=masks["calibration"]
    t,scores=tune(y[cal],first[cal],margins[cal])
    lock=dict(threshold=t,grid=THRESHOLDS,calibration_scores=scores,seed=SEED,
              rule="If router predicts LGT keep 1. Otherwise output 2 if binary z1-z0 > t else 0.",
              stage1_sha256=read(BASE/"run_config.json")["checkpoint_sha256"],checkpoint_sha256=meta["checkpoint_sha256"],
              scores_sha256=meta["scores_sha256"],validation_sha256=hashes["validation"])
    record(dest/"threshold.json",lock)
    result,preds=compare(validation,margins,t,calculate_metrics)
    for key,file in [("specialist_raw","predictions.jsonl"),("specialist_cal","calibrated_predictions.jsonl")]:
        content="".join('{"label": '+str(int(k))+'}\n' for k in preds[key])
        path=dest/file
        if not path.exists():
            with path.open("x",encoding="utf8",newline="\n") as f: f.write(content)
        require(path.read_text(encoding="utf8")==content,"Saved labels changed")
    record(dest/"metrics.json",result["full"]["specialist_raw"])
    record(dest/"calibrated_metrics.json",result["full"]["specialist_cal"])
    record(dest/"comparison.json",dict(threshold=t,best_step=meta["best_step"],splits=result))
    display(result,t)
    print("PASS: specialist report complete",dest/"comparison.json")


def check(prepared):
    cfg,_,binary,dev,validation=prepared
    sampler=PairSampler(len(binary))
    for _ in range(3):
        batches=list(sampler)
        require(sorted(i for b in batches for i in b)==list(range(len(binary))),"Sampler coverage")
        require(all(b[1]==b[0]+1 and b[3]==b[2]+1 and b[0]%2==b[2]%2==0 for b in batches),
                "Broken training pair")
    require(binary_training([{"text":"human"},{"text":"pure_ai"},{"text":"edited"}],
              {"g":{0:0,1:1,2:2}})==[{"text":"human","label":0},{"text":"edited","label":1}],
            "Binary mapping failed")
    require(route([1,1,2,0,0],[-9,9,0,.2,.201],.2).tolist()==[1,1,0,0,2],"Gate or tie failure")
    require(tune(np.array([0,1,2]),np.array([0,1,0]),np.array([-2,0,2]))[0]==0.0,"Tie rule")
    y,first,ids,masks=validation
    replay=np.where(first==2,1.,-1.)
    obj,preds=compare(validation,replay,0.,calculate_metrics)
    require(np.array_equal(preds["specialist_cal"],first) and
            obj["review"]["specialist_cal"]["macro_f1"]==obj["review"]["router_cal"]["macro_f1"],"router report replay failed")
    # Only a synthetic gradient check, no optimizer steps and no production weights updated.
    set_seed(SEED)
    tiny=XLMRobertaForTaskClassification(binary_config(XLMRobertaConfig(
        vocab_size=40,hidden_size=24,num_hidden_layers=1,num_attention_heads=4,intermediate_size=32)))
    test=tiny(input_ids=torch.tensor([[0,5,2],[0,9,2]]),labels=torch.tensor([0,1]))
    test.loss.backward()
    require(test.logits.shape==(2,2) and tiny.classifier.out_proj.weight.grad.norm().item()>0,
            "Binary head check failed")
    tok=AutoTokenizer.from_pretrained(cfg["model"]["pretrained_dir"],local_files_only=True)
    sample=encode_batch(binary[:4],tok,cfg["input"])
    require(sample["labels"].tolist()==[0,1,0,1] and sample["input_ids"].shape[1]<=512,"Tokenizer")
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False),
            "Native CUDA BF16 required")
    print("PASS: binary labels, 3 sampling epochs, gradient, fixed LGT gate, review split and metrics")
    print("PASS: specialist check complete. No training started.",torch.cuda.get_device_name())


def fit(dest,prepared,pilot,low_memory):
    cfg,hashes,binary,dev,validation=prepared
    y,first,ids,masks=validation
    t=cfg["training"].copy()
    indices=np.flatnonzero(masks["calibration"])
    if pilot:
        binary=binary[:96]
        chosen=np.unique(ids[indices])[:16]
        indices=np.flatnonzero(np.isin(ids,chosen))
        t.update(epochs=1,evals_per_epoch=1)
    preset=Path(cfg["model"]["pretrained_dir"])
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False),
            "CUDA and native BF16 required")
    device=torch.device("cuda")
    steps=len(binary)//(BATCH*ACCUM)*t["epochs"]
    require(steps==(3 if pilot else 2880),"Wrong training schedule")
    print(f"specialist | train={len(binary)} binary | selection={len(indices)} three-class | 4 x 8 | {steps} updates")
    print("Training only the binary specialist. The router is not loaded onto the GPU.",flush=True)
    start=perf_counter()
    set_seed(SEED)
    tok=AutoTokenizer.from_pretrained(preset,local_files_only=True)
    net=new_model(preset).to(device)
    if low_memory:
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    collate=partial(encode_batch,tokenizer=tok,config=cfg["input"])
    loader=DataLoader(binary,batch_sampler=PairSampler(len(binary)),collate_fn=collate)
    meta=dict(experiment="specialist",pilot=pilot,seed=SEED,training=t,stage1_sha256=read(BASE/"run_config.json")["checkpoint_sha256"],
              pretrained_sha256=PRETRAINED_HASH,pretrained_dir=str(preset),stage1_step=read(BASE/"run_config.json")["best_step"],
              data_sha256=hashes,train_samples=len(binary),selection_samples=len(indices),
              binary_output=[0,2],max_length=MAXLEN,objective="binary CE, paired HWT and HLT",
              selection="raw routed 3-class Macro-F1 on calibration only; earliest best",
              low_memory=low_memory,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
              code_sha256={p.name:sha(p) for p in [HERE/"train_specialist.py",SRC/"routing.py",
                SRC/"training/trainer.py",SRC/"learning/strategy.py",SRC/"inputs/processor.py"]})
    dest.mkdir(parents=True,exist_ok=False)
    record(dest/"start.json",meta)
    def validate(model):
        margin=predict_margins(model,tok,dev,indices,first,device)
        pred=route(first[indices],margin,0.0)
        return calculate_metrics(y[indices].tolist(),pred.tolist())

    history=trainer.fit(net,loader,device,t,cfg["learning"],validate)
    require(len(history)==t["epochs"]*t["evals_per_epoch"] and history[-1]["global_step"]==steps and
            history[-1]["train_samples"]==len(binary)*t["epochs"],"Incomplete training")
    record(dest/"training_log.json",history)
    best=max(history,key=lambda x:x["validation_macro_f1"])
    print("Best step",best["global_step"],"raw selection Macro-F1",best["validation_macro_f1"])
    ck=dest/"checkpoint"
    sample_idx=indices[first[indices]!=1][:8]
    require(len(sample_idx)>0,"Stage 2 received no examples")
    expected=predict_margins(net,tok,dev,sample_idx,first,device)
    net.save_pretrained(ck,safe_serialization=True)
    tok.save_pretrained(ck)
    del net,loader
    gc.collect()
    torch.cuda.empty_cache()
    restored=load_model(ck).to(device).eval()
    tok2=AutoTokenizer.from_pretrained(ck,local_files_only=True)
    actual=predict_margins(restored,tok2,dev,sample_idx,first,device)
    np.testing.assert_allclose(expected,actual,rtol=1e-5,atol=1e-5)
    # Use identical minibatch boundaries when reproducing the selection score.
    margins=np.zeros(len(y),dtype=np.float64)
    margins[indices]=predict_margins(restored,tok2,dev,indices,first,device)
    p=route(first[indices],margins[indices],0.)
    m=calculate_metrics(y[indices].tolist(),p.tolist())
    require(abs(m["macro_f1"]-best["validation_macro_f1"])<1e-10,"Checkpoint reload mismatch")
    require(np.array_equal(p==1,first[indices]==1),"LGT decisions changed")
    print("PASS: binary training, three-class routing, best checkpoint reload")
    if pilot:
        return
    print("Scoring 960 review groups. No more optimizer steps.",flush=True)
    review=np.flatnonzero(masks["review"])
    margins[review]=predict_margins(restored,tok2,dev,review,first,device)
    with (dest/"validation_scores.npz").open("xb") as f:
        np.savez_compressed(f,margins=margins,first=first,labels=y,group_ids=ids)
    meta.update(best_step=best["global_step"],global_step=steps,best_epoch=best["epoch"],
                checkpoint_sha256=sha(ck/"model.safetensors"),scores_sha256=sha(dest/"validation_scores.npz"),
                peak_reserved_gib=max(r["peak_memory_reserved_bytes"] for r in history)/2**30,
                elapsed_seconds=perf_counter()-start)
    meta["files"]={p.name:sha(p) for p in ck.iterdir() if p.is_file() and p.name!="model.safetensors"}
    record(dest/"run_config.json",meta)
    compare_run(dest,validation,hashes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","pilot","train","report"))
    parser.set_defaults(low_memory=False)
    a=parser.parse_args()
    dest=WORK/"specialist"
    if a.action=="train" and dest.exists():
        raise SystemExit(f"Existing output preserved: {dest}. Use report for completed runs.")
    if a.action=="report":
        require((dest/"run_config.json").is_file(),"Missing completed run: "+str(dest))
    prepared=prepare()
    if a.action=="check":
        check(prepared)
    elif a.action=="pilot":
        with TemporaryDirectory(dir=WORK,prefix="pilot_") as tmp:
            fit(Path(tmp)/"run",prepared,True,a.low_memory)
        print("PASS: specialist pilot complete, debug metrics only")
    elif a.action=="report":
        compare_run(dest,prepared[3],prepared[1])
    else:
        print("Output:",dest)
        fit(dest,prepared,False,a.low_memory)


if __name__=="__main__":
    main()
