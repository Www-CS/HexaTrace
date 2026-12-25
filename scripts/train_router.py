"""Three-class router with weighted cross-entropy and triplet loss."""
import argparse
import gc
import hashlib
import json
import math
import os
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
from src.paths import ROOT,WORK,configuration
from prepare import SPLIT_SHA, SELECTED_SHA, selected_hash
CANDIDATES=WORK/"weights.json"

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, set_seed
from src.common.config import get_device
from src.common.constants import LABELS
from src.common.data import load_records, write_labels
from src.common.evaluation import predict, evaluate
from src.learning import strategy
from src.inputs import processor
from src.training import trainer
from src.triplets import PairBatches, require, selftest, group_index, MARGIN, WEIGHT
from src.weighting import BOOST, WeightedWindows, objective, sample_weights, test_weights
from scripts import calibrate as compare


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def setup():
    cfg = configuration()
    t = cfg["training"]
    require(cfg["runtime"]["seed"] == 42 and cfg["input"] == {"max_length": 512}
            and cfg["learning"]["classifier_head"] == "mlp" and cfg["learning"]["loss"] == "cross_entropy"
            and t["precision"] == "bf16" and t["epochs"] == 3 and t["evals_per_epoch"] == 2
            and t["learning_rate"] == 2e-5, "Unexpected shared config")
    data = cfg["data"]
    require(t["batch_size"]==6 and t["gradient_accumulation_steps"]==5 and
            WEIGHT==0.1 and MARGIN==0.2, "Unexpected router settings")
    h = {k: sha(Path(data[key])) for k, key in
         [("train","train_file"),("validation","validation_file"),("evaluator","evaluator")]}
    require(all(h[k]==v for k,v in SPLIT_SHA.items()),"Split fingerprint mismatch")
    train, dev = (load_records(Path(data[k])) for k in ("train_file","validation_file"))
    tg, vg = group_index(train), group_index(dev)
    require(tg.keys().isdisjoint(vg), "Overlapping train and validation groups")
    require((len(train),len(dev)) == (46080,5760), "Unexpected size")
    require((Path(cfg["model"]["pretrained_dir"])/"model.safetensors").is_file(), "Missing pretrained model")
    print(f"Groups: {len(tg)} train, {len(vg)} validation, overlap 0. SHA256 verified.")
    spec=read(CANDIDATES)
    selected=set(spec["weight_candidates"])
    excluded=set(spec["identical_input"])|set(spec["identical_after_clean_casefold"])
    require(selected_hash(selected)==SELECTED_SHA and len(selected)==1508 and len(excluded)==29 and not selected&excluded and
            (selected|excluded)<=set(tg) and selected.isdisjoint(vg),"Candidate group mismatch")
    require(int((sample_weights(train,selected)>1).sum())==3016, "Expected 3016 boosted examples")
    print("PASS: 1508 training groups, 3016 boosted HWT/HLT texts per epoch, zero validation overlap")
    return cfg, h, train, dev, selected


def pilot_data(train,dev,selected):
    keys=list(group_index(train))
    pick=set([k for k in keys if k in selected][:5]+[k for k in keys if k not in selected][:25])
    hold=set(list(group_index(dev))[:16])
    return ([r for r in train if r['group_id'] in pick],[r for r in dev if r['group_id'] in hold])


def fit(dest, args, prepared):
    cfg, h, train, dev, selected = prepared
    pilot = args.action == "pilot"
    weight = WEIGHT
    seed = cfg["runtime"]["seed"]
    t = cfg["training"]
    gold = Path(cfg["data"]["validation_file"])
    evaluator = Path(cfg["data"]["evaluator"])
    device = get_device("cuda")
    if pilot:
        train, dev = pilot_data(train,dev,selected)
        t.update(epochs=1, evals_per_epoch=1)
    dest.mkdir(exist_ok=False, parents=True)
    if pilot:
        gold = dest/"pilot_labels.jsonl"
        write_labels(gold, [r["label"] for r in dev])
    cfg["runtime"]["output_dir"] = str(dest)
    (dest/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False), encoding="utf-8")
    start = perf_counter()
    set_seed(seed)
    pretrained = Path(cfg["model"]["pretrained_dir"])
    tok = AutoTokenizer.from_pretrained(pretrained, local_files_only=True)
    model = strategy.build_model(pretrained, cfg["learning"]).to(device)
    model.config.task_input_config = dict(cfg["input"])
    model.config.task_max_length = cfg["input"]["max_length"]
    model.config.task_learning_config = dict(cfg["learning"])
    if args.low_memory:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    collate = partial(processor.encode_batch, tokenizer=tok, config=cfg["input"])
    def grouped(rows):
        require([r["label"] for r in rows] == [0,1,2]*2, "Unexpected training batch")
        return dict(collate(rows),ce_weight=sample_weights(rows,selected))
    batches = DataLoader(train, batch_sampler=PairBatches(train,seed), collate_fn=grouped)
    loader = WeightedWindows(batches,t["gradient_accumulation_steps"])
    val = DataLoader(dev, batch_size=6, shuffle=False, collate_fn=collate)
    steps = math.ceil(len(loader)/5)*t["epochs"]
    meta = dict(experiment="router", pilot=pilot, boosted_groups=5 if pilot else len(selected),
                candidate_sha256=sha(CANDIDATES), boosted_labels=[0,2], boost=BOOST,
                seed=seed, gpu_name=torch.cuda.get_device_name(), data_sha256=h,
                versions={"torch":str(torch.__version__),"python":sys.version.split()[0]},
                train_samples=len(train), validation_samples=len(dev), effective_batch_size=30,
                sampler="two_complete_groups", triplet_margin=MARGIN, triplet_weight=weight,
                low_memory=args.low_memory, objective="weighted CE / sum of weights per optimizer step + weight * cosine_triplet",
                code_sha256={p.name:sha(p) for p in [HERE/"train_router.py",SRC/"weighting.py",HERE/"calibrate.py",SRC/"triplets.py",
                    SRC/"learning/strategy.py",SRC/"training/trainer.py",SRC/"inputs/processor.py"]})
    save(dest/"start.json",meta)
    print(f"{meta['experiment']} | train={len(train)} validation={len(dev)} | 6 x 5 | {steps} updates")
    print(f"Weighted CE (x{BOOST} for selected HWT/HLT) + {weight} * triplet, margin={MARGIN}, BF16, 512 tokens | {device}",flush=True)
    if pilot:
        # Test that the training logit path matches the normal inference head with dropout off.
        mb = next(iter(DataLoader(train, batch_sampler=PairBatches(train,seed), collate_fn=grouped)))
        mb = {k:v.to(device) for k,v in mb.items() if k!="ce_weight"}
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(objective(model,dict(mb,ce_weight=torch.ones(6,device=device)),0.)[0],
                                       model(**mb).loss)
        model.train()
    totals = torch.zeros(3,device=device)
    components = []
    seen = 0
    def joint(current,batch,_):
        nonlocal seen
        loss, parts = objective(current,batch,weight)
        seen += len(batch["labels"])
        totals.add_(parts * len(batch["labels"]))
        return loss
    def validate(current):
        nonlocal seen
        if seen:
            ce, trip, active = (totals / seen).tolist()
            components.append(dict(samples=seen, ce=ce, triplet=trip, active_fraction=active))
            print(f"CE={ce:.6f}, triplet={trip:.6f}, active={active:.1%}",flush=True)
            totals.zero_()
            seen = 0
        preds,loss = predict(current,val,device,with_loss=True)
        require(len(preds)==len(dev), "Validation count mismatch")
        write_labels(dest/"predictions.jsonl",preds)
        metrics = evaluate(evaluator,gold,dest/"predictions.jsonl",dest/"metrics.json")
        return {**metrics,"validation_loss":loss}
    # Only swap this Python process's loss callback. No changes to shared files.
    with patch.object(strategy,"compute_loss",joint):
        history = trainer.fit(model,loader,device,t,cfg["learning"],validate)
    require(len(components)==len(history)==t["epochs"]*t["evals_per_epoch"] and
            history[-1]["global_step"]==steps and history[-1]["train_samples"]==len(train)*t["epochs"],
            "Incomplete training history")
    meta['boosted_text_visits']=loader.boosted
    require(loader.boosted==2*meta['boosted_groups']*t['epochs'],"Incomplete weighting coverage")
    print("PASS: boosted HWT/HLT sample visits",loader.boosted)
    require(components[0]["triplet"]>0, "Contrastive objective inactive from the beginning")
    for row,comp in zip(history,components):
        row["loss_components"]=comp
        require(abs(row["mean_loss"]-comp["ce"]-weight*comp["triplet"])<.0002, "Loss mismatch")
    save(dest/"training_log.json",history)
    best=max(history,key=lambda r:r["validation_macro_f1"])
    model.eval()
    sample=[r["text"] for r in dev[:3]]
    def logits(net,tokenizer):
        batch=processor.encode_texts(sample,tokenizer,net.config.task_input_config)
        with torch.inference_mode():
            return net(**{k:v.to(device) for k,v in batch.items()}).logits.cpu()
    expected=logits(model,tok)
    ck=dest/"checkpoint"
    model.save_pretrained(ck)
    tok.save_pretrained(ck)
    del model,loader
    gc.collect()
    torch.cuda.empty_cache()
    restored=strategy.load_model(ck).to(device).eval()
    require(restored.config.id2label==LABELS,"Labels changed after reload")
    tok2=AutoTokenizer.from_pretrained(ck,local_files_only=True)
    torch.testing.assert_close(expected,logits(restored,tok2))
    chunks=[]
    def capture(net,inputs,output):
        chunks.append(output.logits.detach().float().cpu().numpy())
    hook=restored.register_forward_hook(capture)
    try:
        final=validate(restored)
    finally:
        hook.remove()
    require(abs(final["macro_f1"]-best["validation_macro_f1"])<1e-9,"Checkpoint score mismatch")
    z=np.concatenate(chunks)
    require(z.shape==(len(dev),3) and np.isfinite(z).all(),"Unexpected validation logits")
    require(z.argmax(1).tolist()==[r['label'] for r in compare.rows(dest/'predictions.jsonl')],"Prediction mismatch")
    with (dest/'validation_logits.npz').open('xb') as f:np.savez_compressed(f,z=z)
    meta.update(checkpoint_sha256=sha(ck/'model.safetensors'),logits_sha256=sha(dest/'validation_logits.npz'))
    meta.update(best_step=best["global_step"],best_epoch=best["epoch"],global_step=steps,
                elapsed_seconds=perf_counter()-start,
                peak_reserved_gib=max(r["peak_memory_reserved_bytes"] for r in history)/2**30)
    meta["files"]={p.name:sha(p) for p in ck.iterdir() if p.is_file() and p.name!="model.safetensors"}
    save(dest/"run_config.json",meta)
    print("PASS: router weighted training, ordered validation, best checkpoint reload",flush=True)
    if not pilot:
        compare.report(dest,ROOT,dev,h)


def check(prepared):
    cfg,h,train,dev,candidates=prepared
    selftest(train)
    test_weights()
    subset,small=pilot_data(train,dev,candidates)
    require(len(subset)==90 and len(small)==48 and int((sample_weights(subset,candidates)>1).sum())==10,
            "Pilot composition failed")
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False),
            "Native CUDA BF16 unavailable")
    print("PASS: CUDA BF16 available,",torch.cuda.get_device_name())
    print("PASS: router check complete. No training started.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","pilot","train","report"))
    parser.set_defaults(low_memory=False)
    args=parser.parse_args()
    dest=WORK/"router"
    if args.action=="train" and dest.exists():
        raise SystemExit(f"Refusing overwrite: {dest}. For a completed run use report.")
    prepared=setup()
    if args.action=="check":check(prepared)
    elif args.action=="pilot":
        with TemporaryDirectory(prefix="pilot_",dir=WORK) as tmp:
            fit(Path(tmp)/"run",args,prepared)
        print("PASS: router pilot complete, debug metrics only")
    elif args.action=="report":
        require((dest/"run_config.json").is_file(),f"No completed run at {dest}")
        compare.report(dest,ROOT,prepared[3],prepared[1])
    else:
        print("Saving to:",dest)
        fit(dest,args,prepared)


if __name__=="__main__":
    main()
