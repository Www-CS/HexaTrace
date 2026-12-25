"""HexaTrace offline inference for AIGCTrustDetect Track 1, Test Phase. Python 3.11."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("HEXATRACE_WORK", HERE/"work")).resolve()
N = 1000
REFERENCE_SHA = "8aaf5a20f6c018fad5f1cfb7cb65060cd219a03e18f6e3511d7d53c7ca0d7b75"
SOURCE_SHA = "755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139"
REFERENCE_WEIGHTS = {
    "router": "fdee1dfbd9eafb3ba7206de4388bdf08fa8fc476474c4f9176020c72f8047967",
    "specialist": "8d5d046a0d2a2005bbcf11d4d351de2023bcba0afd4467f1b8a3cbcace1b4d34",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(path):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SOURCE_SHA, "Unexpected testp2.json file")
    rows = json.loads(raw.decode("utf-8"))
    require(type(rows) is list and len(rows) == N, "Expected 1000 records")
    require(all(set(r) == {"id", "text"} and type(r["id"]) is str and r["id"]
                and type(r["text"]) is str and r["text"].strip() for r in rows), "Bad input record")
    ids = [r["id"] for r in rows]
    require(len(set(ids)) == N, "Duplicate ID")
    return ids, [r["text"] for r in rows]


def check_models(router, specialist):
    from src.routing import read, THRESHOLDS
    weights = {}
    for name, directory in [("router", router), ("specialist", specialist)]:
        info = read(directory.parent / "run_config.json")
        weights[name] = sha(directory / "model.safetensors")
        require(not info["pilot"] and weights[name] == info["checkpoint_sha256"],
                f"Invalid {name} checkpoint")
        files = info.get("files", {})
        require({"config.json","tokenizer.json"} <= files.keys() or
                weights[name] == REFERENCE_WEIGHTS[name], "Missing local file fingerprints")
        for file, digest in files.items():
            require(Path(file).name==file and sha(directory/file)==digest, f"Changed file {file}")
        cfg = read(directory/"config.json")
        mapping = {"0":"HWT","1":"LGT","2":"HLT"} if name=="router" else {"0":"HWT","1":"HLT"}
        require(cfg["id2label"] == mapping and cfg["classifier_hidden_size"] == 256
                and cfg["task_input_config"] == {"max_length":512}, "Unexpected classifier")
        print(name, "step", info["best_step"])
    lock = read(specialist.parent / "threshold.json")
    require(sha(router/"tokenizer.json") == sha(specialist/"tokenizer.json"), "Tokenizer mismatch")
    require(lock["stage1_sha256"]==info["stage1_sha256"]==weights["router"]
            and lock["checkpoint_sha256"]==weights["specialist"]
            and lock["scores_sha256"]==info["scores_sha256"],"Unmatched run or threshold")
    scores = lock["calibration_scores"]
    require(lock["grid"] == THRESHOLDS and len(scores)==len(THRESHOLDS) and np.isfinite(scores).all(),
            "Unexpected calibration grid")
    best = min(range(len(scores)),key=lambda i:(-scores[i],abs(THRESHOLDS[i]),i))
    require(lock["threshold"]==THRESHOLDS[best],"Calibration changed")
    print("Checkpoint pair verified. Calibrated threshold:", lock["threshold"])
    return dict(weights=weights,threshold=lock["threshold"])


def decide(gate, margins, threshold):
    require(gate.shape == margins.shape and np.isfinite(margins).all(), "Invalid margins")
    return np.where(gate, 1, np.where(margins > threshold, 2, 0))


def predict(texts, router, specialist, device, threshold, reference=None):
    import torch
    from torch import nn
    from transformers import AutoTokenizer, XLMRobertaForSequenceClassification

    class TaskModel(XLMRobertaForSequenceClassification):
        # The XLM-R sequence head already uses <s>, dropout, tanh and dropout.
        # Match the team's 256-dimensional bottleneck and checkpoint key names.
        def __init__(self, config):
            super().__init__(config)
            h = config.classifier_hidden_size
            self.classifier.dense = nn.Linear(config.hidden_size, h)
            self.classifier.out_proj = nn.Linear(h, config.num_labels)
            self.post_init()

    if device == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable. Check the PyTorch installation.")
    tok = AutoTokenizer.from_pretrained(router, local_files_only=True)
    require(tok.truncation_side == "right" and tok.padding_side == "right", "Tokenizer mismatch")

    @torch.inference_mode()
    def stage(path, indices, width, batch):
        model, info = TaskModel.from_pretrained(path, local_files_only=True, use_safetensors=True,
                                                output_loading_info=True)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            require(not info.get(key), f"Checkpoint load failure: {key} {info.get(key)}")
        model.to(device).eval()
        result = np.zeros((len(texts), width), dtype=np.float64)
        for start in range(0, len(indices), batch):
            idx = indices[start:start+batch]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                      max_length=512, return_tensors="pt")
            z = model(**enc.to(device)).logits.float().cpu().numpy()
            require(z.shape == (len(idx), width) and np.isfinite(z).all(), "Invalid logits")
            result[idx] = z
            if (start // batch) % 40 == 39:
                print(f"  {start+len(idx)} scored")
        return result

    print("[1/2] Three-class routing")
    logits = stage(router, np.arange(len(texts)), 3, 6)
    gate = logits.argmax(axis=1) == 1
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    print("[2/2] Binary inference with threshold",threshold)
    binary = stage(specialist, np.flatnonzero(~gate), 2, 4)
    margins = binary[:, 1] - binary[:, 0]
    pred = decide(gate, margins, threshold)
    if reference is not None:
        z, m, p = reference
        require(np.allclose(logits, z, atol=.005, rtol=.001), "router replay mismatch")
        require(np.allclose(margins, m, atol=.005, rtol=.001), "specialist replay mismatch")
        require(np.array_equal(pred, p), "HexaTrace replay mismatch")
        print(f"PASS: {len(texts)} {device} validation checks")
    return pred


def replay(router, specialist, device, threshold):
    """Optional local regression check. Does not fit or change any parameters."""
    valid = WORK / "validation.jsonl"
    require(sha(valid) == "4e3ff8aad309df30d0ce74c55b90e8ba5c21f75467e2172d1a1f14aa4cdd5bf4",
            "Unexpected validation file")
    with np.load(router.parent / "validation_logits.npz", allow_pickle=False) as f:
        z = f["z"].astype(np.float64)
    with np.load(specialist.parent / "validation_scores.npz", allow_pickle=False) as f:
        m, y, groups = f["margins"], f["labels"], f["group_ids"]
        gate = z.argmax(1) == 1
        require(np.array_equal(gate, f["first"] == 1), "LGT mask mismatch")
    with (specialist.parent / "calibrated_predictions.jsonl").open(encoding="utf8") as f:
        expected = [json.loads(line)["label"] for line in f]
    p = decide(gate, m, threshold)
    require(len(p) == 5760 and np.array_equal(p, expected), "HexaTrace cached predictions mismatch")
    _, gi = np.unique(groups, return_inverse=True)
    review = ~np.isin(gi, np.random.default_rng(42).permutation(1920)[:960])
    cm = np.bincount(3*y[review]+p[review], minlength=9).reshape(3, 3)
    score = (2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
    from src.routing import tune
    require(tune(y[~review],gate[~review].astype(int),m[~review])[0]==threshold,"Calibration mismatch")
    print(f"PASS: HexaTrace cached labels 5760/5760, review Macro-F1={score:.6f}")
    idx = np.unique(np.r_[0:18, 5754:5760, np.argsort(abs(m-threshold))[:6]])
    chosen = set(idx.tolist())
    with valid.open(encoding="utf8") as f:
        texts = [json.loads(line)["text"] for i, line in enumerate(f) if i in chosen]
    predict(texts, router, specialist, device, threshold, (z[idx], m[idx], p[idx]))


def validate(ids, raw):
    rows = json.loads(raw.decode("utf-8"))
    require(type(rows) is list and len(ids) == len(rows) == N and len(set(ids)) == N,
            "Wrong number of predictions or IDs")
    for i, (key, row) in enumerate(zip(ids, rows, strict=True)):
        require(type(row) is dict and set(row) == {"id", "label"} and row["id"] == key
                and type(row["label"]) is int and row["label"] in (0, 1, 2), f"Invalid row {i}")


def manifest(raw, meta):
    return dict(method="HexaTrace", **meta, count=N,
                input_sha256=SOURCE_SHA, prediction_sha256=hashlib.sha256(raw).hexdigest())


def save(folder, ids, labels, meta):
    rows = [{"id": key, "label": int(label)} for key, label in zip(ids, labels, strict=True)]
    raw = (json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    validate(ids, raw)
    folder.parent.mkdir(parents=True, exist_ok=True)
    stage = folder.parent / ("hexatrace_staging_" + uuid4().hex)
    stage.mkdir()
    (stage / "prediction.json").write_bytes(raw)
    (stage / "manifest.json").write_text(json.dumps(manifest(raw, meta), indent=2), encoding="utf8")
    require(not folder.exists(), "Output exists")
    stage.rename(folder)


def verify(folder, ids, meta):
    raw = (folder / "prediction.json").read_bytes()
    validate(ids, raw)
    require(json.loads((folder / "manifest.json").read_text(encoding="utf8")) == manifest(raw, meta),
            "Prediction manifest mismatch")
    print("PASS: 1000 ordered IDs and integer labels 0/1/2")
    print("Prediction SHA256:", manifest(raw, meta)["prediction_sha256"])
    print("Byte match to reference:", sha(folder/"prediction.json")==REFERENCE_SHA)
    print("Predictions only:", folder / "prediction.json")
    print("Do not submit this file alone. The report and GitHub URL are required.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "run", "verify"])
    parser.add_argument("--input", type=Path, default=HERE / "testp2.json")
    parser.add_argument("--router", type=Path, default=WORK / "router/checkpoint")
    parser.add_argument("--specialist", type=Path, default=WORK / "specialist/checkpoint")
    parser.add_argument("--out", type=Path, default=HERE / "outputs/predictions")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--replay", action="store_true", help="Local validation cache check")
    args = parser.parse_args()
    ids, texts = source(args.input)
    print("PASS: testp2.json fingerprint and 1000 unique IDs")
    meta = check_models(args.router, args.specialist)
    if args.action == "verify" or (args.action == "run" and args.out.exists()):
        print("Verifying existing output without running inference.")
        return verify(args.out, ids, meta)
    if args.replay:
        replay(args.router, args.specialist, args.device, meta["threshold"])
    if args.action == "check":
        print("PASS: preflight only. No test predictions generated.")
        return
    print("Phase 2 HexaTrace, 1000 texts")
    save(args.out, ids, predict(texts, args.router, args.specialist, args.device, meta["threshold"]), meta)
    verify(args.out, ids, meta)


if __name__ == "__main__":
    main()
