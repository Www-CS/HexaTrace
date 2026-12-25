"""Two-stage multilingual inference for AIGCTrustDetect Track 1, Test Phase. Python 3.11."""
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
N = 1000
THRESHOLD = 3.4
SOURCE_SHA = "755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139"
WEIGHTS = {
    "router": "fdee1dfbd9eafb3ba7206de4388bdf08fa8fc476474c4f9176020c72f8047967",
    "specialist": "8d5d046a0d2a2005bbcf11d4d351de2023bcba0afd4467f1b8a3cbcace1b4d34",
}
CONFIGS = {
    "router": "d488ea993fc0627cb6638f9edee9323c298fd982c470a60b46678c803a18ea6b",
    "specialist": "3990f368e44a7661fd697d33ad76a29fd677ed36fdc43c99872e311b8d192e7d",
}
TOKENIZER = {
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    "special_tokens_map.json": "8574792bfefae68f2ce2eae93a4145d95b1232c59e71094bcdcb49dbcb549c97",
    "tokenizer_config.json": "185f40a89596c504fd7dc7d91515b95844aab2994e778560df9215e0d1164264",
    "tokenizer.json": "883b037111086fd4dfebbbc9b7cee11e1517b5e0c0514879478661440f137085",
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
    for name, directory in [("router", router), ("specialist", specialist)]:
        files = {"config.json": CONFIGS[name], "model.safetensors": WEIGHTS[name], **TOKENIZER}
        for file, expected in files.items():
            require(sha(directory / file) == expected, f"Unexpected file: {directory / file}")
    print("PASS: Both checkpoints, configurations and tokenizer verified")


def decide(gate, margins):
    require(gate.shape == margins.shape and np.isfinite(margins).all(), "Invalid margins")
    return np.where(gate, 1, np.where(margins > THRESHOLD, 2, 0))


def predict(texts, router, specialist, device):
    import torch
    from torch import nn
    from transformers import AutoTokenizer, XLMRobertaForSequenceClassification

    class TaskModel(XLMRobertaForSequenceClassification):
        # The XLM-R sequence head already uses <s>, dropout, tanh and dropout.
        # Use the 256-dimensional bottleneck and checkpoint key names.
        def __init__(self, config):
            super().__init__(config)
            h = config.classifier_hidden_size
            self.classifier.dense = nn.Linear(config.hidden_size, h)
            self.classifier.out_proj = nn.Linear(h, config.num_labels)
            self.post_init()

    if device == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable. Check PyTorch or pass --device cpu.")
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
    print("[2/2] Binary refinement detection with threshold 3.4")
    binary = stage(specialist, np.flatnonzero(~gate), 2, 4)
    margins = binary[:, 1] - binary[:, 0]
    return decide(gate, margins)


def validate(ids, raw):
    rows = json.loads(raw.decode("utf-8"))
    require(type(rows) is list and len(ids) == len(rows) == N and len(set(ids)) == N,
            "Wrong number of predictions or IDs")
    for i, (key, row) in enumerate(zip(ids, rows, strict=True)):
        require(type(row) is dict and set(row) == {"id", "label"} and row["id"] == key
                and type(row["label"]) is int and row["label"] in (0, 1, 2), f"Invalid row {i}")


def manifest(raw):
    return dict(method="two_stage_xlmr", threshold=THRESHOLD, weights=WEIGHTS, count=N,
                input_sha256=SOURCE_SHA, prediction_sha256=hashlib.sha256(raw).hexdigest())


def save(folder, ids, labels):
    rows = [{"id": key, "label": int(label)} for key, label in zip(ids, labels, strict=True)]
    raw = (json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    validate(ids, raw)
    folder.parent.mkdir(parents=True, exist_ok=True)
    stage = folder.parent / ("pending_" + uuid4().hex)
    stage.mkdir()
    (stage / "prediction.json").write_bytes(raw)
    (stage / "manifest.json").write_text(json.dumps(manifest(raw), indent=2), encoding="utf8")
    require(not folder.exists(), "Output exists")
    stage.rename(folder)


def verify(folder, ids):
    raw = (folder / "prediction.json").read_bytes()
    validate(ids, raw)
    require(json.loads((folder / "manifest.json").read_text(encoding="utf8")) == manifest(raw),
            "Prediction manifest mismatch")
    print("PASS: 1000 ordered IDs and integer labels 0/1/2")
    print("Prediction SHA256:", manifest(raw)["prediction_sha256"])
    print("Predictions only:", folder / "prediction.json")
    print("Verification complete.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "run", "verify"])
    parser.add_argument("--input", type=Path, default=HERE / "testp2.json")
    parser.add_argument("--router", type=Path, default=HERE / "router")
    parser.add_argument("--specialist", type=Path, default=HERE / "specialist")
    parser.add_argument("--out", type=Path, default=HERE / "outputs/predictions")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    ids, texts = source(args.input)
    print("PASS: testp2.json fingerprint and 1000 unique IDs")
    if args.action == "verify" or (args.action == "run" and args.out.exists()):
        print("Verifying existing output without running inference.")
        return verify(args.out, ids)
    check_models(args.router, args.specialist)
    if args.action == "check":
        print("PASS: preflight only. No test predictions generated.")
        return
    print("Test phase inference for 1000 texts")
    save(args.out, ids, predict(texts, args.router, args.specialist, args.device))
    verify(args.out, ids)


if __name__ == "__main__":
    main()
