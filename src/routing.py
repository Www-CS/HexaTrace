"""Fixed router LGT gate, independent binary HWT/HLT specialist."""
from pathlib import Path
import json
import hashlib

import numpy as np

SEED = 42
THRESHOLDS = [i / 10 for i in range(-40, 41)]
BINARY_LABELS = {0: "HWT", 1: "HLT"}  # internal 1 is external 2
def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record(p, obj):
    if p.exists():
        require(read(p) == obj, "Existing report differs: " + str(p))
        return
    with p.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)


def stage1(scores, threshold):
    """router calibrated labels. Calibration never changes LGT membership."""
    z = np.asarray(scores, dtype=np.float64)
    require(z.ndim == 2 and z.shape[1] == 3 and np.isfinite(z).all(), "Bad router logits")
    raw = z.argmax(1)
    return np.where((raw == 2) & (z[:, 2] - z[:, 0] <= threshold), 0, raw)


def route(first, margins, threshold):
    first = np.asarray(first)
    margins = np.asarray(margins)
    require(first.ndim == 1 and margins.shape == first.shape and np.isin(first, [0,1,2]).all()
            and np.isfinite(margins).all() and np.isfinite(threshold), "Invalid routing inputs")
    return np.where(first == 1, 1, np.where(margins > threshold, 2, 0))


def matrix(y, p):
    return np.bincount(3*y + p, minlength=9).reshape(3, 3)


def f1(cm):
    return (2*np.diagonal(cm, axis1=-2, axis2=-1) /
            np.maximum(1, cm.sum(-1) + cm.sum(-2))).mean(-1)


def tune(y, first, margins):
    scores = [float(f1(matrix(y, route(first, margins, t)))) for t in THRESHOLDS]
    i = min(range(len(scores)), key=lambda i: (-scores[i], abs(THRESHOLDS[i]), i))
    return THRESHOLDS[i], scores


def paired_interval(y, a, b, groups):
    _, gi = np.unique(groups, return_inverse=True)
    n = int(gi.max()) + 1
    cm = np.stack([np.bincount(9*gi+3*y+p, minlength=9*n).reshape(n,3,3) for p in (a,b)],axis=1)
    rng = np.random.default_rng(SEED)
    deltas = []
    for _ in range(40):
        scores = f1(cm[rng.integers(n,size=(50,n))].sum(1))
        deltas.extend(100*(scores[:,1]-scores[:,0]))
    return np.quantile(deltas, [.025,.975]).tolist()


def get_validation(root, rows, validation_sha):
    base = root / "router"
    lock = base / "threshold.json"
    cache = base / "validation_logits.npz"
    info = read(lock)
    meta = read(base/"run_config.json")
    require(info["best_step"] == meta["best_step"] and np.isfinite(info["threshold"])
            and info["validation_sha256"] == validation_sha and sha(cache)==info["logits_sha256"]==meta["logits_sha256"]
            and sha(base/"checkpoint/model.safetensors")==info["checkpoint_sha256"]==meta["checkpoint_sha256"],
            "Router cache or checkpoint mismatch")
    with np.load(cache, allow_pickle=False) as f:
        first = stage1(f["z"],info["threshold"])
    with (base/"calibrated_predictions.jsonl").open(encoding="utf-8") as f:
        require(np.array_equal(first, [json.loads(line)["label"] for line in f]), "router label mismatch")
    ids = np.array([r["group_id"] for r in rows])
    y = np.array([r["label"] for r in rows])
    unique, gi = np.unique(ids, return_inverse=True)
    require(len(unique) == 1920 and len(rows) == len(first) == 5760, "Wrong validation size")
    cal = np.isin(gi, np.random.default_rng(SEED).permutation(1920)[:960])
    masks={"calibration":cal,"review":~cal,"full":np.ones(len(y),dtype=bool)}
    require([int(m.sum()) for m in masks.values()]==[2880,2880,5760],"Wrong split")
    return y, first, ids, masks


def compare(validation, margins, threshold, metrics):
    y, first, ids, masks = validation
    predictions = {"router_cal":first, "specialist_raw":route(first,margins,0.0),
                   "specialist_cal":route(first,margins,threshold)}
    result = {}
    for split, b in masks.items():
        entries = {}
        for name, p in predictions.items():
            require(np.array_equal(p == 1, first == 1), "LGT gate violation")
            m = metrics(y[b].tolist(),p[b].tolist())
            require(abs(m["macro_f1"] - f1(matrix(y[b],p[b]))) < 1e-10, "F1 mismatch")
            m["fixed"] = int(np.sum(b & (first!=y) & (p==y)))
            m["lost"] = int(np.sum(b & (first==y) & (p!=y)))
            if split=="review" and name != "router_cal":
                m["delta_ci95_pp"] = paired_interval(y[b],first[b],p[b],ids[b])
            entries[name] = m
        result[split] = entries
    return result, predictions


def display(result,threshold):
    print("Specialist threshold",threshold)
    for name,group in result.items():
        print(name,"Macro-F1",group["specialist_cal"]["macro_f1"])
