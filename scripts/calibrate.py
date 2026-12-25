"""Router diagnostics on validation groups. The LGT gate is invariant."""

import numpy as np
from src.routing import record, require, sha, read

SEED = 42
GRID = [i / 10 for i in range(121)]


def split(gi):
    chosen = np.random.default_rng(SEED).permutation(1920)[:960]
    mask = np.isin(gi, chosen)
    require(mask.sum() == 2880 and len(set(gi[mask]) & set(gi[~mask])) == 0, "Invalid group split")
    return mask


def predict(z, threshold):
    """One example per row. Pure AI decisions never change. Ties favor HWT."""
    top = z.argmax(axis=1)
    gap = z[:, 2] - z[:, 0]
    return np.where((top == 2) & (gap <= threshold), 0, top)


def f1(cm):
    diag = np.diagonal(cm, axis1=-2, axis2=-1)
    return (2 * diag / np.maximum(cm.sum(-2) + cm.sum(-1), 1)).mean(-1)


def matrix(y, p):
    return np.bincount(y * 3 + p, minlength=9).reshape(3, 3)


def search(y, z):
    scores = [float(f1(matrix(y, predict(z, t)))) for t in GRID]
    # Lower thresholds win ties. No held-out labels enter this function.
    best = int(np.argmax(scores))
    return GRID[best], scores


def rows(path):
    import json

    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def report(dest, root, dev, h):
    from src.common.data import write_labels

    meta = read(dest / "run_config.json")
    require(
        sha(dest / "validation_logits.npz") == meta["logits_sha256"]
        and sha(dest / "checkpoint/model.safetensors") == meta["checkpoint_sha256"],
        "Router changed",
    )
    with np.load(dest / "validation_logits.npz", allow_pickle=False) as f:
        z = f["z"].astype(np.float64)
    y = np.array([r["label"] for r in dev])
    _, gi = np.unique([r["group_id"] for r in dev], return_inverse=True)
    tuning = split(gi)
    t, scores = search(y[tuning], z[tuning])
    adjusted = predict(z, t)
    require(np.array_equal(z.argmax(1) == 1, adjusted == 1), "Unexpected LGT changes")
    record(
        dest / "threshold.json",
        dict(
            threshold=t,
            grid=GRID,
            calibration_scores=scores,
            checkpoint_sha256=meta["checkpoint_sha256"],
            logits_sha256=meta["logits_sha256"],
            validation_sha256=h["validation"],
            best_step=meta["best_step"],
        ),
    )
    write_labels(dest / "calibrated_predictions.jsonl", adjusted.tolist())
    print("Router diagnostic threshold", t, "(does not change LGT routing)")
