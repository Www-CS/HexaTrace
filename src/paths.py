"""Paths shared by training and inference. No machine-specific defaults."""

import os
from pathlib import Path
from src.common.constants import ROOT
from src.common.config import load_config
from prepare import read, base_check

WORK = Path(os.environ.get("HEXATRACE_WORK", ROOT / "work")).resolve()


def configuration():
    cfg = load_config(ROOT / "config.yaml")
    cfg["data"].update(
        train_file=str(WORK / "train.jsonl"),
        validation_file=str(WORK / "validation.jsonl"),
        evaluator=str(ROOT / "scripts" / "evaluate.py"),
    )
    base = Path(read(WORK / "base.json")["path"])
    base_check(base)
    cfg["model"]["pretrained_dir"] = str(base)
    return cfg
