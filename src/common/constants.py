"""Repository paths, encoder revision and label mapping."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "FacebookAI/xlm-roberta-base"
REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
MODEL_DIR = ROOT / "work" / "base"
LABELS = {0: "HWT", 1: "LGT", 2: "HLT"}
