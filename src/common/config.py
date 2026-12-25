"""Load YAML and validate the shared settings."""

import math
from pathlib import Path

import torch
import yaml

from src.common.constants import ROOT


def check_keys(options, keys, section):
    if not isinstance(options, dict) or set(options) != set(keys):
        raise ValueError(f"{section} must contain exactly: {', '.join(keys)}")


def check_number(value, name, minimum, maximum=math.inf, inclusive=True):
    if (
        type(value) not in (int, float) or not math.isfinite(value)
        or (value < minimum if inclusive else value <= minimum) or value > maximum
    ):
        raise ValueError(f"Invalid numeric value for {name}: {value!r}; use a YAML number")


def resolve_path(value):
    path = Path(value)
    return (ROOT / path).resolve()


def load_config(path):
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    check_keys(config, ("runtime", "data", "model", "training", "input", "learning"), "config")
    for section, options in config.items():
        if not isinstance(options, dict):
            raise ValueError(f"{section} must be a mapping")
    return config


def validate_common(config):
    runtime = config["runtime"]
    check_keys(runtime, ("device", "seed", "output_dir", "smoke_test"), "runtime")
    check_keys(config["data"], ("train_file", "validation_file", "evaluator"), "data")
    check_keys(config["model"], ("pretrained_dir",), "model")
    if runtime["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("runtime.device must be auto, cpu or cuda")
    if type(runtime["seed"]) is not int or not 0 <= runtime["seed"] < 2**32:
        raise ValueError("runtime.seed must be an integer between 0 and 2**32 - 1")
    if type(runtime["smoke_test"]) is not bool:
        raise ValueError("runtime.smoke_test must be true or false")
    paths = [runtime["output_dir"], *config["data"].values(), config["model"]["pretrained_dir"]]
    if any(not isinstance(value, str) or not value.strip() for value in paths):
        raise ValueError("Data, model and output paths must be non-empty strings")


def get_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but unavailable. Check the PyTorch build and NVIDIA driver.")
    return torch.device(requested)
