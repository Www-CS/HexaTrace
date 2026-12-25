"""Train through the shared loss and validation interfaces."""

import math
from itertools import islice
from time import perf_counter

import torch
from transformers.optimization import get_scheduler

from src.common.config import check_number
from src.learning import strategy

TRAINING_DEFAULTS = {
    "classifier_learning_rate": None,
    "gradient_accumulation_steps": 1,
    "precision": "fp32",
    "scheduler": "constant",
    "warmup_ratio": 0.0,
    "max_grad_norm": 0.0,
    "evals_per_epoch": 1,
    "early_stopping_patience": 0,
}


def validate_config(config):
    required = {"epochs", "batch_size", "learning_rate", "weight_decay"}
    if not isinstance(config, dict) or not required <= config.keys() <= required | TRAINING_DEFAULTS.keys():
        raise ValueError("training must contain the required settings and only supported options")
    settings = TRAINING_DEFAULTS | config
    for name, minimum in (
        ("epochs", 1), ("batch_size", 1), ("gradient_accumulation_steps", 1),
        ("evals_per_epoch", 1), ("early_stopping_patience", 0),
    ):
        if type(settings[name]) is not int or settings[name] < minimum:
            raise ValueError(f"training.{name} must be an integer >= {minimum}")
    check_number(settings["learning_rate"], "training.learning_rate", 0, inclusive=False)
    if settings["classifier_learning_rate"] is not None:
        check_number(settings["classifier_learning_rate"], "training.classifier_learning_rate", 0, inclusive=False)
    check_number(settings["weight_decay"], "training.weight_decay", 0)
    check_number(settings["warmup_ratio"], "training.warmup_ratio", 0, 1)
    check_number(settings["max_grad_norm"], "training.max_grad_norm", 0)
    if settings["precision"] not in ("fp32", "bf16"):
        raise ValueError("training.precision must be fp32 or bf16")
    if settings["scheduler"] not in ("constant", "linear", "cosine"):
        raise ValueError("training.scheduler must be constant, linear or cosine")


def build_optimizer(model, config):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    classifier_lr = config.get("classifier_learning_rate")
    if classifier_lr is not None:
        classifier = getattr(model, "classifier", None)
        if not isinstance(classifier, torch.nn.Module):
            raise ValueError("classifier_learning_rate requires a model.classifier module")
        classifier_ids = {id(parameter) for parameter in classifier.parameters() if parameter.requires_grad}
        if not classifier_ids:
            raise ValueError("classifier_learning_rate requires trainable classifier parameters")
        parameters = [
            {"params": [parameter for parameter in parameters if id(parameter) not in classifier_ids]},
            {"params": [parameter for parameter in parameters if id(parameter) in classifier_ids],
             "lr": classifier_lr},
        ]
    return torch.optim.AdamW(
        parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"],
    )


def fit(model, loader, device, config, learning_config, validate):
    """Return evaluation history and leave the best Macro-F1 weights in model."""
    config = TRAINING_DEFAULTS | config
    cuda = device.type == "cuda"
    bf16 = config["precision"] == "bf16"
    if bf16 and (not cuda or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError("Native CUDA BF16 is unavailable. Use training.precision=fp32 on this device.")
    if not len(loader):
        raise ValueError("Training loader produced no samples")

    accumulation = config["gradient_accumulation_steps"]
    updates_per_epoch = math.ceil(len(loader) / accumulation)
    total_updates = updates_per_epoch * config["epochs"]
    warmup_steps = math.ceil(total_updates * config["warmup_ratio"])
    schedule = config["scheduler"]
    if schedule == "constant" and warmup_steps:
        schedule = "constant_with_warmup"
    optimizer = build_optimizer(model, config)
    scheduler = get_scheduler(
        schedule, optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_updates,
    )
    eval_count = min(config["evals_per_epoch"], updates_per_epoch)
    eval_updates = {
        math.ceil(index * updates_per_epoch / eval_count) for index in range(1, eval_count + 1)
    }
    patience = config["early_stopping_patience"]
    best_score = -math.inf
    best_weights = None
    best_step = None
    stale_evaluations = 0
    global_step = 0
    seen = 0
    interval_seen = 0
    interval_loss = torch.zeros((), device=device)
    train_seconds = 0.0
    history = []
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    model.train()
    for epoch in range(1, config["epochs"] + 1):
        batches = iter(loader)
        interval_start = perf_counter()
        for update in range(1, updates_per_epoch + 1):
            window = list(islice(batches, accumulation))
            window_samples = sum(len(batch["labels"]) for batch in window)
            if not window_samples:
                raise ValueError("Training loader produced an empty accumulation window")
            lr = optimizer.param_groups[0]["lr"]
            classifier_lr = (
                optimizer.param_groups[1]["lr"] if config["classifier_learning_rate"] is not None else None
            )
            for batch in window:
                count = len(batch["labels"])
                batch = {key: value.to(device) for key, value in batch.items()}
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    loss = strategy.compute_loss(model, batch, learning_config)
                if loss.ndim != 0 or not torch.isfinite(loss):
                    raise FloatingPointError("Training loss must be a finite scalar")
                # Use the actual sample count, including any partial final batch.
                (loss * (count / window_samples)).backward()
                interval_loss.add_(loss.detach().float() * count)
            if config["max_grad_norm"]:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config["max_grad_norm"], error_if_nonfinite=True,
                )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            seen += window_samples
            interval_seen += window_samples
            if global_step == 1 or global_step % 100 == 0:
                rates = f"lr={lr:.3g}"
                if classifier_lr is not None:
                    rates += f", classifier_lr={classifier_lr:.3g}"
                print(f"Epoch {epoch}, step {global_step}/{total_updates}, {rates}", flush=True)
            if update not in eval_updates:
                continue

            mean_loss = interval_loss.item() / interval_seen
            interval_seconds = perf_counter() - interval_start
            train_seconds += interval_seconds
            metrics = validate(model)
            score = metrics["macro_f1"]
            if not math.isfinite(score):
                raise FloatingPointError("Validation Macro-F1 must be finite")
            if score > best_score:
                best_score = score
                best_step = global_step
                stale_evaluations = 0
                best_weights = {
                    name: value.detach().to("cpu", copy=True) for name, value in model.state_dict().items()
                }
            else:
                stale_evaluations += 1
            record = {
                "epoch": epoch - 1 + update / updates_per_epoch,
                "global_step": global_step,
                "mean_loss": mean_loss,
                "learning_rate": lr,
                "validation_macro_f1": score,
                "validation_accuracy": metrics["accuracy"],
                "best_step": best_step,
                "train_samples": seen,
                "train_seconds": train_seconds,
                "samples_per_second": seen / train_seconds,
                "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
                "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
            }
            if classifier_lr is not None:
                record["classifier_learning_rate"] = classifier_lr
            if "validation_loss" in metrics:
                record["validation_loss"] = metrics["validation_loss"]
            history.append(record)
            print(f"Epoch {record['epoch']:.2f}, step {global_step}/{total_updates}, "
                  f"loss={mean_loss:.6f}, validation Macro-F1={score:.6f}", flush=True)
            model.train()
            interval_seen = 0
            interval_loss.zero_()
            interval_start = perf_counter()
            if patience and stale_evaluations >= patience:
                break
        if patience and stale_evaluations >= patience:
            break
    model.load_state_dict(best_weights)
    return history
