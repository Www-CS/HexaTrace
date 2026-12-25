"""Preserve validation order and call the shared evaluator."""

import json
import subprocess
import sys

import torch


def predict(model, loader, device, *, with_loss=False):
    model.eval()
    predictions = []
    if with_loss:
        loss_sum = torch.zeros((), device=device)
    with torch.inference_mode():
        for batch in loader:
            inputs = {key: value.to(device) for key, value in batch.items() if key != "labels"}
            logits = model(**inputs).logits
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite validation logits")
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())
            if with_loss:
                labels = batch["labels"].to(device)
                loss_sum += torch.nn.functional.cross_entropy(logits.float(), labels, reduction="sum")
    if with_loss:
        return predictions, loss_sum.item() / len(predictions)
    return predictions


def evaluate(evaluator, gold, predictions, output):
    subprocess.run([
        sys.executable, "-X", "utf8", str(evaluator), "--gold", str(gold),
        "--pred", str(predictions), "--output", str(output),
    ], check=True)
    return json.loads(output.read_text(encoding="utf-8"))
