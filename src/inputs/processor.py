"""Tokenize and truncate the original texts in input order."""

import torch

from src.common.config import check_keys


def validate_config(config):
    check_keys(config, ("max_length",), "input")
    if type(config["max_length"]) is not int or not 1 <= config["max_length"] <= 512:
        raise ValueError("input.max_length must be an integer between 1 and 512")


def encode_texts(texts, tokenizer, config):
    """Encode a list of texts into tensors without reordering."""
    return tokenizer(
        texts, padding=True, truncation=True, max_length=config["max_length"], return_tensors="pt",
    )


def encode_batch(records, tokenizer, config):
    batch = encode_texts([record["text"] for record in records], tokenizer, config)
    batch["labels"] = torch.tensor([record["label"] for record in records], dtype=torch.long)
    return batch
