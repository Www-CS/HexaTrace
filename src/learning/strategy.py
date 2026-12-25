"""Classification heads, loss functions and sampling strategies."""

import torch
from torch import nn
from torch.utils.data import WeightedRandomSampler
from transformers import AutoConfig, XLMRobertaForSequenceClassification

from src.common.config import check_number
from src.common.constants import LABELS

LEARNING_DEFAULTS = {
    "classifier_head": "default",
    "classifier_hidden_size": 256,
    "loss": "cross_entropy",
    "focal_gamma": 2.0,
    "class_weights": None,
    "sampler": "random",
}


def validate_config(config):
    required = {"classifier_dropout"}
    if not isinstance(config, dict) or not required <= config.keys() <= required | LEARNING_DEFAULTS.keys():
        raise ValueError("learning must contain classifier_dropout and only supported options")
    settings = LEARNING_DEFAULTS | config
    check_number(settings["classifier_dropout"], "learning.classifier_dropout", 0, 1)
    if settings["classifier_head"] not in ("default", "mlp"):
        raise ValueError("learning.classifier_head must be default or mlp")
    if type(settings["classifier_hidden_size"]) is not int or settings["classifier_hidden_size"] < 1:
        raise ValueError("learning.classifier_hidden_size must be an integer >= 1")
    if settings["loss"] not in ("cross_entropy", "focal"):
        raise ValueError("learning.loss must be cross_entropy or focal")
    check_number(settings["focal_gamma"], "learning.focal_gamma", 0)
    weights = settings["class_weights"]
    if weights is not None:
        if not isinstance(weights, list) or len(weights) != len(LABELS):
            raise ValueError("learning.class_weights must be null or a list of 3 numbers [HWT, LGT, HLT]")
        for index, weight in enumerate(weights):
            check_number(weight, f"learning.class_weights[{index}]", 0, inclusive=False)
    if settings["sampler"] not in ("random", "balanced"):
        raise ValueError("learning.sampler must be random or balanced")


class BottleneckClassificationHead(nn.Module):
    """Project the first token through a bottleneck while retaining checkpoint key names."""

    def __init__(self, config):
        super().__init__()
        dropout = (
            config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        )
        self.dense = nn.Linear(config.hidden_size, config.classifier_hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(config.classifier_hidden_size, config.num_labels)

    def forward(self, features, **kwargs):
        x = features[:, 0, :]
        x = self.dropout(x)
        x = torch.tanh(self.dense(x))
        x = self.dropout(x)
        return self.out_proj(x)


class XLMRobertaForTaskClassification(XLMRobertaForSequenceClassification):
    """Select the classification head from the model configuration."""

    def __init__(self, config):
        super().__init__(config)
        if getattr(config, "classifier_head", "default") == "mlp":
            self.classifier = BottleneckClassificationHead(config)
            self.post_init()


def build_model(model_dir, config):
    settings = LEARNING_DEFAULTS | config
    model_config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    model_config.num_labels = len(LABELS)
    model_config.id2label = dict(LABELS)
    model_config.label2id = {name: index for index, name in LABELS.items()}
    model_config.classifier_dropout = settings["classifier_dropout"]
    # Store the head settings so the checkpoint can restore its architecture.
    model_config.classifier_head = settings["classifier_head"]
    model_config.classifier_hidden_size = settings["classifier_hidden_size"]
    return XLMRobertaForTaskClassification.from_pretrained(
        model_dir, config=model_config, local_files_only=True, use_safetensors=True,
    )


def load_model(checkpoint):
    """Load the classifier specified in the checkpoint, including the default head."""
    return XLMRobertaForTaskClassification.from_pretrained(checkpoint, local_files_only=True)


def compute_loss(model, batch, config):
    """Compute a scalar loss for a batch on the target device."""
    settings = LEARNING_DEFAULTS | config
    labels = batch["labels"]
    weights = settings["class_weights"]
    if settings["loss"] == "cross_entropy" and weights is None:
        return model(**batch).loss
    inputs = {key: value for key, value in batch.items() if key != "labels"}
    # Compute the loss in FP32 even under BF16 autocast.
    logits = model(**inputs).logits.float()
    weight_tensor = None if weights is None else torch.tensor(weights, dtype=logits.dtype, device=logits.device)
    if settings["loss"] == "cross_entropy":
        return torch.nn.functional.cross_entropy(logits, labels, weight=weight_tensor)
    log_prob = torch.nn.functional.log_softmax(logits, dim=-1).gather(1, labels.unsqueeze(1)).squeeze(1)
    focal = -(1 - log_prob.exp()).clamp_min(0.0) ** settings["focal_gamma"] * log_prob
    if weight_tensor is None:
        return focal.mean()
    # Normalize by the sum of target class weights.
    sample_weight = weight_tensor[labels]
    return (focal * sample_weight).sum() / sample_weight.sum()


def build_sampler(records, config):
    """Balance class weights by sampling with replacement for one training epoch."""
    settings = LEARNING_DEFAULTS | config
    if settings["sampler"] == "random":
        return None
    counts = [0] * len(LABELS)
    for record in records:
        counts[record["label"]] += 1
    if min(counts) == 0:
        raise ValueError("learning.sampler=balanced requires all three classes in the training set")
    weights = [1.0 / counts[record["label"]] for record in records]
    return WeightedRandomSampler(weights, num_samples=len(records), replacement=True)
