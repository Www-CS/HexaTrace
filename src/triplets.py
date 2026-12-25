"""Group-balanced batches. Training only. No group information goes into the encoder."""
import random
import torch
from torch.nn import functional as F

MARGIN = 0.20
WEIGHT = 0.10


def require(value, msg):
    if not value:
        raise ValueError(msg)


def group_index(rows):
    by_id = {}
    for i, row in enumerate(rows):
        g = by_id.setdefault(row["group_id"], [None] * 3)
        label = row["label"]
        require(type(label) is int and 0 <= label <= 2 and g[label] is None,
                "Duplicate or invalid label in group")
        g[label] = i
    require(by_id and all(None not in g for g in by_id.values()), "Incomplete group")
    return by_id


class PairBatches:
    """Two distinct complete groups per microbatch. Never drop or repeat a group."""
    def __init__(self, rows, seed=42):
        self.groups = list(group_index(rows).values())
        require(len(self.groups) % 2 == 0, "Expected an even number of training groups")
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.groups) // 2

    def __iter__(self):
        order = list(range(len(self.groups)))
        random.Random(self.seed + self.epoch).shuffle(order)
        self.epoch += 1
        for a, b in zip(order[::2], order[1::2], strict=True):
            yield self.groups[a] + self.groups[b]


def triplet_terms(emb):
    """Order is A0,A1,A2,B0,B1,B2. One cross-group positive and two in-group negatives."""
    require(emb.ndim == 2 and emb.size(0) == 6, "Expected two triples of embeddings")
    with torch.autocast(emb.device.type, enabled=False):
        v = F.normalize(emb.float(), dim=1).reshape(2, 3, -1)
        pos = (v * v.flip(0)).sum(-1)
        neg = torch.stack([(v * v.roll(k, 1)).sum(-1) for k in (1, 2)], -1)
        penalties = F.relu(MARGIN + neg - pos.unsqueeze(-1))
        return penalties.mean(), (penalties > 0).float().mean()


def objective(net, batch, weight):
    labels = batch["labels"]
    states = net.roberta(**{k: v for k, v in batch.items() if k != "labels"},
                         return_dict=True).last_hidden_state
    head = net.classifier
    # Same dropout, 256-wide hidden layer and output projection as the shared MLP.
    h = torch.tanh(head.dense(head.dropout(states[:, 0, :])))
    logits = head.out_proj(head.dropout(h)).float()
    ce = F.cross_entropy(logits, labels)
    contrast, active = triplet_terms(h)
    return ce + weight * contrast, torch.stack((ce.detach(), contrast.detach(), active.detach()))


def selftest(rows):
    sampler = PairBatches(rows)
    first = list(sampler)
    require(first == list(PairBatches(rows)), "Non-reproducible pairs")
    for epoch in [first, list(sampler), list(sampler)]:
        require(sorted(i for b in epoch for i in b) == list(range(len(rows))), "Coverage failure")
        for b in epoch:
            ids = [rows[i]["group_id"] for i in b]
            require(ids[0] != ids[3] and ids == [ids[0]] * 3 + [ids[3]] * 3, "Group split")
            require([rows[i]["label"] for i in b] == [0, 1, 2] * 2, "Label order failure")
    good = torch.eye(3).repeat(2, 1)
    require(triplet_terms(good)[0].item() == 0, "Aligned examples should have zero loss")
    x = torch.randn(6, 11, generator=torch.Generator().manual_seed(13), requires_grad=True)
    value, _ = triplet_terms(x)
    v = F.normalize(x, dim=-1)
    reference = torch.stack([
        F.relu(MARGIN + v[a] @ v[n] - v[a] @ v[(a + 3) % 6])
        for a in range(6) for n in range(6) if a != n and a // 3 == n // 3
    ]).mean()
    torch.testing.assert_close(value, reference)
    value.backward()
    require(torch.isfinite(x.grad).all() and x.grad.norm() > 0, "Triplet gradient missing")
    print("PASS: 3 sampling epochs, 12 triplets per batch, cosine loss and gradients")
