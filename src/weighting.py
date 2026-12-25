"""The router upweights the classification loss. No group feature enters the network."""
from itertools import islice
import torch
from torch.nn import functional as F
from src.triplets import require, triplet_terms

BOOST = 1.5

def sample_weights(rows, candidates):
    return torch.tensor([BOOST if r['group_id'] in candidates and r['label'] in (0, 2)
                         else 1.0 for r in rows], dtype=torch.float32)


class WeightedWindows:
    """Normalize over all samples of one optimizer update, including partial windows."""
    def __init__(self, batches, accumulation):
        self.batches = batches
        self.accumulation = accumulation
        self.boosted = 0

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        it = iter(self.batches)
        while window := list(islice(it, self.accumulation)):
            w = torch.cat([b['ce_weight'] for b in window])
            self.boosted += int((w > 1).sum())
            # The trainer multiplies each microbatch mean by its fraction of the window.
            mean = w.mean()
            for batch in window:
                batch['ce_weight'] = batch['ce_weight'] / mean
                yield batch


def objective(net, batch, weight):
    inputs = {k:v for k,v in batch.items() if k not in ('labels','ce_weight')}
    states = net.roberta(**inputs, return_dict=True).last_hidden_state
    head = net.classifier
    h = torch.tanh(head.dense(head.dropout(states[:,0,:])))
    logits = head.out_proj(head.dropout(h)).float()
    losses = F.cross_entropy(logits, batch['labels'], reduction='none')
    ce = (losses * batch['ce_weight']).mean()
    contrast, active = triplet_terms(h)
    parts = torch.stack([ce.detach(), contrast.detach(), active.detach()])
    return ce + weight*contrast, parts


def test_weights():
    from src.triplets import objective as old_objective
    from types import SimpleNamespace
    from torch import nn
    torch.manual_seed(42)
    rows = [dict(group_id=i,label=k) for i in range(12) for k in (0,1,2)]
    w = sample_weights(rows,{0,2,3,10})
    require(torch.where(w>1)[0].tolist()==[0,2,6,8,9,11,30,32],"Incorrect labels weighted")
    labels = torch.arange(36)%3
    class Fake:
        def roberta(self, x, return_dict):
            return SimpleNamespace(last_hidden_state=x)
    net=Fake()
    net.classifier=SimpleNamespace(dense=nn.Linear(4,5),dropout=nn.Identity(),out_proj=nn.Linear(5,3))
    x=torch.randn(36,1,4,requires_grad=True)
    batches=[dict(x=x[s:s+6],labels=labels[s:s+6],ce_weight=w[s:s+6]) for s in range(0,36,6)]
    unit={k:v for k,v in batches[0].items() if k!='ce_weight'}
    old=old_objective(net,unit,.1)[0]
    new=objective(net,dict(**unit,ce_weight=torch.ones(6)),.1)[0]
    torch.testing.assert_close(old,new)
    it=WeightedWindows(batches,5)
    chunks=list(it)
    for start,end in [(0,30),(30,36)]:
        window=chunks[start//6:end//6]
        actual=torch.stack([objective(net,b,.1)[0] for b in window]).mean()
        head=net.classifier
        hidden=torch.tanh(head.dense(x[start:end,0]))
        vals=F.cross_entropy(head.out_proj(hidden),labels[start:end],reduction='none')
        trip=torch.stack([triplet_terms(h)[0] for h in hidden.split(6)]).mean()
        expected=(vals*w[start:end]).sum()/w[start:end].sum()+.1*trip
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(torch.autograd.grad(actual,x)[0],torch.autograd.grad(expected,x)[0])
    require(it.boosted==8,"Coverage mismatch")
    print("PASS: weighted CE + unchanged triplet, reference gradients, full and partial windows")
