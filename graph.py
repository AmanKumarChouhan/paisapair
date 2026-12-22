"""Graph ablation with a fixed validation review budget and unseen networks."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
import torch
from torch import nn

from simulator import simulate, matched_pair, encode


def batch(cases):
    rows = [encode(c.history, c.proposed) for c in cases]
    root = torch.tensor(np.stack([x for x, _ in rows]))
    peers = torch.tensor(np.concatenate([p for _, p in rows]))
    parents = torch.repeat_interleave(torch.arange(len(rows)),
                                     torch.tensor([len(p) for _, p in rows]))
    return root, peers, parents


class LinkNet(nn.Module):
    """Learn messages on prior inbound edges, mean pool by receiver, score a candidate edge."""
    def __init__(self, graph):
        super().__init__()
        self.graph = graph
        self.message = nn.Sequential(nn.Linear(4, 12), nn.ReLU(), nn.Linear(12, 8), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(12, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, root, peers, parents):
        if self.graph:
            encoded = self.message(peers)
            total = root.new_zeros(len(root), 8).index_add(0, parents, encoded)
            count = torch.bincount(parents, minlength=len(root)).clamp(min=1)
            summary = total / count[:, None]
        else:
            # Same parameter budget without any neighbour information.
            summary = self.message(root)
        return self.score(torch.cat((root, summary), dim=1)).flatten()


def fit(train, *others, graph=True):
    torch.manual_seed(41)
    x, p, idx = batch(train)
    mu, scale = x.mean(0), x.std(0).clamp(min=.01)
    y = torch.tensor([c.label for c in train], dtype=torch.float32)
    net = LinkNet(graph)
    optim = torch.optim.AdamW(net.parameters(), lr=.015)
    for _ in range(80):
        logits = net((x-mu)/scale, (p-mu)/scale, idx)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        optim.zero_grad()
        loss.backward()
        optim.step()

    @torch.no_grad()
    def predict(cases):
        x, p, idx = batch(cases)
        return net((x-mu)/scale, (p-mu)/scale, idx).sigmoid().numpy()
    return [predict(part) for part in others]


def metrics(test, scores, cutoff):
    y = np.array([c.label for c in test], dtype=bool)
    flag = scores >= cutoff
    shops = np.array([c.cohort == 'kirana' for c in test])
    tp, fp = int((flag & y).sum()), int((flag & ~y).sum())
    return dict(average_precision=round(float(average_precision_score(y, scores)), 4),
                threshold=round(float(cutoff), 6), flagged=int(flag.sum()),
                true_positives=tp, false_positives=fp, missed=int(y.sum())-tp,
                precision=round(tp/max(1,tp+fp),4), recall=round(tp/max(1,int(y.sum())),4),
                shop_false_alarms=int((flag & shops).sum()), shops=int(shops.sum()))


def experiment():
    torch.set_num_threads(1)
    cases = simulate()
    train, val, test = cases[:1800], cases[1800:2400], cases[2400:]
    pair = matched_pair()
    out = dict(seed=47, train=len(train), validation=len(val), test=len(test),
               test_positives=sum(c.label for c in test), validation_budget=.15)
    for mode in ('sender', 'graph'):
        valid, scores, examples = fit(train, val, test, pair, graph=mode=='graph')
        cutoff = np.quantile(valid, .85)
        out[mode] = metrics(test, scores, cutoff)
        out[mode]['pair'] = [round(float(x), 5) for x in examples]
    return out


if __name__ == '__main__':
    result = experiment()
    print(json.dumps(result, indent=2))
    Path('report.json').write_text(json.dumps(result, indent=2)+'\n',encoding='utf8')
