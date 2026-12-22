"""All IDs, events and labels are invented. No payment network is contacted."""
from dataclasses import dataclass
from collections import defaultdict
import random
import numpy as np


@dataclass(frozen=True)
class Transfer:
    minute: int  # relative to the proposed payment
    src: str
    dst: str
    rupees: int


@dataclass(frozen=True)
class Case:
    key: str
    history: tuple[Transfer, ...]
    proposed: Transfer
    label: int  # simulation target, never passed into the encoder
    cohort: str


def simulate(seed=47, n=3000):
    """Independent local networks ordered by simulated observation day."""
    r = random.Random(seed)
    cases = []
    for i in range(n):
        key = f'D{i // 30 + 1:03}-{i % 30:02}'
        pos = r.random() < .15
        shop = not pos and r.random() < .30
        kind = 'relay' if pos else 'kirana' if shop else 'personal'
        # Some legitimate wholesalers have relay-like neighbours and vice versa.
        clustered = r.random() < (.83 if pos else .18 if shop else .07)
        hub, sender = key + '/destination', key + '/sender'
        history = []

        def credits(node, at, busy, quick):
            count = r.randint(4, 12) if busy else r.randint(1, 6)
            total = 0
            for j in range(count):
                amount = r.randint(50, 1300)
                total += amount
                time = at - r.randint(1, 45 if quick else 240)
                history.append(Transfer(time, node + f'/p{j}', node, amount))
            return total

        busy = r.random() < (.83 if pos else .95 if shop else .24)
        quick = r.random() < (.75 if pos else .48 if shop else .20)
        volume = credits(sender, 0, busy, quick)
        ratio = r.uniform(.55, .99) if pos or shop else r.uniform(.15, 1.1)
        target = Transfer(0, sender, hub, max(1, round(volume * ratio)))
        for j in range(r.randint(2, 7)):
            node = key + f'/peer{j}'
            at = -r.randint(1, 100)
            rush = r.random() < (.87 if clustered else .17)
            amount = credits(node, at, r.random() < (.8 if clustered else .45), rush)
            pct = r.uniform(.68, 1) if rush else r.uniform(.1, 1.1)
            history.append(Transfer(at, node, hub, round(amount * pct)))
        cases.append(Case(key, tuple(sorted(history, key=lambda e: e.minute)), target,
                          int(pos), kind))
    return cases


def matched_pair():
    """Same sender, amount, payee count and peer transfers. Change only peer histories."""
    cases = []
    for index, gap in enumerate([120, 12]):
        base = [Transfer(-10-j*2, f'P{j}', 'A', 600) for j in range(6)]
        for j in range(4):
            peer, at = f'N{j}', -10 - j * 5
            base.append(Transfer(at, peer, 'B', 3000))
            for k in range(6):
                base.append(Transfer(at-gap-k, peer+f'/p{k}', peer, 600))
        cases.append(Case(['Shop','Relay'][index], tuple(base),
                          Transfer(0, 'A', 'B', 3000), index, 'illustration'))
    return cases


def encode(history, proposal):
    """Incoming edges to sender and two-hop predecessor edges of the destination."""
    incoming = defaultdict(list)
    for t in history:
        if t.minute < proposal.minute:
            incoming[t.dst].append(t)

    def describe(edge):
        prior = [e for e in incoming[edge.src] if e.minute < edge.minute]
        total = sum(e.rupees for e in prior)
        return [
            np.log1p(edge.rupees), len({e.src for e in prior}),
            min(2, edge.rupees / max(total, 1)),
            sum(edge.minute - e.minute <= 60 for e in prior) / max(1, len(prior)),
        ]

    # Most recent incoming transfer per distinct peer. Exclude repeat payments by A.
    latest = {}
    for t in incoming[proposal.dst]:
        if t.src != proposal.src and (t.src not in latest or latest[t.src].minute < t.minute):
            latest[t.src] = t
    peers = [describe(t) for t in latest.values()]
    return np.array(describe(proposal), dtype='float32'), np.array(peers, dtype='float32').reshape(-1, 4)
