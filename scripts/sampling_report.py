"""Replay training windows without using validation/test scores or model predictions."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np

from genedetect import GROUPS, TASKS
from genedetect.data import Corpus
from genedetect.engine import make_sampler, settings


def audit(corpus, cfg):
    sampler = make_sampler(corpus, cfg)
    excluded = set(cfg.get("exclude_groups", []))
    eligible = {
        k: p for k, p in corpus.parents.items() if p["split"] == "train" and p["group"] not in excluded
    }
    draws = Counter()
    spans = defaultdict(list)
    known = np.zeros(3, dtype=np.int64)
    positive = np.zeros_like(known)
    empty = np.zeros_like(known)
    mass = np.zeros(3)
    weights = np.array([1, cfg.get("trna_positive_weight", 1), 1])
    n = cfg["steps"] * cfg["accumulate"]
    digest = hashlib.sha256()
    for i in range(n):
        if i % cfg["accumulate"] == 0:
            hit = np.zeros(3, dtype=bool)
        event = sampler.sample(i)
        digest.update(repr(event).encode())
        w = event.main
        p = eligible[w.id]
        draws[w.id] += 1
        spans[w.id].append((w.start, min(p["length"], w.start + w.length)))
        if w.start + w.length > p["length"]:
            spans[w.id].append((0, w.start + w.length - p["length"]))
        for window in [w, event.short] if event.short else [w]:
            view = corpus.view(window)
            a = (view.labels & view.known).sum(axis=0)
            b = view.known.sum(axis=0)
            pos = np.array([sum(a[list(g)]) for g in GROUPS])
            count = np.array([sum(b[list(g)]) for g in GROUPS])
            known += count
            positive += pos
            hit |= pos > 0
            # Fraction of BCE coefficient mass on positives (before mixing).
            frac = weights * pos / np.maximum(1, count + (weights - 1) * pos)
            mass += frac / max(1, (count > 0).sum()) / (2 if event.short else 1)
        if (i + 1) % cfg["accumulate"] == 0:
            empty += ~hit
    unique = 0
    for pieces in spans.values():
        right = 0
        for a, b in sorted(pieces):
            unique += max(0, b - max(right, a))
            right = max(right, b)

    def tasks(values):
        return dict(zip(TASKS, values.tolist()))

    return dict(
        events=n,
        event_sha256=digest.hexdigest(),
        eligible=len(eligible),
        sampled=len(draws),
        groups=len({eligible[k]["group"] for k in draws}),
        unique_bp=unique,
        available_bp=sum(p["length"] for p in eligible.values()),
        max_draws=max(draws.values()),
        known=tasks(known),
        positive=tasks(positive),
        updates_without_positive=tasks(empty),
        positive_loss_share=tasks(mass / n),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="+")
    args = parser.parse_args()
    report = {}
    for name in args.config:
        config = settings(name)
        report[name] = audit(Corpus(config["data"]), config)
    print(json.dumps(report, indent=2))
