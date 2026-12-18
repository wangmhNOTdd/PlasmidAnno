"""Freeze coordinate-only evaluation panels without duplicating sequence data."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from genedetect import TASKS
from genedetect.data import Corpus, anchor_range, choose_start
from scripts.fetch_tables import sha256

WIDTHS = (256, 512, 1024, 2048, 4096, 8192)


def windows(corpus, split, seed):
    for key, r in corpus.parents.items():
        if r["split"] != split:
            continue
        n = r["length"]
        yield dict(id=key, start=0, length=n, panel="full")
        if n < max(WIDTHS):
            continue
        rng = random.Random(f"{seed}/{key}")
        features = corpus.features(key)
        # Same anchor across lengths. One CDS per parent, all rare intervals.
        cds = features[features[:, 2] < 2]
        selected = features[features[:, 2] >= 2].tolist()
        if len(cds):
            selected.append(rng.choice(cds).tolist())
        for width in WIDTHS:
            yield dict(id=key, start=rng.randrange(n - width + 1), length=width, panel="random")
            for a, b, c in selected:
                for how in ("intact", "partial"):
                    ranges = anchor_range(n, a, b, width, how)
                    if ranges:
                        yield dict(
                            id=key,
                            start=choose_start(rng, ranges),
                            length=width,
                            panel=how,
                            task=TASKS[c // 2],
                            anchor=[a, b, c],
                        )


def monitor(corpus, samples, seed):
    """Small enriched validation diagnostic. No test data or threshold selection."""
    rng = random.Random(seed)
    for width in (512, 2048):
        for how in ("intact", "partial"):
            banks = []
            for task in TASKS:
                rows = [
                    r
                    for r in samples
                    if r["panel"] == how and r["length"] == width and r["task"] == task
                ]
                rng.shuffle(rows)
                seen = set()
                selected = []
                for r in rows:
                    group = corpus.parents[r["id"]]["group"]
                    if group not in seen:
                        selected.append(r)
                        seen.add(group)
                banks.append(selected)
            for i in range(4):
                for bank in banks:
                    if i < len(bank):
                        yield dict(bank[i], panel="monitor", condition=how)


def freeze(directory):
    corpus = Corpus(directory)
    seed = corpus.manifest["split_seed"]
    output = {"corpus": corpus.digest, "files": {}, "counts": {}}
    for split in ("val", "test"):
        rows = list(windows(corpus, split, seed))
        if split == "val":
            rows = list(monitor(corpus, rows, seed)) + rows
        name = f"{split}.jsonl"
        path = directory / name
        tmp = path.with_suffix(".part")
        with tmp.open("w") as out:
            for r in rows:
                print(json.dumps(r, sort_keys=True), file=out)
        tmp.replace(path)
        output["files"][name] = sha256(path)
        output["counts"][split] = dict(Counter(r["panel"] for r in rows))
    (directory / "panels.json").write_text(json.dumps(output, sort_keys=True, indent=2) + "\n")
    print(output["counts"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/v1"))
    freeze(cli.parse_args().data)
