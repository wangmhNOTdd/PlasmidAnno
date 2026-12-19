"""Verify each deterministic epoch by the union of actual training coordinates."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from genedetect.data import Corpus, event_tag
from genedetect.engine import make_sampler, settings
from genedetect.evaluation import write_report


def audit_epoch(sampler, epoch):
    parents = sampler.corpus.parents
    spans = defaultdict(list)
    counts = Counter()
    digest = hashlib.sha256()
    observed = hashlib.sha256()
    tag = 0
    for i in range(epoch * sampler.events, (epoch + 1) * sampler.events):
        event = sampler.sample(i)
        digest.update(repr(event).encode())
        tag += event_tag(event)
        if i % 4 == 3:
            observed.update(tag.to_bytes(8, "big"))
            tag = 0
        w = event.main
        n = parents[w.id]["length"]
        if not (0 <= w.start < n and 0 < w.length <= n):
            raise ValueError("Invalid training interval")
        if event.short:
            q = event.short
            if not (
                q.id == w.id
                and q.start == (w.start + event.offset) % n
                and 0 <= event.offset <= w.length - q.length
            ):
                raise ValueError("Invalid paired view")
            counts["pairs"] += 1
            counts["input_bp"] += q.length
        counts["input_bp"] += w.length
        if event.focus is not None:
            counts[("CDS", "tRNA", "array")[event.focus]] += 1
        # Require coverage from the main tiling alone, without the extra crops.
        if sampler.order[i % sampler.events] >= sampler.tiles:
            continue
        counts["tiles"] += 1
        spans[w.id].append((w.start, min(n, w.start + w.length)))
        if w.start + w.length > n:
            if not parents[w.id]["circular"]:
                raise ValueError("Non-circular wrap")
            spans[w.id].append((0, w.start + w.length - n))
    if set(spans) != set(sampler.parents) or counts["tiles"] != sampler.tiles:
        raise ValueError("Incomplete parent or tile assignment")
    for k, parts in spans.items():
        end = 0
        for left, right in sorted(parts):
            if left > end:
                raise ValueError("Internal gap in epoch")
            end = max(end, right)
        if end != parents[k]["length"]:
            raise ValueError("Missing tail")
        counts["unique_bp"] += end
    return dict(
        epoch=epoch + 1,
        parents=len(spans),
        events=sampler.events,
        **counts,
        update_digest=observed.hexdigest(),
        sha256=digest.hexdigest(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/coverage.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg = settings(args.config)
    c = Corpus(cfg["data"])
    sampler = make_sampler(c, cfg)
    results = []
    for epoch in range(cfg["epochs"]):
        row = audit_epoch(sampler, epoch)
        print(json.dumps(row), flush=True)
        results.append(row)
    write_report(args.out, dict(corpus=c.digest, epochs=results))


if __name__ == "__main__":
    main()
