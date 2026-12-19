"""Verify the four-rank sampling trace, all validation panels and retained checkpoints."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from genedetect.validation import selection


def load(path):
    return json.loads(path.read_text())


def verify(root, cfg, audit, workers):
    meta = load(root / "run.json")
    if (
        meta["world_size"] != workers
        or meta["corpus"] != audit["corpus"]
        or load(root / "config.json") != cfg
    ):
        raise ValueError("Wrong world size, configuration or input")
    if len(audit["epochs"]) != cfg["epochs"]:
        raise ValueError("Incomplete replay")
    steps = cfg["validate_every"]
    scores = {}

    def checkpoint(name, step):
        ck = torch.load(root / name, map_location="meta", weights_only=True)
        if (
            ck["cfg"] != cfg
            or ck["step"] != step
            or ck["best"] != max(scores.values())
            or ck["base_hash"] != meta["base_hash"]
            or ck["corpus"] != meta["corpus"]
        ):
            raise ValueError(f"Bad checkpoint {name}")

    with (root / "steps.jsonl").open() as stream:
        for epoch, expected in enumerate(audit["epochs"], 1):
            digest = hashlib.sha256()
            pairs = 0
            for j in range(1, steps + 1):
                step = (epoch - 1) * steps + j
                r = json.loads(next(stream))
                if r["step"] != step or not all(math.isfinite(r[k]) for k in ("loss", "grad_norm")):
                    raise ValueError(f"Invalid update {step}")
                digest.update(r["event_tag"].to_bytes(8, "big"))
                pairs += r["paired"]
            if pairs != expected["pairs"] or digest.hexdigest() != expected["update_digest"]:
                raise ValueError(f"Actual events differ from schedule at epoch {epoch}")
            full = load(root / f"val-{epoch:02d}.json")
            counts = {k: v["records"] for k, v in full["by_panel"].items()}
            if (
                full["split"] != "val"
                or full["corpus"] != meta["corpus"]
                or full["step"] != step
                or full["epoch"] != epoch
                or r["epoch"] != epoch
                or counts != cfg["validation_counts"]
                or full["records"] != sum(counts.values())
                or selection(full["by_panel"]) != r["validation"]
                or full["summary"] != r["validation"]
            ):
                raise ValueError(f"Incomplete validation at epoch {epoch}")
            scores[step] = full["summary"]["score"]
            checkpoint(f"epoch-{epoch:02d}.pt", step)
            print(
                f"verified epoch={epoch} unique_bp={expected['unique_bp']} val={counts} score={scores[step]}"
            )
        if stream.read().strip():
            raise ValueError("Unexpected extra training updates")
    best = max(scores, key=scores.get)
    checkpoint("best.pt", best)
    checkpoint("last.pt", cfg["steps"])
    print(json.dumps(dict(steps=cfg["steps"], best_step=best, score=scores[best])))
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--config", type=Path, default=Path("configs/coverage.json"))
    p.add_argument("--audit", type=Path, default=Path("docs/v1/coverage_epochs.json"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    verify(args.root, load(args.config), load(args.audit), args.workers)
