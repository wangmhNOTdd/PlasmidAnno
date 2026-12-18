"""Evaluation on frozen, split-specific windows and full parents."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import TASKS
from .data import Window
from .engine import autocast
from .infer import postprocess, predict
from .metrics import Metrics


def rows_for(corpus, split, panels):
    if split not in ("val", "test"):
        raise ValueError("Invalid evaluation split")
    snapshot = json.loads((corpus.path / "panels.json").read_text())
    path = corpus.path / f"{split}.jsonl"
    if (
        snapshot["corpus"] != corpus.digest
        or hashlib.sha256(path.read_bytes()).hexdigest() != snapshot["files"][path.name]
    ):
        raise ValueError("Panel manifest mismatch")
    if not set(panels) <= set(snapshot["counts"][split]):
        raise ValueError(f"Missing panels on {split}: {panels}")
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if r["panel"] in panels:
                if corpus.parents[r["id"]]["split"] != split:
                    raise ValueError("Cross-split panel row")
                yield r


def _focus_hit(r, calls, known, counts):
    a, b, c = r["anchor"]
    lo, hi = max(0, a - r["start"]), min(r["length"], b - r["start"])
    if lo >= hi or not known[lo:hi, c].all():
        counts["skipped"] += 1
        return
    same = [(p["start"], p["end"]) for p in calls if p["channel"] == c]
    counts["eligible"] += 1
    counts["exact_hits"] += int((lo, hi) in same)
    intersection = max([0] + [min(y, hi) - max(x, lo) for x, y in same])
    counts["half_covered"] += int(2 * intersection >= hi - lo)


def evaluate(model, corpus, cfg, device, split, panels, limit=None):
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    totals = Metrics()
    groups = defaultdict(Metrics)
    anchors = defaultdict(Counter)
    parent_groups = defaultdict(set)
    held_out = set(cfg.get("exclude_groups", ()))
    for r in rows_for(corpus, split, panels):
        if corpus.parents[r["id"]]["group"] in held_out:
            continue
        if limit is not None and totals.records >= limit:
            break
        parent = corpus.parents[r["id"]]
        view = corpus.view(Window(r["id"], r["start"], r["length"]))
        whole = r["panel"] == "full"
        circular = whole and parent["circular"]
        with autocast(device, cfg):
            probs = predict(model, view.sequence, device, cfg["long_bp"], cfg["overlap"], circular)
        calls = postprocess(
            probs, cfg["thresholds"], circular, cfg["min_len"], cfg["min_gap"], refine=cfg["refine"]
        )
        for c in range(5):
            if TASKS[c // 2] not in cfg["tasks"]:
                view.known[:, c] = False
        bucket = r["panel"] if whole else f"{r['panel']}/{r['length']}"
        if "anchor" in r:
            bucket += f"/{r['task']}"
            if "condition" in r:
                bucket += f"/{r['condition']}"
            _focus_hit(r, calls, view.known, anchors[bucket])
        parent_groups[bucket].add(parent["group"])
        for score in (totals, groups[bucket]):
            score.update(
                probs, view.labels, view.known, calls, view.intervals, cfg["thresholds"], circular
            )
    if not totals.records:
        raise ValueError("Empty evaluation")
    result = totals.compute()
    result["by_panel"] = {
        k: dict(v.compute(), groups=len(parent_groups[k]), anchor=dict(anchors[k]))
        for k, v in groups.items()
    }
    result.update(
        split=split, panels=panels, labels="PlasmidScope silver, only parents annotated for each task"
    )
    return result


def summary(result, tasks):
    values = {key: result["tasks"][key]["base"]["f1"] for key in tasks}
    good = [v for v in values.values() if v is not None]
    return {"raw_base_f1": values, "macro": sum(good) / len(good) if len(good) == len(tasks) else None}


def write_report(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(values, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)
