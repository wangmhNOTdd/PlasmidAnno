"""All validation inputs, with original instances and merged coverage scored separately."""

from collections import Counter, defaultdict

import numpy as np
import torch
import torch.distributed as dist

from . import TASKS
from .data import Window
from .engine import autocast
from .evaluation import _focus_hit, rows_for
from .infer import _windows, postprocess
from .metrics import Metrics
from .model import encode
from .parallel import world

PANELS = ("full", "random", "intact", "partial")


def validation_rows(corpus, cfg):
    exclude = set(cfg["exclude_groups"])
    rows = [
        r for r in rows_for(corpus, "val", PANELS) if corpus.parents[r["id"]]["group"] not in exclude
    ]
    counts = Counter(r["panel"] for r in rows)
    if counts != cfg["validation_counts"] or set(counts) != set(PANELS):
        raise ValueError(f"Validation manifest incomplete after holdout: {counts}")
    return rows


def batches(rows, rank, size, max_bp=3_000_000):
    # Each rank gets its own whole inputs. Length buckets permit uniform SDPA.
    for panel in PANELS:
        idx = sorted(
            (i for i, r in enumerate(rows) if r["panel"] == panel),
            key=lambda i: -rows[i]["length"],
        )
        chunk, bp = [], 0
        for i in idx[rank::size]:
            n = rows[i]["length"]
            if chunk and bp + n > max_bp:
                yield chunk
                chunk, bp = [], 0
            chunk.append(i)
            bp += n
        if chunk:
            yield chunk


@torch.inference_mode()
def batch_predict(model, inputs, cfg, device, token_limit=262144):
    """Identical window positions and probability averaging to infer.predict."""
    encoded = [np.asarray(encode(s), dtype=np.int64) for s, _ in inputs]
    offsets = np.cumsum([0] + list(map(len, encoded)))
    sums = np.zeros((offsets[-1], 5), dtype=np.float32)
    weights = np.zeros(offsets[-1], dtype=np.int32)
    jobs = defaultdict(list)
    for i, (seq, circular) in enumerate(inputs):
        for pos in _windows(len(seq), cfg["long_bp"], cfg["overlap"], circular):
            jobs[len(pos)].append((i, pos))
    with autocast(device, cfg):
        for length, items in sorted(jobs.items(), reverse=True):
            width = min(512, max(1, token_limit // length))
            for j in range(0, len(items), width):
                chunk = items[j : j + width]
                tokens = np.stack([encoded[i][pos] for i, pos in chunk])
                ids = torch.as_tensor(tokens, device=device)
                logits = model.from_frozen(model.frozen(ids))
                preds = logits.float().sigmoid().cpu().numpy()
                for y, (i, pos) in zip(preds, chunk, strict=True):
                    where = offsets[i] + pos
                    sums[where] += y
                    weights[where] += 1
    if not weights.all() or not np.isfinite(sums).all():
        raise ValueError("Uncovered or nonfinite validation positions")
    sums /= weights[:, None]
    return np.split(sums, offsets[1:-1])


class Scores:
    def __init__(self):
        self.original = Metrics()
        self.merged = Metrics()
        self.targets = {task: Counter() for task in TASKS}

    def add(self, r, v, circ, probs, cfg):
        calls = postprocess(
            probs, cfg["thresholds"], circ, cfg["min_len"], cfg["min_gap"], refine=cfg["refine"]
        )
        self.original.update(probs, v.labels, v.known, calls, v.intervals, cfg["thresholds"], circ)
        # Merge BEFORE masking. A masked N must not create artificial endpoints.
        runs = postprocess(v.labels, circular=circ, min_gap=1, min_len=1)
        self.merged.update(probs, v.labels, v.known, calls, runs, cfg["thresholds"], circ)
        if "anchor" in r:
            _focus_hit(r, calls, v.known, self.targets[r["task"]])

    def merge(self, other):
        self.original.merge(other.original)
        self.merged.merge(other.merged)
        for task in TASKS:
            self.targets[task].update(other.targets[task])

    def report(self):
        result = self.original.compute()
        merged = self.merged.compute()
        for task in TASKS:
            stats = result["tasks"][task]
            stats["merged_exact"] = merged["tasks"][task]["exact"]
            cnt = self.targets[task]
            if cnt["eligible"]:
                stats["target"] = dict(cnt, exact_recall=cnt["exact_hits"] / cnt["eligible"])
        return dict(records=result["records"], tasks=result["tasks"])


def aggregate(rows, shards):
    indices = [i for indices, _ in shards for i in indices]
    if sorted(indices) != list(range(len(rows))):
        raise ValueError("Validation rows missing or repeated")
    groups = defaultdict(Scores)
    panels = defaultdict(Scores)
    for _, counters in shards:
        for key, scores in counters.items():
            groups[key].merge(scores)
            panels[key.split("/")[0]].merge(scores)
    by_panel = {k: s.report() for k, s in panels.items()}
    expected = Counter(r["panel"] for r in rows)
    if {k: x["records"] for k, x in by_panel.items()} != expected or set(expected) != set(PANELS):
        raise ValueError("Incomplete validation panel counts")
    summary = selection(by_panel)
    return dict(
        split="val",
        records=len(rows),
        summary=summary,
        by_panel=by_panel,
        by_length={k: s.report() for k, s in sorted(groups.items()) if "/" in k},
    )


def selection(panels):
    """Predeclared equal weight across panels, tasks and the two criteria."""

    def mean(track, metric):
        means = []
        for panel in PANELS:
            # Zero reference positives (notably random/array) cannot define
            # recall. Keep their FP counts, omit only the undefined cell.
            values = []
            for task in TASKS:
                stats = panels[panel]["tasks"][task][track]
                if stats["tp"] + stats["fn"]:
                    value = stats[metric]
                    if value is None or not np.isfinite(value):
                        raise ValueError(f"Missing score for {panel}/{task}/{track}/{metric}")
                    values.append(value)
            if not values:
                raise ValueError(f"No positive references in {panel}")
            means.append(sum(values) / len(values))
        return sum(means) / len(means)

    f1 = mean("decoded_base", "f1")
    recall = mean("merged_exact", "recall")
    return dict(
        score=(f1 + recall) / 2,
        coverage_f1=f1,
        merged_recall=recall,
        merged_f1=mean("merged_exact", "f1"),
        instance_f1=mean("exact", "f1"),
        partial_cds_recall=panels["partial"]["tasks"]["CDS"]["target"]["exact_recall"],
    )


def validate_full(model, corpus, cfg, device):
    rank, size = world()
    rows = validation_rows(corpus, cfg)
    indices, counters = [], defaultdict(Scores)
    training = model.training
    model.eval()
    try:
        for batch in batches(rows, rank, size):
            views = []
            for i in batch:
                r = rows[i]
                view = corpus.view(Window(r["id"], r["start"], r["length"]))
                circ = r["panel"] == "full" and corpus.parents[r["id"]]["circular"]
                views.append((view, circ))
            preds = batch_predict(model, [(v.sequence, circ) for v, circ in views], cfg, device)
            for i, (view, circ), probs in zip(batch, views, preds, strict=True):
                r = rows[i]
                key = "full" if r["panel"] == "full" else f"{r['panel']}/{r['length']}"
                counters[key].add(r, view, circ, probs, cfg)
                indices.append(i)
            print(f"validation rank={rank} panel={r['panel']} processed={len(indices)}", flush=True)
    finally:
        model.train(training)
    local = (indices, dict(counters))
    if size == 1:
        return aggregate(rows, [local])
    gathered = [None] * size
    dist.all_gather_object(gathered, local)
    return aggregate(rows, gathered)
