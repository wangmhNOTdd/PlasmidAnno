"""Memory-mapped records, interval projection and deterministic sampling."""

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import CHANNELS, GROUPS


@dataclass(frozen=True)
class Window:
    id: str
    start: int
    length: int


@dataclass
class View:
    sequence: str
    labels: np.ndarray
    known: np.ndarray
    intervals: list[dict]


def project(features, counts, start, length, n):
    """Intersect original [a,b) with a possibly wrapping window of at most one turn."""
    labels = np.zeros((length, len(CHANNELS)), dtype=bool)
    known = np.zeros_like(labels)
    # Missing whole-parent task is unknown. Background on an annotated parent
    # is weak supervision from that source, not a verified biological negative.
    for count, channels in zip(counts, GROUPS, strict=True):
        if count:
            known[:, channels] = True
    refs = []
    stop = start + length
    for offset in (0, n) if stop > n else (0,):
        idx = (features[:, 0] < stop - offset) & (features[:, 1] > start - offset)
        for a, b, c in features[idx].tolist():
            a, b = a + offset - start, b + offset - start
            lo, hi = max(0, a), min(length, b)
            labels[lo:hi, c] = True
            refs.append(dict(channel=c, start=lo, end=hi, clipped_left=a < 0, clipped_right=b > length))
    return labels, known, refs


class Corpus:
    def __init__(self, directory):
        self.path = Path(directory)
        text = (self.path / "manifest.json").read_bytes()
        self.digest = hashlib.sha256(text).hexdigest()
        self.manifest = json.loads(text)
        if self.manifest["version"] != 1 or tuple(self.manifest["channels"]) != CHANNELS:
            raise ValueError("Incompatible data version or channel order")
        with (self.path / "parents.jsonl").open() as f:
            self.parents = {r["id"]: r for r in map(json.loads, f)}
        self.bases = np.memmap(self.path / "bases.bin", dtype="u1", mode="r")
        self.coords = np.memmap(self.path / "intervals.bin", dtype="<i4", mode="r").reshape(-1, 3)

    def features(self, key):
        p = self.parents[key]
        return self.coords[p["first"] : p["first"] + sum(p["counts"])]

    def view(self, w):
        p = self.parents[w.id]
        n, base = p["length"], p["offset"]
        if not (0 <= w.start < n and 0 < w.length <= n) or (
            w.start + w.length > n and not p["circular"]
        ):
            raise ValueError(f"Invalid window {w}")
        end = w.start + w.length
        seq = self.bases[base + w.start : base + min(end, n)].tobytes()
        if end > n:
            seq += self.bases[base : base + end - n].tobytes()
        y, known, refs = project(self.features(w.id), p["counts"], w.start, w.length, n)
        known[np.frombuffer(seq, dtype="u1") == ord("N")] = False
        return View(seq.decode("ascii"), y, known, refs)


def anchor_range(n, a, b, width, mode):
    """Feasible linear starts for a fixed reference. Empty list means impossible."""
    if not (0 <= a < b <= n and 1 <= width <= n):
        raise ValueError("Invalid anchor or width")
    left, right = max(0, a - width + 1), min(b - 1, n - width)
    if mode == "intact":
        pairs = [(max(0, b - width), min(a, n - width))]
    elif mode == "partial":
        # Partition partial windows by whether the lower endpoint is missing.
        pairs = [(left, min(right, a, b - width - 1)), (max(left, a + 1), right)]
    elif mode == "intersect":
        pairs = [(left, right)]
    else:
        raise ValueError(mode)
    return [(lo, hi) for lo, hi in pairs if lo <= hi]


def choose_start(rng, ranges):
    k = rng.randrange(sum(hi - lo + 1 for lo, hi in ranges))
    for lo, hi in ranges:
        if k <= hi - lo:
            return lo + k
        k -= hi - lo + 1
    raise AssertionError("Empty range")


@dataclass(frozen=True)
class Event:
    main: Window
    short: Window | None
    offset: int
    focus: int | None


class Sampler:
    """Index-addressed sampling makes resume and consistency ablations comparable."""

    def __init__(self, corpus, seed, long_bp, short_bp, mix, focus_fraction, tasks=(0, 1, 2)):
        if not (1 < long_bp <= 8192 and short_bp and all(0 < w < long_bp for w in short_bp)):
            raise ValueError("Require 0 < short widths < long width <= 8192")
        if len(mix) != 3 or any(w < 0 for w in mix) or sum(mix) <= 0 or not 0 <= focus_fraction <= 1:
            raise ValueError("Invalid mixture")
        self.corpus, self.seed = corpus, seed
        self.width, self.short_bp, self.mix, self.fraction = long_bp, short_bp, mix, focus_fraction
        self.tasks = tuple(tasks)
        self.pools = {}
        for task in (None, *self.tasks):
            groups = defaultdict(list)
            needed = self.tasks if task is None else [task]
            for key, r in corpus.parents.items():
                if r["split"] == "train" and any(r["counts"][i] for i in needed):
                    groups[r["group"]].append(key)
            if not groups:
                raise ValueError(f"No train groups for {task}")
            self.pools[task] = list(groups.values())

    def sample(self, index):
        rng = random.Random(f"{self.seed}/event/{index}")
        mode = rng.choices(("long", "short", "pair"), weights=self.mix)[0]
        focus = rng.choice(self.tasks) if rng.random() < self.fraction else None
        key = rng.choice(rng.choice(self.pools[focus]))
        parent = self.corpus.parents[key]
        n = parent["length"]
        length = min(self.width, n)
        options = [i for i in self.short_bp if i < length]
        if mode == "long" or not options:
            mode = "long"
            width = length
        else:
            width = rng.choice(options)
        if focus is None:
            start = rng.randrange(n if parent["circular"] else n - width + 1)
        else:
            spans = self.corpus.features(key)
            a, b, _ = rng.choice(spans[spans[:, 2] // 2 == focus]).tolist()
            how = rng.choice(("intact", "partial")) if mode != "long" else "intersect"
            ranges = anchor_range(n, a, b, width, how) or anchor_range(n, a, b, width, "intersect")
            start = choose_start(rng, ranges)
        short = Window(key, start, width)
        if mode != "pair":
            return Event(short, None, 0, focus)
        if parent["circular"]:
            offset = rng.randrange(length - width + 1)
        else:
            offset = rng.randint(max(0, start + length - n), min(start, length - width))
        return Event(Window(key, (start - offset) % n, length), short, offset, focus)
