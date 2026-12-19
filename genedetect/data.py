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
        return self._crop(rng, mode, focus, key)

    def _crop(self, rng, mode, focus, key, anchor=None):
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
            if anchor is None:
                spans = self.corpus.features(key)
                anchor = rng.choice(spans[spans[:, 2] // 2 == focus]).tolist()
            a, b, _ = anchor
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


class BalancedSampler(Sampler):
    """Two parents, one tRNA interval and one array interval per global update."""

    def __init__(self, corpus, seed, long_bp, short_bp, mix, exclude_groups):
        super().__init__(corpus, seed, long_bp, short_bp, mix, 0)
        excluded = set(exclude_groups)
        if excluded.difference(r["group"] for r in corpus.parents.values()):
            raise ValueError("Unknown holdout group")
        self.decks = {None: defaultdict(list), 1: defaultdict(list), 2: defaultdict(list)}
        for key, p in corpus.parents.items():
            g = p["group"]
            if p["split"] != "train" or g in excluded:
                continue
            self.decks[None][g].append((key, None))
            if any(p["counts"][1:]):
                for a, b, channel in corpus.features(key).tolist():
                    if channel >= 2:
                        self.decks[channel // 2][g].append((key, (a, b, channel)))
        self.sizes = {t: sum(map(len, groups.values())) for t, groups in self.decks.items()}
        if not all(self.sizes.values()):
            raise ValueError("Empty sampling pool after holdout")
        # After every rare interval was targeted once, rotate through groups,
        # then parents. Otherwise many-copy plasmids can dominate every cycle.
        self.by_group = {}
        for task in (1, 2):
            groups = {}
            for g, entries in self.decks[task].items():
                group = defaultdict(list)
                for key, anchor in entries:
                    group[key].append(anchor)
                groups[g] = list(group.items())
            self.by_group[task] = groups
        self._orders = {}

    def _draw(self, task, index):
        if task is not None and index >= self.sizes[task]:
            groups = self.by_group[task]
            epoch, pos = divmod(index - self.sizes[task], len(groups))
            tag = ("repeat", task, epoch)
            if tag not in self._orders:
                rng = random.Random(f"{self.seed}/repeat/{task}/{epoch}")
                self._orders[tag] = rng.sample(list(groups), len(groups))
            g = self._orders[tag][pos]
            parents = groups[g]
            rng = random.Random(f"{self.seed}/group/{task}/{g}")
            key, anchors = parents[(epoch + rng.randrange(len(parents))) % len(parents)]
            return key, anchors[(epoch // len(parents) + rng.randrange(len(anchors))) % len(anchors)]
        cycle, position = divmod(index, self.sizes[task])
        if (task, cycle) not in self._orders:
            # Spread each group over the cycle. Keep original lists immutable
            # so that resume can reconstruct an arbitrary cycle directly.
            rng = random.Random(f"{self.seed}/deck/{task}/{cycle}")
            order = []
            for values in self.decks[task].values():
                phase = rng.random()
                for i, value in enumerate(rng.sample(values, len(values))):
                    order.append(((i + phase) / len(values), value))
            self._orders[task, cycle] = [v for _, v in sorted(order)]
        return self._orders[task, cycle][position]

    def sample(self, index):
        step, slot = divmod(index, 4)
        focus = (None, None, 1, 2)[slot]
        key, anchor = self._draw(focus, 2 * step + slot if focus is None else step)
        rng = random.Random(f"{self.seed}/event/{index}")
        mode = rng.choices(("long", "short", "pair"), weights=self.mix)[0]
        return self._crop(rng, mode, focus, key, anchor)


def event_tag(event):
    """A small additive checksum for matching actual multi-rank updates to replay."""
    return int.from_bytes(hashlib.sha256(repr(event).encode()).digest()[:7], "big")


class CoverageSampler(Sampler):
    """One epoch includes all tiles, plus one short view per rare reference."""

    def __init__(self, corpus, seed, long_bp, short_bp, overlap, exclude_groups, paired_fraction):
        super().__init__(corpus, seed, long_bp, short_bp, [1, 0, 0], 0)
        excluded = set(exclude_groups)
        if excluded.difference(p["group"] for p in corpus.parents.values()):
            raise ValueError("Unknown holdout group")
        if not 0 <= overlap < long_bp or not 0 <= paired_fraction <= 1:
            raise ValueError("Invalid tiling or pairing")
        self.paired_fraction = paired_fraction
        self.parents = [
            k for k, p in corpus.parents.items() if p["split"] == "train" and p["group"] not in excluded
        ]
        self.deck = []
        for key in self.parents:
            n = corpus.parents[key]["length"]
            # Always include the rightmost base. On circles the entire grid
            # is rotated together, so a random shift cannot introduce gaps.
            for a in range(0, n, long_bp - overlap):
                self.deck.append((key, min(a, max(n - long_bp, 0)), None))
                if a + long_bp >= n:
                    break
        self.tiles = len(self.deck)
        for key in self.parents:
            if any(corpus.parents[key]["counts"][1:]):
                for a, b, channel in corpus.features(key).tolist():
                    if channel >= 2:
                        self.deck.append((key, None, (a, b, channel)))
        self.events = (len(self.deck) + 3) // 4 * 4
        self.epoch = None

    def _shuffle(self, epoch):
        rng = random.Random(f"{self.seed}/coverage/{epoch}")
        self.shifts = {
            key: rng.randrange(p["length"]) if p["circular"] else 0
            for key in self.parents
            for p in [self.corpus.parents[key]]
        }
        self.order = list(range(self.events))
        rng.shuffle(self.order)
        self.epoch = epoch

    def sample(self, index):
        epoch, slot = divmod(index, self.events)
        if epoch != self.epoch:
            self._shuffle(epoch)
        rng = random.Random(f"{self.seed}/view/{index}")
        j = self.order[slot]
        if j >= len(self.deck):
            # Round up to a complete global batch, never drop the last tiles.
            return self._crop(rng, "short", None, rng.choice(self.parents))
        key, start, anchor = self.deck[j]
        if anchor is not None:
            return self._crop(rng, "short", anchor[2] // 2, key, anchor)
        n = self.corpus.parents[key]["length"]
        length = min(self.width, n)
        main = Window(key, (start + self.shifts[key]) % n, length)
        options = [w for w in self.short_bp if w < length]
        if not options or rng.random() >= self.paired_fraction:
            return Event(main, None, 0, None)
        width = rng.choice(options)
        offset = rng.randrange(length - width + 1)
        return Event(main, Window(key, (main.start + offset) % n, width), offset, None)
