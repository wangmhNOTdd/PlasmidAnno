"""Streaming metrics for independent coverage tracks with partial labels."""

from collections import Counter
from operator import index

import numpy as np

from . import CHANNELS, GROUPS, TASKS
from .infer import postprocess, threshold_mask


def _ratio(a, b):
    return a / b if b else None


def _report(counts):
    result = {
        name: counts[name]
        for name in (
            "known_bases",
            "known_negatives",
            "unknown_bases",
            "ignored_predictions",
            "ignored_references",
            "clipped_total",
            "clipped_hits",
        )
    }
    result["clipped_recall"] = _ratio(counts["clipped_hits"], counts["clipped_total"])
    for key in ("base", "decoded_base", "exact", "interior_exact", "edge_exact"):
        tp, fp, fn = (counts[key, part] for part in ("tp", "fp", "fn"))
        result[key] = dict(
            tp=tp,
            fp=fp,
            fn=fn,
            recall=_ratio(tp, tp + fn),
            precision=_ratio(tp, tp + fp) if counts["known_negatives"] else None,
            f1=_ratio(2 * tp, 2 * tp + fp + fn) if counts["known_negatives"] else None,
        )
    return result


def _coordinates(row, n, circular):
    c, a, b = (index(row[k]) for k in ("channel", "start", "end"))
    if not (0 <= c < len(CHANNELS) and 0 <= a < n and a < b <= (n + a if circular else n)):
        raise ValueError(f"Invalid interval {(c, a, b)} for length {n} and circular={circular}")
    return c, a, b


def _intervals(rows, known, circular, counts, decoded=None):
    # A multiset preserves coincident source instances and penalizes duplicates.
    n = len(known)
    spans, clipped = Counter(), Counter()
    for row in rows:
        c, a, b = _coordinates(row, n, circular)
        wrap = max(0, b - n)
        if decoded is not None:
            decoded[a:b, c] = True
            decoded[:wrap, c] = True
        if not known[a:b, c].all() or not known[:wrap, c].all():
            counts[c]["ignored_predictions" if decoded is not None else "ignored_references"] += 1
            continue
        key = (c, a, b) if b - a < n else (c, 0, n)
        spans[key] += 1
        if row.get("clipped_left") or row.get("clipped_right"):
            clipped[key] += 1
    return spans, clipped


class Metrics:
    """Accumulate per-record counts without keeping sequences or predictions.

    Base rates consider all known positions. Exact rates compare original visible
    spans one-to-one, omitting spans with any unlabelled position. Rates without
    denominators are None. Precision and F1 also require known negatives. Metrics
    against automatic labels measure agreement with those labels.
    """

    def __init__(self):
        self.records = 0
        self._counts = [Counter() for _ in CHANNELS]

    def update(self, probs, targets, known, predictions, reference=None, thresholds=0.5, circular=False):
        """Add one record with [L,5] arrays and 0-based half-open interval lists.

        Supply the original references, with clipped_left or clipped_right set
        for genuinely truncated intervals. If omitted, use target runs for a
        coverage-only diagnostic that merges overlapping reference instances.
        """
        raw = threshold_mask(probs, thresholds)
        targets, known = np.asarray(targets), np.asarray(known)
        if targets.shape != raw.shape or known.shape != raw.shape:
            raise ValueError("targets and known must have the same shape as probabilities")
        if not np.all((known == 0) | (known == 1)):
            raise ValueError("Known mask must be binary")
        known = known.astype(bool, copy=False)
        if np.any(known & (targets != 0) & (targets != 1)):
            raise ValueError("Targets at known positions must be binary")
        positive = known & (targets == 1)
        negative = known & ~positive
        decoded = np.zeros_like(known)
        counts = [Counter() for _ in CHANNELS]
        if reference is None:
            reference = postprocess(positive, circular=circular, min_gap=1, min_len=1)
        called, _ = _intervals(predictions, known, circular, counts, decoded)
        expected, partial = _intervals(reference, known, circular, counts)
        for c, a, b in called.keys() | expected.keys():
            p, t = called[c, a, b], expected[c, a, b]
            hit = min(p, t)
            edge = not circular and (a == 0 or b == len(known))
            for label in ("exact", "edge_exact" if edge else "interior_exact"):
                counts[c][label, "tp"] += hit
                counts[c][label, "fp"] += p - hit
                counts[c][label, "fn"] += t - hit
            counts[c]["clipped_hits"] += min(hit, partial[c, a, b])
            counts[c]["clipped_total"] += partial[c, a, b]
        for c, stats in enumerate(counts):
            pos = positive[:, c]
            stats["known_negatives"] += int(negative[:, c].sum())
            stats["known_bases"] += int(known[:, c].sum())
            stats["unknown_bases"] += len(known) - stats["known_bases"]
            for label, pred in (("base", raw[:, c]), ("decoded_base", decoded[:, c])):
                stats[label, "tp"] += int((pred & pos).sum())
                stats[label, "fp"] += int((pred & negative[:, c]).sum())
                stats[label, "fn"] += int((~pred & pos).sum())
            self._counts[c].update(stats)
        self.records += 1

    def merge(self, other):
        """Pool integer counts across disjoint windows before computing ratios."""
        for dest, src in zip(self._counts, other._counts, strict=True):
            dest.update(src)
        self.records += other.records

    def compute(self):
        """Pool counts over evaluable bases or intervals, then calculate rates."""
        return {
            "records": self.records,
            "channels": {name: _report(c) for name, c in zip(CHANNELS, self._counts)},
            "tasks": {
                task: _report(sum((self._counts[c] for c in indices), Counter()))
                for task, indices in zip(TASKS, GROUPS)
            },
            "micro": _report(sum(self._counts, Counter())),
        }
