"""Paired nonparametric bootstrap by the frozen parent cluster, never by slice."""

import csv
from collections import defaultdict

import numpy as np

from scripts.bench_predict import PANELS
from scripts.bench_score import FIELDS, aggregate, corpus_rows, export

SEED = 20261219
DRAWS = 4000


def paired_matrix(methods, groups):
    """Compute count matrices, one per method. Resampling indices must be shared."""
    keys = sorted(groups[methods[0]])
    data = []
    for method in methods:
        if groups[method].keys() != set(keys):
            raise ValueError("Group ids disagree")
        data.append(np.stack([groups[method][key] for key in keys]))
    data = np.stack(data)
    shared = ["known_bases", "known_negatives", "clipped_total", "eligible"]
    for key in shared:
        vals = data[:, :, FIELDS.index(key)]
        if np.any(vals != vals[0]):
            raise ValueError(f"Reference mismatch in {key}")
    for track in ("base", "decoded_base", "exact"):
        total = sum(data[:, :, FIELDS.index(track + "_" + tag)] for tag in ("tp", "fn"))
        if np.any(total != total[0]):
            raise ValueError("Reference mismatch in " + track)
    return data


def measures(totals):
    parts = dict(zip(FIELDS, np.moveaxis(totals, -1, 0), strict=True))
    stats = {}

    def div(a, b):
        return np.divide(a, b, where=b > 0, out=np.full(a.shape, np.nan))

    for tag in ("base", "decoded_base", "exact"):
        t, p, n = (parts[tag + "_" + s] for s in ("tp", "fp", "fn"))
        stats[tag + "_f1"] = div(2 * t, 2 * t + p + n)
    stats["clipped_recall"] = div(parts["clipped_hits"], parts["clipped_total"])
    for tag, field in [
        ("anchor_exact", "exact_hits"),
        ("anchor_iou50", "iou50_hits"),
        ("anchor_cut2", "cut2_hits"),
    ]:
        stats[tag] = div(parts[field], parts["eligible"])
    return stats


def cut_types(r):
    """Report visible boundaries separately from windows inside one feature."""
    a, b, channel = r["anchor"]
    left, right = a < r["start"], b > r["start"] + r["length"]
    if left and right:
        return ("both",)
    if not (left or right):
        raise ValueError("Expected a clipped target")
    if r["task"] == "array":
        return ("one",)
    return ("one", "5p" if left == (channel % 2 == 0) else "3p")


def cut_table(files, rows):
    """After completeness checks, stratify the partial panel by the cut end."""
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.zeros(4, np.int64))))
    cols = ("eligible", "exact_hits", "iou50_hits", "cut2_hits")
    for path in files:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if row["panel"] != "partial" or row["eligible"] != "1":
                    continue
                r = rows[int(row["i"])]
                if r["task"] != row["task"]:
                    raise ValueError("Unexpected target task")
                for tag in cut_types(r):
                    groups[r["task"], tag][row["method"]][row["group"]] += [int(row[x]) for x in cols]
    results = []
    for (task, cut), methods in sorted(groups.items()):
        expected = None
        for method, parts in sorted(methods.items()):
            den = {g: int(v[0]) for g, v in parts.items()}
            if expected is not None and den != expected:
                raise ValueError("Inconsistent cut denominators")
            expected = den
            total = np.stack(list(parts.values())).sum(axis=0)
            rec = dict(task=task, cut=cut, method=method, groups=len(parts))
            rec.update(zip(cols, total, strict=True))
            for metric, count in zip(("exact", "iou50", "cut2"), total[1:], strict=True):
                rec["anchor_" + metric] = round(float(count / total[0]), 8)
            results.append(rec)
    return results


def paired(groups, panels=PANELS, draws=DRAWS):
    results = []
    for panel, bp, task in sorted({k[:3] for k in groups}):
        if panel not in panels or (bp != "all" and not (panel == "random" and task == "CDS")):
            continue
        subset = {k[3]: v for k, v in groups.items() if k[:3] == (panel, bp, task)}
        names = sorted(subset)
        data = paired_matrix(names, subset)
        n = data.shape[1]
        rng = np.random.default_rng(SEED)
        # Every draw is the sum of n whole clusters with replacement.
        w = rng.multinomial(n, np.full(n, 1 / n), size=draws)
        totals = np.vstack([np.ones((1, n)), w]) @ data.transpose(1, 0, 2).reshape(n, -1)
        values = measures(totals.reshape(draws + 1, len(names), len(FIELDS)))
        for a in ("run006", "run005"):
            for b in names:
                if b == a or (a == "run005" and b == "run006"):
                    continue
                for key, series in values.items():
                    diffs = series[:, names.index(a)] - series[:, names.index(b)]
                    if not np.isfinite(diffs[0]):
                        continue
                    obs = diffs[1:][np.isfinite(diffs[1:])]
                    if not obs.size:
                        continue
                    lo, hi = np.quantile(obs, [0.025, 0.975])
                    results.append(
                        dict(
                            panel=panel,
                            bp=bp,
                            task=task,
                            metric=key,
                            a=a,
                            b=b,
                            difference=round(float(diffs[0]), 8),
                            lo=round(float(lo), 8),
                            hi=round(float(hi), 8),
                            groups=n,
                            valid_draws=len(obs),
                        )
                    )
    return results


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/compare"))
    a = p.parse_args()
    c, rows = corpus_rows()
    files = sorted((a.root / "windows").glob("*.csv"))
    data, _ = aggregate(files, c, rows, PANELS)
    export(a.root / "paired.csv", paired(data))
    export(a.root / "cuts.csv", cut_table(files, rows))
