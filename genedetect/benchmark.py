"""Test-only counts for GENERanno-style decoded strand tracks on individual inputs."""

from collections import Counter

import numpy as np

from .infer import _join_runs


def runs(mask, known):
    """Use visible ends, never manufacture an endpoint by cutting a run at an N."""
    starts, ends = _join_runs(mask, False, 1)
    return {(a, b) for a, b in zip(starts.tolist(), ends.tolist(), strict=True) if known[a:b].all()}


def counts(pred, truth, known):
    """Per-track input arrays. Boundaries need both transitions but allow interior gaps."""
    if pred.shape != truth.shape or pred.ndim != 1 or pred.shape != known.shape:
        raise ValueError("Mismatched tracks")
    p, t = runs(pred, known), runs(truth, known)
    ps, pe = {x for x, _ in p}, {y for _, y in p}
    ts, te = {x for x, _ in t}, {y for _, y in t}
    return Counter(
        known_bp=int(known.sum()),
        predicted_bp=int((pred & known).sum()),
        reference_bp=int((truth & known).sum()),
        matched_bp=int((pred & truth & known).sum()),
        predicted_runs=len(p),
        reference_runs=len(t),
        start_hits=len(ps & ts),
        end_hits=len(pe & te),
        predicted_boundary_hits=sum(a in ts and b in te for a, b in p),
        reference_boundary_hits=sum(a in ps and b in pe for a, b in t),
        exact_hits=len(p & t),
    )


def rates(row):
    def div(a, b):
        return a / b if b else None

    metrics = {}
    for key in ["base", "start", "end", "boundary", "exact"]:
        unit = "bp" if key == "base" else "runs"
        predicted = row["predicted_" + unit]
        reference = row["reference_" + unit]
        if key == "boundary":
            ph, rh = row["predicted_boundary_hits"], row["reference_boundary_hits"]
        else:
            ph = rh = row["matched_bp" if key == "base" else key + "_hits"]
        metrics[key + "_precision"] = div(ph, predicted)
        metrics[key + "_recall"] = div(rh, reference)
        metrics[key + "_f1"] = (
            div(2 * ph * rh, ph * reference + rh * predicted)
            if ph and rh
            else (0.0 if predicted or reference else None)
        )
    return metrics


def targets(entry, start, n):
    """Filter on the parent, then clip eligible features to the input."""
    result = np.zeros((n, 5), dtype=bool)
    for a, b, c in entry["intervals"]:
        if a >= start + n:
            break
        if b > start:
            result[max(0, a - start) : min(n, b - start), c] = True
    return result


def decode(calls, n, circular):
    mask = np.zeros((n, 5), dtype=bool)
    for r in calls:
        a, b, c = r["start"], r["end"], r["channel"]
        if not (0 <= a < n and a < b <= (n + a if circular else n) and 0 <= c < 5):
            raise ValueError("Unexpected prediction coordinates")
        mask[a:b, c] = True
        if b > n:
            mask[: b - n, c] = True
    return mask


def paired_differences(groups, models, draws=4000, seed=20261219):
    """Paired differences for random RefSeq inputs, resampling whole parent groups."""
    table = []
    for task, bp in sorted(
        {(t, b) for panel, tier, b, t, _ in groups if (panel, tier) == ("random", "RefSeq")}
    ):
        data = {k[-1]: v for k, v in groups.items() if k[:-1] == ("random", "RefSeq", bp, task)}
        if len(data) < 2 or not models.intersection(data):
            continue
        ids = sorted(next(iter(data.values())))
        keys = (
            "matched_bp",
            "reference_bp",
            "predicted_bp",
            "exact_hits",
            "reference_runs",
            "predicted_runs",
        )
        for method, g in data.items():
            if sorted(g) != ids:
                raise ValueError("Unequal group sets")
        # Draw once for every method, preserving the within-plasmid correlations across lengths.
        rng = np.random.default_rng(seed)
        weights = np.vstack(
            [np.ones(len(ids)), rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=draws)]
        )
        ref = None
        values = {}
        for method, g in data.items():
            x = np.asarray([[g[i][k] for k in keys] for i in ids])
            if ref is not None and not np.array_equal(ref, x[:, [1, 4]]):
                raise ValueError("Unequal group denominators")
            ref = x[:, [1, 4]]
            a, b, c, d, e, f = (weights @ x).T
            values[method] = {
                key: np.divide(n, den, out=np.full_like(n, np.nan), where=den > 0)
                for key, n, den in (
                    ("base_f1", 2 * a, b + c),
                    ("exact_recall", d, e),
                    ("exact_f1", 2 * d, e + f),
                )
            }
        for model in sorted(models.intersection(data)):
            for other in sorted(data.keys() - {model}):
                for metric, scores in values[model].items():
                    diff = scores - values[other][metric]
                    if not np.isfinite(diff[0]):
                        continue
                    samples = diff[1:][np.isfinite(diff[1:])]
                    if not len(samples):
                        continue
                    lo, hi = np.quantile(samples, [0.025, 0.975])
                    table.append(
                        dict(
                            task=task,
                            bp=bp,
                            a=model,
                            b=other,
                            metric=metric,
                            difference=float(diff[0]),
                            lo=float(lo),
                            hi=float(hi),
                            valid=len(samples),
                            groups=len(ids),
                        )
                    )
    return table
