"""Read the frozen paired predictions and implement the published CDS boundary rule.

Reference for the prokaryote decoder:
https://github.com/GenerTeam/GENERanno/blob/29a93db37ec8b9a44e41502de5dbb4e5cf630830/src/tasks/downstream/cds_annotation.py
"""

import csv
from itertools import combinations

import numpy as np

from genedetect.infer import _join_runs, postprocess
from scripts.bench_predict import GOLD, MODELS, plan
from scripts.score_starts import read_predictions, report

NATIVE = "GENERanno-preset"
SHARED = "GENERanno-shared"


def edge(p, pos, direction):
    """Maximum outward probability drop. Stop at four consecutive low values."""
    threshold = float(p[pos]) * 0.3
    low = 0
    winner = pos
    drop = 0.0
    # Upstream checks the left-hand limit inclusively and the right one exclusively.
    for delta in range(129 if direction == -1 else 128):
        i = pos + delta * direction
        j = i + direction
        if not 0 <= j < len(p):
            break
        low = low + 1 if float(p[i]) <= threshold else 0
        if low >= 4:
            break
        diff = float(p[i] - p[j])
        if diff > drop:
            winner, drop = i, diff
    return winner


def generanno(confidence):
    """Linear prokaryotic preset with outward 128, inward 0, gap 1 and CDS length 4."""
    refined = np.zeros((len(confidence), 5), dtype=bool)
    for c in [0, 1]:
        p = confidence[:, c]
        starts, ends = _join_runs(p > 0.5, False, 1)
        for a, b in zip(starts.tolist(), ends.tolist(), strict=True):
            left = edge(p, a, -1)
            right = edge(p, b - 1, 1)
            refined[left : right + 1, c] = True
    return postprocess(refined, min_gap=1, min_len=4)


def predictions(bits, confidence, circular):
    """The raw thresholded mask and decoded predictions of each arm."""
    mask = np.zeros((len(bits), 5), dtype=bool)
    mask[:, :2] = confidence > 0.5
    yield NATIVE, mask, generanno(confidence)
    raw = np.unpackbits(bits, count=12, axis=1).astype(bool)
    mask = np.zeros_like(mask)
    mask[:, :2] = raw[:, :2]
    for name, m in zip([SHARED, *MODELS[1:]], [mask, raw[:, 2:7], raw[:, 7:12]], strict=True):
        yield name, m, postprocess(m, circular=circular, min_len=4, min_gap=4)


def blocks(rows, root, panels):
    """Check the exact manifest and output shape for every requested batch."""
    for rank in range(3):
        for b, idx in enumerate(plan(rows, 3, rank)):
            if rows[idx[0]]["panel"] not in panels:
                continue
            path = root / "gpu" / "artifacts_run007" / f"shard{rank}" / f"{b:03}.npz"
            yield path, idx


def read_block(path, idx, rows):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["index"], idx):
            raise ValueError(f"Wrong shard indices in {path}")
        masks, conf = data["masks"], data["confidence"]
    if (
        masks.shape != (sum(rows[i]["length"] for i in idx), 2)
        or masks.shape != conf.shape
        or masks.dtype != np.uint8
        or conf.dtype != np.float32
        or not np.isfinite(conf).all()
        or conf.min() < 0
        or conf.max() > 1
    ):
        raise ValueError(f"Bad probability or packed mask in {path}")
    offset = 0
    for i in idx:
        stop = offset + rows[i]["length"]
        yield i, masks[offset:stop], conf[offset:stop]
        offset = stop


def starts(seqid, n, calls):
    # An origin-spanning interval is a single call even on the reverse strand.
    return {
        (
            seqid,
            "+" if r["channel"] == 0 else "-",
            r["start"] if r["channel"] == 0 else (r["end"] - 1) % n,
        )
        for r in calls
        if r["channel"] in (0, 1)
    }


def gold_report(rows, root):
    lengths = {r["id"]: r["length"] for r in rows if r["panel"] == "gold"}
    pred = {k: set() for k in (NATIVE, SHARED, *MODELS[1:])}
    seen = set()
    for path, idx in blocks(rows, root, {"gold"}):
        for i, bits, conf in read_block(path, idx, rows):
            key = rows[i]["id"]
            if key in seen:
                raise ValueError("Duplicate gold record")
            seen.add(key)
            for name, _, calls in predictions(bits, conf, True):
                pred[name].update(starts(key, len(bits), calls))
    if seen != lengths.keys():
        raise ValueError("Incomplete gold panel")
    gff = root / "prodigal.gff"
    if any(
        "start_type=" not in line
        for line in gff.read_text().splitlines()
        if line and not line.startswith("#")
    ):
        raise ValueError("Need complete Prodigal attributes including Edge")
    pred["Prodigal"] = read_predictions(gff, "prodigal", lengths)
    return site_report(pred, lengths)


def site_report(pred, lengths):
    """Positive-only translation starts. All methods must see every whole input."""
    seen = set(lengths)
    if len(seen) != 11 or any(
        not (k in seen and strand in ("+", "-") and 0 <= pos < lengths[k])
        for sites in pred.values()
        for k, strand, pos in sites
    ):
        raise ValueError("Invalid gold predictions")
    with (GOLD / "starts.tsv").open() as f:
        labels = list(csv.DictReader(f, delimiter="\t"))
    ref = {(r["id"], r["strand"], int(r["tis0"])) for r in labels}
    if len(ref) != 101 or len(labels) != 101 or {k for k, _, _ in ref} != seen:
        raise ValueError("Expected 101 unique starts on 11 plasmids")

    def scores(prefix):
        truth = {s for s in ref if s[0].startswith(prefix)}
        return {
            name: report(truth, {s for s in sites if s[0].startswith(prefix)})
            for name, sites in pred.items()
        }

    pairs = []
    for a, b in combinations(pred, 2):
        x, y = ref & pred[a], ref & pred[b]
        pairs.append(
            dict(
                a=a,
                b=b,
                both=len(x & y),
                only_a=len(x - y),
                only_b=len(y - x),
                neither=len(ref - (x | y)),
            )
        )
    return dict(
        overall=scores(""),
        pairs=pairs,
        by_plasmid={k: scores(k) for k in lengths},
        by_strain={
            strain: scores(prefix)
            for strain, prefix in [
                ("D. deserti VCD115", "NC_01252"),
                ("R. denitrificans OCh114", "NC_00838"),
                ("Synechocystis PCC 6803", "NC_0052"),
            ]
        },
    )
