"""Score fixed run007 batches and tools on the same reference windows.

Usage: python -m scripts.bench_score --root runs/compare --jobs 4
--available allows incremental work, without claiming a panel is complete.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from genedetect import TASKS
from genedetect.data import Corpus, Window
from genedetect.evaluation import _focus_hit
from genedetect.metrics import Metrics
from scripts.bench_classic import TOOLS, read_tools
from scripts.bench_decode import NATIVE, SHARED, blocks, gold_report, predictions, read_block
from scripts.bench_predict import MODELS, PANELS, records

TRACKS = ("base", "decoded_base", "exact")
FIELDS = ["known_bases", "known_negatives", "clipped_hits", "clipped_total"]
FIELDS += [k + "_" + j for k in TRACKS for j in ("tp", "fp", "fn")]
FIELDS += ["eligible", "exact_hits", "half_covered"]
KEYS = ["i", "method", "task", "group", "panel", "bp"]
FIELDS += ["iou50_hits", "cut2_hits"]


def corpus_rows():
    c = Corpus("data/v1")
    return c, records(c)[0]


def sample(c, r):
    v = c.view(Window(r["id"], r["start"], r["length"]))
    p = c.parents[r["id"]]
    return v, p["group"], r["panel"] == "full" and p["circular"]


def overlap_checks(r, calls):
    """Check a single target. Only a truly clipped boundary gets 2 bp tolerance."""
    left, right, channel = r["anchor"]
    a, b = left - r["start"], right - r["start"]
    lo, hi = max(0, a), min(r["length"], b)
    tol_left, tol_right = 2 * (a < 0), 2 * (b > r["length"])
    iou = close = False
    for call in calls:
        if call["channel"] != channel:
            continue
        x, y = call["start"], call["end"]
        common = min(hi, y) - max(lo, x)
        if common > 0:
            iou |= 2 * common >= max(hi, y) - min(lo, x)
            close |= abs(x - lo) <= tol_left and abs(y - hi) <= tol_right
    return int(iou), int(close)


def measure(i, r, view, group, circular, name, mask, calls, tasks):
    score = Metrics()
    score.update(mask, view.labels, view.known, calls, view.intervals, circular=circular)
    stats = score.compute()["tasks"]
    for task in tasks:
        s = stats[task]
        if not s["known_bases"]:
            continue
        focus = Counter()
        if r.get("task") == task:
            _focus_hit(r, calls, view.known, focus)
            if focus["eligible"]:
                focus["iou50_hits"], focus["cut2_hits"] = overlap_checks(r, calls)
        parts = [i, name, task, group, r["panel"], r["length"]]
        parts.extend(s[x] for x in FIELDS[:4])
        parts.extend(s[k][j] for k in TRACKS for j in ("tp", "fp", "fn"))
        parts.extend(focus[x] for x in FIELDS[-5:])
        yield parts


def score_neural(c, rows, path, idx):
    for i, bits, conf in read_block(path, idx, rows):
        r = rows[i]
        v, g, circ = sample(c, r)
        for name, mask, calls in predictions(bits, conf, circ):
            tasks = ("CDS",) if name in (SHARED, NATIVE) else TASKS
            yield from measure(i, r, v, g, circ, name, mask, calls, tasks)


def score_tool(c, rows, root, name):
    for i, calls in read_tools(root, rows, c, name).items():
        r = rows[i]
        v, g, circ = sample(c, r)
        mask = np.zeros_like(v.known)
        for call in calls:
            mask[call["start"] : call["end"], call["channel"]] = True
        yield from measure(i, r, v, g, circ, name, mask, calls, [TOOLS[name]])


def write_csv(path, fields, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields)
        w.writerows(rows)
    tmp.replace(path)


def work(job):
    out, root, tool, block = job
    c, rows = corpus_rows()
    if tool:
        result = score_tool(c, rows, root, tool)
    else:
        result = score_neural(c, rows, *block)
    write_csv(out, KEYS + FIELDS, result)
    return out.name


def valid_method(task, panel):
    names = set(MODELS[1:])
    if task == "CDS":
        names.update([NATIVE, SHARED])
    for tool, t in TOOLS.items():
        if t == task and not (tool == "Prodigal" and panel == "full"):
            names.add(tool)
    return names


def ratio(n, d):
    return round(n / d, 8) if d else None


def summarize(counts):
    result = {k: int(v) for k, v in zip(FIELDS, counts, strict=True)}
    for track in TRACKS:
        a, b, c = [result[track + "_" + part] for part in ("tp", "fp", "fn")]
        result[track + "_precision"] = ratio(a, a + b) if result["known_negatives"] else None
        result[track + "_recall"] = ratio(a, a + c)
        result[track + "_f1"] = ratio(2 * a, 2 * a + b + c) if result["known_negatives"] else None
    result.update(
        clipped_recall=ratio(result["clipped_hits"], result["clipped_total"]),
        anchor_exact=ratio(result["exact_hits"], result["eligible"]),
        anchor_half=ratio(result["half_covered"], result["eligible"]),
        anchor_iou50=ratio(result["iou50_hits"], result["eligible"]),
        anchor_cut2=ratio(result["cut2_hits"], result["eligible"]),
    )
    return result


def aggregate(files, corpus, rows, panels):
    # Aggregate after checking that every method scored exactly the same windows.
    seen = defaultdict(set)
    grouped = defaultdict(dict)
    n = Counter()
    for file in files:
        with file.open() as stream:
            reader = csv.reader(stream)
            if next(reader) != KEYS + FIELDS:
                raise ValueError(f"Bad fields in {file}")
            for i, method, task, group, panel, bp, *values in reader:
                if panel not in panels:
                    continue
                i = int(i)
                r = rows[i]
                key = (panel, task, method)
                if (
                    panel != r["panel"]
                    or int(bp) != r["length"]
                    or group != corpus.parents[r["id"]]["group"]
                    or i in seen[key]
                ):
                    raise ValueError("Unexpected or repeated window")
                seen[key].add(i)
                x = np.array(values, dtype=np.int64)
                for length in ["all"] if panel == "full" else ["all", bp]:
                    k = (panel, length, task, method)
                    n[k] += 1
                    if group not in grouped[k]:
                        grouped[k][group] = x.copy()
                    else:
                        grouped[k][group] += x
    for panel in panels:
        for j, task in enumerate(TASKS):
            expected = {
                i
                for i, r in enumerate(rows)
                if r["panel"] == panel and corpus.parents[r["id"]]["counts"][j]
            }
            for name in valid_method(task, panel):
                actual = seen[panel, task, name]
                if actual != expected:
                    raise ValueError(
                        f"Incomplete {panel}/{task}/{name}: {len(actual)} vs {len(expected)}"
                    )
    results = []
    for k, data in sorted(grouped.items()):
        values = summarize(np.stack(list(data.values())).sum(axis=0))
        results.append(
            dict(
                zip(("panel", "bp", "task", "method"), k, strict=True),
                windows=n[k],
                groups=len(data),
                **values,
            )
        )
    return grouped, results


def export(path, table):
    write_csv(path, list(table[0]), [list(r.values()) for r in table])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/compare"))
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    p.add_argument("--available", action="store_true", help="Build partial count files only")
    p.add_argument("--omit-tool", nargs="+", choices=list(TOOLS), default=[])
    p.add_argument("--reuse", action="store_true", help="Only for unchanged, already scored inputs")
    a = p.parse_args()
    if a.omit_tool and not a.available:
        p.error("Partial method lists require --available")
    out = a.root / "windows"
    out.mkdir(exist_ok=True, parents=True)
    c, rows = corpus_rows()
    jobs = []
    for path, idx in blocks(rows, a.root, a.panels):
        if path.exists() or not a.available:
            jobs.append((out / f"{path.parent.name}-{path.stem}.csv", a.root, None, (path, idx)))
    for name in TOOLS:
        if name not in a.omit_tool:
            jobs.append((out / f"{name}.csv", a.root, name, None))
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for f in pool.map(work, [j for j in jobs if not a.reuse or not j[0].exists()]):
            print(f, flush=True)
    if a.available:
        print("Incremental counts only")
        return
    grouped, result = aggregate([j[0] for j in jobs], c, rows, a.panels)
    prefix = "test" if set(a.panels) == set(PANELS) else "-".join(a.panels)
    export(a.root / (prefix + ".csv"), result)
    gold = gold_report(rows, a.root)
    (a.root / "gold.json").write_text(json.dumps(gold, indent=2) + "\n")
    for r in result:
        if r["bp"] == "all":
            print(
                *(
                    r[k]
                    for k in [
                        "panel",
                        "task",
                        "method",
                        "windows",
                        "groups",
                        "base_f1",
                        "decoded_base_f1",
                        "exact_f1",
                        "clipped_recall",
                        "anchor_exact",
                        "anchor_half",
                    ]
                )
            )
    print(gold["overall"])


if __name__ == "__main__":
    main()
