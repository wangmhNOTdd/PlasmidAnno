"""Frozen fragment comparison and whole-plasmid test. Never used for model selection."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from genedetect import GROUPS, TASKS
from genedetect.benchmark import counts, decode, paired_differences, rates, targets
from genedetect.data import Corpus
from genedetect.engine import init, read_checkpoint, settings
from genedetect.evaluation import write_report
from genedetect.infer import postprocess
from genedetect.validation import batch_predict
from scripts.bench_classic import TOOLS, read_tools
from scripts.bench_decode import (
    NATIVE,
    SHARED,
    blocks,
    generanno,
    predictions,
    read_block,
    site_report,
    starts,
)
from scripts.bench_predict import CONFIG, MODELS, infer, plan, records, sequence
from scripts.benchmark_reference import FRAGMENTS, eligible, fingerprint, load, ref_for
from scripts.fetch_model import fetch

PANELS = (*FRAGMENTS, "gold")
CDS = ("CDS",)


def cached(root, rows):
    """Use only run007's raw decisions, never its references or older counts."""
    for path, indices in blocks(rows, root, PANELS):
        for i, bits, conf in read_block(path, indices, rows):
            for name, _, calls in predictions(bits, conf, rows[i]["panel"] == "gold"):
                yield i, name, calls


def batches(rows, pools=1, rank=0):
    for batch in plan(rows, pools, rank):
        if rows[batch[0]]["panel"] in PANELS:
            yield batch


def neural(corpus, rows, gold, model, cfg, device, name, *, pools=1, rank=0):
    for batch in batches(rows, pools, rank):
        inputs = [sequence(corpus, rows[i], gold) for i in batch]
        if name is None:
            packed, conf = infer(inputs, [model], cfg, device)
            pos = 0
            for i, (seq, circ) in zip(batch, inputs, strict=True):
                end = pos + len(seq)
                mask = np.zeros((len(seq), 5), dtype=bool)
                mask[:, :2] = np.unpackbits(packed[pos:end], count=2, axis=1)
                yield i, NATIVE, generanno(conf[pos:end])
                yield i, SHARED, postprocess(mask, circular=circ)
                pos = end
        else:
            probs = batch_predict(model, inputs, cfg, device)
            for i, (_, circ), p in zip(batch, inputs, probs, strict=True):
                yield (
                    i,
                    name,
                    postprocess(
                        p, cfg["thresholds"], circ, cfg["min_len"], cfg["min_gap"], refine=cfg["refine"]
                    ),
                )


def prodigal_whole(path, rows):
    ids = {r["id"]: i for i, r in enumerate(rows) if r["panel"] == "gold"}
    result = {i: [] for i in ids.values()}
    seen = set()
    with path.open() as f:
        for line in f:
            if line.startswith("# Sequence Data:"):
                key = line.split('seqhdr="')[1].split('"')[0]
                if key in seen or f"seqlen={rows[ids[key]]['length']};" not in line:
                    raise ValueError("Invalid Prodigal sequence header")
                seen.add(key)
            elif not line.startswith("#") and line.strip():
                key, _, kind, a, b, _, strand, _, attrs = line.strip().split("\t")
                if (
                    key not in seen
                    or kind != "CDS"
                    or strand not in ("+", "-")
                    or "start_type=" not in attrs
                ):
                    raise ValueError("Bad Prodigal output")
                result[ids[key]].append(
                    dict(
                        start=int(a) - 1,
                        end=int(b),
                        channel=int(strand == "-"),
                        edge="start_type=Edge" in attrs,
                    )
                )
    if seen != ids.keys():
        raise ValueError("Missing gold plasmids")
    return result


def tools(root, corpus, rows, labels, allowed):
    manifest = json.loads((root / "complete.json").read_text())
    expected = {
        "prodigal.gff",
        "aragorn_linear.txt",
        "aragorn_circular.txt",
        "trnascan.out",
        "minced.gff",
        "piler.json",
        *(f"fragments{i}.gff" for i in range(4)),
    }
    if (
        manifest["reference"] != fingerprint(labels)
        or not expected.issubset(manifest["files"])
        or any(
            hashlib.sha256((root / k).read_bytes()).hexdigest() != manifest["files"][k] for k in expected
        )
    ):
        raise ValueError("Incomplete or incompatible tool outputs")
    for name, task in TOOLS.items():
        indices = allowed[task]
        if name == "Prodigal":
            indices = {i for i in indices if rows[i]["panel"] != "gold"}
        result = read_tools(root, rows, corpus, name, indices=indices)
        if name == "Prodigal":
            result.update(prodigal_whole(root / "prodigal.gff", rows))
        for i, calls in result.items():
            yield i, name, calls


class Benchmark:
    """Score exactly the same eligible inputs for every method supporting a task."""

    def __init__(self, corpus, rows, gold, labels):
        self.corpus, self.rows, self.gold, self.labels = corpus, rows, gold, labels
        self.allowed = {t: eligible(labels, rows, t) for t in TASKS}
        self.sites = {}
        self.groups = defaultdict(lambda: defaultdict(Counter))
        self.all_inputs = {i for i, r in enumerate(rows) if r["panel"] in PANELS}

    def add(self, methods, stream):
        seen = {m: set() for m in methods}
        for m, tasks in methods.items():
            if "CDS" in tasks:
                self.sites[m] = set()
        for i, m, calls in stream:
            if m not in seen or i in seen[m] or i not in self.all_inputs:
                raise ValueError(f"Unexpected or repeated input {i}/{m}")
            seen[m].add(i)
            r = self.rows[i]
            entry = ref_for(self.labels, r)
            seq, circ = sequence(self.corpus, r, self.gold)
            if circ and m in self.sites:
                self.sites[m].update(starts(r["id"], len(seq), [c for c in calls if not c.get("edge")]))
            group = r["id"] if circ else self.corpus.parents[r["id"]]["group"]
            truth = targets(entry, r["start"], len(seq))
            pred = decode(calls, len(seq), circ)
            known = np.frombuffer(seq.encode("ascii"), dtype=np.uint8) != ord("N")
            for t in methods[m]:
                if i not in self.allowed[t]:
                    continue
                stats = Counter(inputs=1)
                for c in GROUPS[TASKS.index(t)]:
                    stats.update(counts(pred[:, c], truth[:, c], known))
                for bp in ["all"] if circ else ["all", str(len(seq))]:
                    key = (r["panel"], entry["tier"], bp, t, m)
                    self.groups[key][group].update(stats)
        for m, tasks in methods.items():
            expected = self.allowed[tasks[0]] if m in TOOLS else self.all_inputs
            if seen[m] != expected:
                raise ValueError(f"Incomplete {m}: {len(seen[m])} of {len(expected)}")
            print(f"{m} checked {len(seen[m])} inputs", flush=True)

    def result(self):
        tables = dict(fragments=[], genbank=[], whole_reference=[], diagnostics=[])
        refs = {}
        for (panel, tier, bp, task, method), groups in sorted(self.groups.items()):
            row = Counter()
            for g in groups.values():
                row.update(g)
            if panel == "random":
                dest = "fragments" if tier == "RefSeq" else "genbank"
            elif panel == "gold":
                dest = "whole_reference"
            else:
                dest = "diagnostics"
            key = (panel, tier, bp, task)
            check = tuple(row[k] for k in ("inputs", "known_bp", "reference_bp", "reference_runs"))
            if refs.setdefault(key, check) != check:
                raise ValueError("Unpaired reference counts")
            tables[dest].append(
                dict(
                    panel=panel,
                    source=tier,
                    bp=bp,
                    task=task,
                    method=method,
                    groups=len(groups),
                    **row,
                    **rates(row),
                )
            )
        lengths = {k: len(s) for k, s in self.gold.items()}
        return dict(gold_starts=site_report(self.sites, lengths) if self.sites else None, **tables)


def run(
    out,
    *,
    cached_root=None,
    tool_root=None,
    checkpoint=None,
    shards=None,
    baseline=False,
    device="cpu",
    data="data/v1",
    base=None,
    name="checkpoint",
):
    corpus = Corpus(data)
    rows, gold = records(corpus)
    labels = load(corpus)
    bench = Benchmark(corpus, rows, gold, labels)
    meta = dict(
        reference=fingerprint(labels),
        corpus=corpus.digest,
        inputs=dict(Counter(rows[i]["panel"] for i in bench.all_inputs)),
    )
    if tool_root:
        if not (tool_root / "complete.json").is_file():
            raise ValueError("NCBI tool run missing or incomplete. Run bench_tools --ncbi first.")
        bench.add(
            {k: (v,) for k, v in TOOLS.items()}, tools(tool_root, corpus, rows, labels, bench.allowed)
        )
    if cached_root:
        bench.add(
            {NATIVE: CDS, SHARED: CDS, **{m: TASKS for m in MODELS[1:]}}, cached(cached_root, rows)
        )
        meta["cached"] = "run007"
    if baseline:
        cfg = settings(CONFIG)
        if base:
            cfg["base"] = str(base)
        fetch(Path(cfg["base"]), check=True)
        model = init(cfg, device).eval()
        bench.add({NATIVE: CDS, SHARED: CDS}, neural(corpus, rows, gold, model, cfg, device, None))
        del model
    if checkpoint:
        if name in (*TOOLS, NATIVE, SHARED, *MODELS):
            raise ValueError("Reserved method name")
        if shards:
            import torch

            from scripts.benchmark_shard import read_shards

            ck = torch.load(checkpoint, map_location="meta", weights_only=True)
            if ck["corpus"] != corpus.digest:
                raise ValueError("Checkpoint and dataset differ")
        else:
            model, ck = read_checkpoint(checkpoint, device, corpus=corpus, base=base)
        cfg = ck["cfg"]
        if not set(settings(CONFIG)["exclude_groups"]) <= set(cfg.get("exclude_groups", [])):
            raise ValueError("Checkpoint lacks gold holdout groups")
        meta["checkpoint"] = dict(
            name=name, step=ck["step"], sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        )
        if shards:
            stream = read_shards(shards, rows, gold, meta["checkpoint"]["sha256"], name)
        else:
            stream = neural(corpus, rows, gold, model.eval(), cfg, device, name)
        bench.add({name: TASKS}, stream)
    result = bench.result()
    models = {name} if checkpoint else set(MODELS[1:])
    result["paired"] = paired_differences(bench.groups, models)
    write_report(out, dict(meta=meta, **result))
    print(json.dumps(dict(meta=meta, gold=result["gold_starts"]["overall"])))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--run007", type=Path, help="Root containing the three cached inference shards")
    modes.add_argument(
        "--baseline", action="store_true", help="Run both GENERanno decoders from the base"
    )
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--shards", type=Path, help="Use validated split inference from benchmark_shard")
    p.add_argument("--name", default="checkpoint")
    p.add_argument("--tools", type=Path, help="Outputs of bench_tools --ncbi")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.shards and not args.checkpoint:
        p.error("--shards requires --checkpoint")
    if not any([args.run007, args.baseline, args.checkpoint, args.tools]):
        p.error("Specify --checkpoint, --baseline, --run007 or --tools")
    run(
        args.out,
        cached_root=args.run007,
        tool_root=args.tools,
        checkpoint=args.checkpoint,
        shards=args.shards,
        baseline=args.baseline,
        name=args.name,
        device=args.device,
    )


if __name__ == "__main__":
    main()
