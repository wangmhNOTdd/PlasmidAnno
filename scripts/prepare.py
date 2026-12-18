"""Build a versioned local dataset from the pinned structural annotation tables."""

import argparse
import csv
import json
import os
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from genedetect import CHANNELS, TASKS
from genedetect.grouping import fingerprint, near_pairs, sketch
from scripts import fetch_sequences as fasta
from scripts.fetch_tables import TABLES, fetch_tables, sha256

RC = str.maketrans("ACGTN", "TGCAN")
SPLITS = ("train", "val", "test")


def rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def annotations(raw, metadata):
    spans = defaultdict(set)
    rnas = defaultdict(list)
    with (raw / "COMPASS.protein_list.tsv").open() as f:
        header = f.readline().split("\t")
        if header[4:7] != ["Start", "End", "Strand"]:
            raise ValueError("Unexpected protein table schema")
        for line in f:
            key, _, _, source, left, right, strand, _ = line.split("\t", 7)
            if key in metadata:
                channel = {"+": 0, "-": 1}[strand]
                spans[key].add((int(left) - 1, int(right), channel))
    for r in rows(raw / "ALL.trna_list.tsv"):
        key = r["Plasmid_ID"]
        if key in metadata and r["tRNA Type"].startswith("tRNA"):
            c = {"forward": 2, "reverse": 3}[r["Strand"]]
            a, b = int(r["Start"]) - 1, int(r["End"])
            spans[key].add((a, b, c))
            rnas[key].append((a, b, c, r["Sequence"].upper()))
    for r in rows(raw / "ALL.CRISPR-Cas_list.tsv"):
        key = r["Plasmid_ID"]
        if key in metadata:
            spans[key].add((int(r["CRISPR_start"]) - 1, int(r["CRISPR_end"]), 4))
    return spans, rnas


def assign_split(records, neighbors, seed):
    """Keep all connected aliases, primary clusters and duplicate sequences together."""
    root = {k: k for k in records}

    def find(k):
        while root[k] != k:
            root[k] = root[root[k]]
            k = root[k]
        return k

    def union(a, b):
        a, b = find(a), find(b)
        root[max(a, b)] = min(a, b)

    seen = {}
    for k, record in records.items():
        alias = k.removeprefix("COMPASS_").removeprefix("NZ_").split(".")[0]
        for kind, val in (
            ("accession", alias),
            ("primary", record["primary"]),
            ("rotation_rc", record["digest"]),
        ):
            if val not in ("", "-", "NA"):
                union(k, seen.setdefault((kind, val), k))
    n_edges = 0
    for a, b in neighbors:
        n_edges += 1
        union(a, b)
    groups = defaultdict(list)
    for k in sorted(root):
        groups[find(k)].append(k)
    strata = defaultdict(list)
    for group, keys in sorted(groups.items()):
        flags = tuple(any(records[k]["counts"][task] > 0 for k in keys) for task in (1, 2))
        strata[flags].append(group)
    rng = random.Random(seed)
    for flags in sorted(strata):
        batch = strata[flags]
        rng.shuffle(batch)
        cut = round(len(batch) / 10)
        for i, group in enumerate(batch):
            split = "test" if i < cut else "val" if i < 2 * cut else "train"
            for key in groups[group]:
                records[key].update(group=group, split=split)
    return n_edges


def summarize(records):
    report = {}
    for name in SPLITS:
        items = [r for r in records.values() if r["split"] == name]
        report[name] = {
            "parents": len(items),
            "bp": sum(r["length"] for r in items),
            "groups": len({r["group"] for r in items}),
            "circular": sum(r["circular"] for r in items),
            "tasks": {
                key: {
                    "intervals": sum(r["counts"][i] for r in items),
                    "parents": sum(r["counts"][i] > 0 for r in items),
                    "groups": len({r["group"] for r in items if r["counts"][i]}),
                }
                for i, key in enumerate(TASKS)
            },
        }
        if not all(v["groups"] for v in report[name]["tasks"].values()):
            raise ValueError(f"{name} lacks support for at least one task")
    return report


def build(raw, directory, seed):
    fetch_tables(raw, offline=True)
    fasta.verify(raw / fasta.NAME)
    metadata = {r["Plasmid_ID"]: r for r in rows(raw / "COMPASS.plasmid_list.download.tsv")}
    spans, rnas = annotations(raw, metadata)
    print("Source tables verified, scanning sequences", flush=True)
    records, sketches, excluded = {}, {}, Counter()
    n_trna, n_features, ambiguous = 0, 0, 0
    with (
        (directory / "bases.bin").open("wb") as bases,
        (directory / "intervals.bin").open("wb") as coords,
    ):
        for key, seq in fasta.iter_sequences(raw / fasta.NAME):
            info = metadata.pop(key)
            if int(info["Size (bp)"]) != len(seq) or seq.strip("ACGTN"):
                raise ValueError(f"Invalid sequence {key}")
            for a, b, c, s in rnas[key]:
                value = seq[a:b]
                if (value if c == 2 else value.translate(RC)[::-1]) != s:
                    raise ValueError(f"tRNA mismatch on {key}")
                n_trna += 1
            if info["Completeness"] != "complete" or any(
                word in info["Host"].lower() for word in ("synthetic", "vector")
            ):
                excluded["metadata"] += 1
                continue
            labels = sorted(spans.pop(key, ()))
            if not labels:
                excluded["no_labels"] += 1
                continue
            if any(not (0 <= a < b <= len(seq)) for a, b, c in labels):
                raise ValueError(f"Coordinate mismatch {key}")
            counts = Counter(min(c // 2, 2) for a, b, c in labels)
            records[key] = dict(
                id=key,
                length=len(seq),
                offset=bases.tell(),
                first=n_features,
                counts=[counts[i] for i in range(3)],
                circular=info["Topology"] == "circular",
                primary=info["Primary_Cluster_ID"],
                digest=fingerprint(seq),
            )
            sketches[key] = sketch(seq)
            bases.write(seq.encode("ascii"))
            ambiguous += seq.count("N")
            coords.write(np.asarray(labels, dtype="<i4").tobytes())
            n_features += len(labels)
    if metadata:
        raise ValueError(f"Missing {len(metadata)} FASTA records")
    print("Grouping reference parents", flush=True)
    edges = assign_split(records, near_pairs(sketches), seed)
    with (directory / "parents.jsonl").open("w") as out:
        for key in sorted(records):
            print(json.dumps(records[key], sort_keys=True), file=out)
    report = dict(
        version=1,
        channels=CHANNELS,
        split_seed=seed,
        excluded=dict(excluded),
        near_pairs=edges,
        repeated_fingerprints=len(records) - len({r["digest"] for r in records.values()}),
        trna_checked=n_trna,
        ambiguous=ambiguous,
        splits=summarize(records),
        sources={**{k: v["sha256"] for k, v in TABLES.items()}, fasta.NAME: fasta.SHA256},
        files={k: sha256(directory / k) for k in ("parents.jsonl", "bases.bin", "intervals.bin")},
    )
    (directory / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["splits"], indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=Path("data/raw"))
    cli.add_argument("--out", type=Path, default=Path("data/v1"))
    cli.add_argument("--seed", type=int, default=20261218)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists. Use --out for a fresh snapshot.")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        build(args.raw, Path(tmp), args.seed)
        os.rename(tmp, args.out)


if __name__ == "__main__":
    main()
