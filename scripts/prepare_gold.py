"""Merge the positive-only references, checking start contexts against training."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from genedetect.data import Corpus
from genedetect.grouping import fingerprint
from scripts.annotate import read_fasta
from scripts.gold_starts import build as build_seven


def read_sites(root):
    sequences, sites = {}, {}
    for folder in ("gold_starts", "cya"):
        fasta = dict(read_fasta(root / folder / "plasmids.fasta"))
        if sequences.keys() & fasta.keys():
            raise ValueError("Duplicate reference accession")
        sequences.update(fasta)
        with (root / folder / "starts.tsv").open() as f:
            for row in csv.DictReader(f, delimiter="\t"):
                key, strand = row["id"], row["strand"]
                a, b = int(row["start"]), int(row["end"])
                pos = int(row.get("tis0", row.get("first_base")))
                if (
                    not 0 <= a < b <= len(fasta[key])
                    or strand not in ("+", "-")
                    or pos != (a if strand == "+" else b - 1)
                ):
                    raise ValueError("Inconsistent translation-start coordinates")
                site = (key, strand, pos)
                if site in sites:
                    raise ValueError(f"Repeated start {site}")
                sites[site] = row.get("source_doi", row.get("source"))
    if len(sequences) != 11 or len(sites) != 101 or set(sequences) != {k for k, _, _ in sites}:
        raise ValueError("Incomplete reference collection")
    return sequences, sites


def check_overlap(corpus, excluded, sequences, sites):
    import ahocorasick

    patterns = ahocorasick.Automaton()
    fingerprints = {fingerprint(s) for s in sequences.values()}
    for key, strand, pos in sites:
        seq = sequences[key]
        padded = seq[-50:] + seq + seq[:50]
        word = padded[pos : pos + 101]
        for query in (word, word.translate(str.maketrans("ACGT", "TGCA"))[::-1]):
            patterns.add_word(query, True)
    patterns.make_automaton()
    counts = Counter()
    for key, p in corpus.parents.items():
        if p["split"] not in ("train", "val"):
            continue
        status = "reserved" if p["group"] in excluded else p["split"]
        counts[status] += 1
        start = p["offset"]
        seq = corpus.bases[start : start + p["length"]].tobytes().decode()
        if p["circular"]:
            seq += seq[:100]
        if p["digest"] in fingerprints or next(patterns.iter(seq), None) is not None:
            if status != "reserved":
                raise ValueError(f"Unreserved reference or exact start context match: {key}")
            counts["matching_reserved"] += 1
    return dict(counts)


def main():
    from scripts.gold_cya import build as build_four

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/balanced.json"))
    parser.add_argument("--root", type=Path, default=Path("data/external"))
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    corpus = Corpus(cfg["data"])
    build_seven(cfg["data"], args.root / "gold_starts", offline=not args.fetch)
    build_four(args.root / "cya", fetch=args.fetch)
    sequences, sites = read_sites(args.root)
    checked = check_overlap(corpus, set(cfg["exclude_groups"]), sequences, sites)
    out = args.root / "starts101"
    out.mkdir(exist_ok=True)
    with (out / "plasmids.fasta").open("w") as f:
        for key, seq in sorted(sequences.items()):
            print(">" + key, file=f)
            for off in range(0, len(seq), 80):
                print(seq[off : off + 80], file=f)
    with (out / "starts.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "strand", "tis0", "source"])
        for site in sorted(sites):
            writer.writerow([*site, sites[site]])
    print(f"Checked {checked}. Wrote {len(sequences)} plasmids and {len(sites)} starts to {out}")


if __name__ == "__main__":
    main()
