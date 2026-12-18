"""Compare strand-specific 5' boundaries against a positive-only reference."""

import argparse
import csv
import json
import re
from pathlib import Path

from scripts.annotate import read_fasta


def read_predictions(path, fmt, lengths):
    sites, seen = set(), set()
    with path.open() as f:
        if fmt == "prodigal":
            for line in f:
                if line.startswith("#"):
                    match = re.search(r'seqhdr="([^"\s]+)', line)
                    if match:
                        seen.add(match.group(1))
                    continue
                if not line.strip():
                    continue
                key, _, kind, left, right, _, strand, _, attrs = line.rstrip().split("\t")
                seen.add(key)
                if kind != "CDS" or "start_type=Edge" in attrs:
                    continue
                if not 1 <= int(left) <= int(right) <= lengths[key] or strand not in ("+", "-"):
                    raise ValueError("Invalid CDS prediction")
                sites.add((key, strand, int(left if strand == "+" else right) - 1))
        else:
            for row in csv.DictReader(f, delimiter="\t"):
                key, strand = row["seqid"], row["strand"]
                seen.add(key)
                if row["task"] != "CDS":
                    continue
                left, right = int(row["start"]), int(row["end"])
                if not 0 <= left < right <= lengths[key] or strand not in ("+", "-"):
                    raise ValueError("Invalid CDS prediction")
                # Circular wrap: high-coordinate part 1 is first on +, low part 2 first on -.
                i, n = map(int, row["part"].split("/"))
                if i == (1 if strand == "+" else n):
                    sites.add((key, strand, left if strand == "+" else right - 1))
    if seen != set(lengths):
        raise ValueError(f"Check missing/extra accessions before scoring: {seen ^ set(lengths)}")
    return sites


def report(ref, predicted):
    hits = ref & predicted
    return {
        "hits": len(hits),
        "verified": len(ref),
        "recall": len(hits) / len(ref),
        "predicted_starts": len(predicted),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=Path("data/external/starts101"))
    parser.add_argument("--genedetect", type=Path, required=True, help="GeneDetect TSV")
    parser.add_argument("--prodigal", type=Path, required=True, help="Prodigal GFF")
    args = parser.parse_args()
    lengths = {k: len(s) for k, s in read_fasta(args.gold / "plasmids.fasta")}
    with (args.gold / "starts.tsv").open() as f:
        ref = {(r["id"], r["strand"], int(r["tis0"])) for r in csv.DictReader(f, delimiter="\t")}
    if len(ref) != 101 or set(k for k, _, _ in ref) != set(lengths):
        raise ValueError("Expected the complete reference")
    a = read_predictions(args.genedetect, "genedetect", lengths)
    b = read_predictions(args.prodigal, "prodigal", lengths)

    def compare(sites, x, y):
        return dict(
            genedetect=report(sites, x),
            prodigal=report(sites, y),
            both=len(sites & x & y),
            only_genedetect=len((sites & x) - y),
            only_prodigal=len((sites & y) - x),
            neither=len(sites - (x | y)),
        )

    by_plasmid = {
        k: compare(*({s for s in group if s[0] == k} for group in (ref, a, b))) for k in lengths
    }
    by_strain = {}
    for strain, prefix in [
        ("D. deserti VCD115", "NC_01252"),
        ("R. denitrificans OCh114", "NC_00838"),
        ("Synechocystis PCC 6803", "NC_0052"),
    ]:
        by_strain[strain] = compare(
            *({s for s in group if s[0].startswith(prefix)} for group in (ref, a, b))
        )
    print(
        json.dumps(
            dict(overall=compare(ref, a, b), by_strain=by_strain, by_plasmid=by_plasmid), indent=2
        )
    )


if __name__ == "__main__":
    main()
