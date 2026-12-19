"""Collect classical predictions on each test window with an evaluable task.

The gold run uses only the original FASTA. Its positive labels stay local.
"""

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from genedetect.data import Corpus
from scripts.bench_predict import GOLD, records, sequence


def inputs(root):
    c = Corpus("data/v1")
    rows, gold = records(c)
    for kind in ("trna_linear", "trna_circular", "array"):
        with (root / f"{kind}.fa").open("w") as f:
            for i, r in enumerate(rows):
                if r["panel"] == "gold":
                    continue
                p = c.parents[r["id"]]
                if kind == "array":
                    if not p["counts"][2]:
                        continue
                elif not p["counts"][1] or (r["panel"] == "full" and p["circular"]) != (
                    kind == "trna_circular"
                ):
                    continue
                seq, _ = sequence(c, r, gold)
                print(f">w{i}", seq, sep="\n", file=f)


def fragments(root):
    c = Corpus("data/v1")
    rows, gold = records(c)

    def worker(rank):
        fa = root / f"fragments{rank}.fa"
        with fa.open("w") as f:
            for i in range(rank, len(rows), 4):
                r = rows[i]
                if r["panel"] in ("gold", "full"):
                    continue
                seq, _ = sequence(c, r, gold)
                print(f">w{i}", seq, sep="\n", file=f)
        subprocess.run(
            ["prodigal", "-p", "meta", "-q", "-i", fa, "-f", "gff", "-o", root / f"fragments{rank}.gff"],
            check=True,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(4)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "stages",
        nargs="+",
        choices=["inputs", "prodigal", "fragments", "aragorn", "trnascan", "piler", "minced"],
    )
    a = p.parse_args()
    root = a.root
    root.mkdir(exist_ok=True, parents=True)
    for stage in a.stages:
        print(stage, flush=True)
        if stage == "inputs":
            inputs(root)
        elif stage == "fragments":
            fragments(root)
        elif stage == "prodigal":
            subprocess.run(
                [
                    "prodigal",
                    "-p",
                    "meta",
                    "-q",
                    "-i",
                    GOLD / "plasmids.fasta",
                    "-f",
                    "gff",
                    "-o",
                    root / "prodigal.gff",
                ],
                check=True,
            )
        elif stage == "aragorn":
            for kind, mode in (("circular", "-c"), ("linear", "-l")):
                with (root / f"aragorn_{kind}.txt").open("w") as out:
                    subprocess.run(
                        ["aragorn", "-t", "-w", mode, root / f"trna_{kind}.fa"], stdout=out, check=True
                    )
        elif stage == "trnascan":
            extra = ["-c", os.environ["TRNA_CONF"]] if os.getenv("TRNA_CONF") else []
            subprocess.run(
                [
                    "tRNAscan-SE",
                    "-B",
                    "--thread",
                    "4",
                    *extra,
                    "-o",
                    root / "trnascan.out",
                    root / "trna_linear.fa",
                    root / "trna_circular.fa",
                ],
                check=True,
            )
        elif stage == "piler":
            subprocess.run(
                ["pilercr", "-quiet", "-in", root / "array.fa", "-out", root / "piler.out"], check=True
            )
        elif stage == "minced":
            subprocess.run(
                [
                    "java",
                    "-jar",
                    os.environ["MINCED_JAR"],
                    "-gff",
                    root / "array.fa",
                    root / "minced.gff",
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
