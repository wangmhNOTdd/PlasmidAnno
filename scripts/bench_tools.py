"""Collect classical predictions on each test window with an evaluable task.

The gold run uses only the original FASTA. Its positive labels stay local.
"""

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from genedetect.data import Corpus
from scripts.annotate import read_fasta
from scripts.bench_predict import GOLD, records, sequence
from scripts.benchmark_reference import eligible, fingerprint, load


def inputs(root, ncbi=False):
    c = Corpus("data/v1")
    rows, gold = records(c)
    if ncbi:
        labels = load(c)
        trna, array = (eligible(labels, rows, task) for task in ("tRNA", "array"))
    for kind in ("trna_linear", "trna_circular", "array"):
        with (root / f"{kind}.fa").open("w") as f:
            for i, r in enumerate(rows):
                if ncbi:
                    if kind == "array":
                        if i not in array:
                            continue
                    elif i not in trna or (r["panel"] == "gold") != (kind == "trna_circular"):
                        continue
                else:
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


def piler_single(root):
    """PILER-CR can cluster repeats across inputs. Isolate each linear coordinate system."""
    reports = {}
    with TemporaryDirectory(dir=root) as tmp:
        source, output = Path(tmp) / "one.fa", Path(tmp) / "one.out"
        for key, seq in read_fasta(root / "array.fa"):
            if key in reports:
                raise ValueError("Duplicate array input")
            source.write_text(f">{key}\n{seq}\n")
            subprocess.run(["pilercr", "-quiet", "-in", source, "-out", output], check=True)
            reports[key] = output.read_text()
            output.unlink()
    (root / "piler.json").write_text(json.dumps(reports) + "\n")


def receipt(root):
    files = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in root.iterdir()
        if f.is_file() and f.suffix != ".fa" and f.name != "complete.json"
    }
    (root / "complete.json").write_text(
        json.dumps(dict(reference=fingerprint(load(Corpus("data/v1"))), files=files), sort_keys=True)
        + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    stages = ["inputs", "prodigal", "fragments", "aragorn", "trnascan", "piler", "minced"]
    p.add_argument("stages", nargs="*", help="Legacy run007 stages")
    p.add_argument(
        "--ncbi", action="store_true", help="Complete test protocol, fragments plus whole gold"
    )
    a = p.parse_args()
    if (a.ncbi and a.stages) or (not a.ncbi and (not a.stages or set(a.stages) - set(stages))):
        p.error("Choose --ncbi or explicit legacy stages")
    root = a.root
    root.mkdir(exist_ok=True, parents=True)
    if a.ncbi:
        if any(root.iterdir()):
            p.error("Choose a new output directory for a complete NCBI run")
        a.stages = stages
    for stage in a.stages:
        print(stage, flush=True)
        if stage == "inputs":
            inputs(root, a.ncbi)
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
                    if not (root / f"trna_{kind}.fa").stat().st_size:
                        out.write(">end\n")
                        continue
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
                    *(
                        f
                        for f in (root / "trna_linear.fa", root / "trna_circular.fa")
                        if f.stat().st_size
                    ),
                ],
                check=True,
            )
        elif stage == "piler" and a.ncbi:
            piler_single(root)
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

    if a.ncbi:
        receipt(root)


if __name__ == "__main__":
    main()
