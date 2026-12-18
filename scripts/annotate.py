"""Predict structural coverage from a GeneDetect checkpoint on DNA FASTA records."""

import argparse
import csv
import gzip
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from genedetect import CHANNELS, GROUPS, TASKS
from genedetect.engine import autocast, read_checkpoint
from genedetect.infer import postprocess, predict


def read_fasta(path):
    """Read one sequence at a time, preserving a position for each IUPAC base."""
    seen, parts, key = set(), [], None
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    ambiguity = str.maketrans("RYSWKMBDHV", "N" * 10)
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if key is not None:
                    if not parts:
                        raise ValueError(f"Empty record {key!r}")
                    yield key, "".join(parts)
                fields = line[1:].split(maxsplit=1)
                if not fields or fields[0] in seen:
                    raise ValueError(f"Missing or duplicate identifier on line {number}")
                key, parts = fields[0], []
                seen.add(key)
            else:
                if key is None:
                    raise ValueError(f"Expected a FASTA header on line {number}")
                bases = "".join(line.split())
                if not bases.isascii() or set(bases.upper()) - set("ACGTRYSWKMBDHVN"):
                    raise ValueError(f"Expected ungapped IUPAC DNA on line {number}")
                parts.append(bases.upper().translate(ambiguity))
    if key is None or not parts:
        raise ValueError("Empty FASTA or final record")
    yield key, "".join(parts)


def _write_call(table, gff, key, length, uid, task, call):
    channel = CHANNELS[call["channel"]]
    strand = channel[-1] if channel[-1] in "+-" else "."
    score = f"{call['score']:.8g}"
    left, right = int(call["edge_left"]), int(call["edge_right"])
    start, end = call["start"], call["end"]
    pieces = [(start, min(end, length))]
    if end > length:
        pieces.append((0, end - length))
    for i, (a, b) in enumerate(pieces, 1):
        part = f"{i}/{len(pieces)}"
        table.writerow([key, uid, task, strand, a, b, score, left, right, part])
        if gff is not None:
            attrs = f"ID={uid};Name={task}_coverage;part={part};edge_left={left};edge_right={right}"
            print(
                quote(key, safe=""),
                "GeneDetect",
                "region",
                a + 1,
                b,
                score,
                strand,
                ".",
                attrs,
                file=gff,
                sep="\t",
            )


def annotate(checkpoint, fasta, out, *, gff3=None, device="cpu", base=None, circular=False):
    """Return counts of input records and output intervals before wrap splitting."""
    outputs = [Path(out)] + ([Path(gff3)] if gff3 is not None else [])
    paths = [Path(checkpoint), Path(fasta), *outputs]
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Use distinct paths for inputs and outputs")
    model, record = read_checkpoint(checkpoint, device, base=base)
    cfg = record["cfg"]
    del record
    model.eval()
    active = {c: name for name, cols in zip(TASKS, GROUPS) if name in cfg["tasks"] for c in cols}
    count = records = 0
    # A malformed late record must not leave a plausible-looking partial output.
    with ExitStack() as stack:
        files = []
        for path in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = NamedTemporaryFile("w", dir=path.parent, newline="", encoding="utf-8", delete=False)
            stack.callback(Path(handle.name).unlink, missing_ok=True)
            files.append(stack.enter_context(handle))
        table = csv.writer(files[0], delimiter="\t", lineterminator="\n")
        table.writerow("seqid id task strand start end score edge_left edge_right part".split())
        gff = files[1] if gff3 is not None else None
        if gff is not None:
            print("##gff-version 3", file=gff)
        for key, sequence in read_fasta(Path(fasta)):
            records += 1
            if gff is not None:
                print(f"##sequence-region {quote(key, safe='')} 1 {len(sequence)}", file=gff)
            with autocast(device, cfg):
                probs = predict(model, sequence, device, cfg["long_bp"], cfg["overlap"], circular)
            calls = postprocess(
                probs, cfg["thresholds"], circular, cfg["min_len"], cfg["min_gap"], refine=cfg["refine"]
            )
            for call in calls:
                task = active.get(call["channel"])
                if task is not None:
                    count += 1
                    _write_call(table, gff, key, len(sequence), f"gd{count}", task, call)
        for f in files:
            f.close()
        for f, path in zip(files, outputs):
            Path(f.name).replace(path)
    return records, count


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Uses the checkpoint's tasks, window, overlap, thresholds and decoder. "
            "Scores average coverage probabilities. Linear edge flags indicate contact "
            "with the input ends. Wrapped parts share one ID and score."
        ),
    )
    parser.add_argument("--checkpoint", required=True, type=Path, help="Trained checkpoint (.pt)")
    parser.add_argument(
        "--fasta",
        required=True,
        type=Path,
        help="DNA FASTA or .gz, unique IDs. Ambiguous IUPAC bases map to N.",
    )
    parser.add_argument("--out", required=True, type=Path, help="TSV, 0-based half-open intervals")
    parser.add_argument(
        "--gff3", type=Path, help="Also write 1-based closed GFF3 regions, no translations"
    )
    parser.add_argument(
        "--circular",
        action="store_true",
        help="All inputs are complete circles. Omit for linear contigs.",
    )
    parser.add_argument("--device", default="cpu", help="Torch device (default cpu)")
    parser.add_argument(
        "--base", type=Path, help="Relocated frozen model directory with matching digest"
    )
    records, count = annotate(**vars(parser.parse_args(argv)))
    print(f"{records} records, {count} predicted coverage intervals")


if __name__ == "__main__":
    main()
