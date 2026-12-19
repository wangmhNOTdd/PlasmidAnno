"""Build test-only reference labels from versioned NCBI records, independent of predictions."""

import argparse
import gzip
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from genedetect.data import Corpus
from genedetect.evaluation import rows_for
from scripts.annotate import read_fasta

ROOT = Path("data/external/benchmark")
GOLD = Path("data/external/starts101")
FRAGMENTS = ("random", "intact", "partial")
URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&rettype=gbwithparts&retmode=text&id="


def sources(corpus):
    keys = {r["id"] for r in rows_for(corpus, "test", FRAGMENTS)}
    gold = dict(read_fasta(GOLD / "plasmids.fasta"))
    if len(keys) != 895 or len(gold) != 11:
        raise ValueError("Frozen input set changed")
    seqs = {}
    for key in sorted(keys):
        p = corpus.parents[key]
        seqs[key.removeprefix("COMPASS_")] = corpus.bases[
            p["offset"] : p["offset"] + p["length"]
        ].tobytes()
    if set(seqs) & set(gold):
        raise ValueError("Gold records overlap test")
    seqs.update({k: v.encode("ascii") for k, v in gold.items()})
    return seqs, set(gold)


def batches(seqs):
    # Bound response sizes and keep accession versions. Cache by request, not order of return.
    keys = sorted(seqs, key=lambda key: (not key.startswith(("NC_", "NZ_")), key))
    for i in range(0, len(keys), 16):
        batch = keys[i : i + 16]
        token = hashlib.sha256(",".join(batch).encode()).hexdigest()[:16]
        yield ROOT / "ncbi" / f"{token}.gb.gz", batch


def fetch(path, keys):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        time.sleep(1 + 3 * attempt)
        try:
            with urlopen(URL + ",".join(keys), timeout=100) as r:
                raw = r.read()
            versions = re.findall(rb"^VERSION +([\w.]+)", raw, flags=re.M)
            if sorted(k.decode() for k in versions) != sorted(keys) or raw.count(b"\n//") != len(keys):
                raise ValueError(f"Incomplete NCBI response for {keys}")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(gzip.compress(raw, compresslevel=3, mtime=0))
            tmp.replace(path)
            return
        except (OSError, ValueError) as e:
            print(path.name, str(e), flush=True)
            if attempt == 3:
                raise


def download():
    seqs, _ = sources(Corpus("data/v1"))
    failed = []
    for i, (path, keys) in enumerate(batches(seqs)):
        try:
            fetch(path, keys)
        except (OSError, ValueError):
            failed.append(path.name)
        print(i + 1, path.name, len(keys), path.exists(), flush=True)
    if failed:
        raise ValueError(f"Missing batches: {failed}")


def is_pseudo(q):
    return "pseudo" in q or "pseudogene" in q


def extract(record, expected, gold=False):
    """Flatten feature parts into strand tracks. Never project an accession onto another version."""
    raw = bytes(record.seq).upper()
    # COMPASS represents IUPAC ambiguity codes as N. A concrete mismatch is fatal.
    if re.sub(rb"[RYSWKMBDHV]", b"N", raw) != expected:
        raise ValueError(f"Sequence mismatch: {record.id}")
    pseudo_tags = {
        tag
        for f in record.features
        if f.type == "gene" and is_pseudo(f.qualifiers)
        for tag in f.qualifiers.get("locus_tag", [])
    }
    stats = Counter(iupac_to_n=sum(x != y for x, y in zip(raw, expected, strict=True)))
    intervals = []
    for f in record.features:
        q = f.qualifiers
        if f.type == "repeat_region" and any(
            v.lower() == "crispr" for k in ("rpt_type", "rpt_family") for v in q.get(k, [])
        ):
            task, ch = "array", 4
        elif f.type in ("CDS", "tRNA"):
            task, ch = f.type, 0 if f.type == "CDS" else 2
        else:
            continue
        stats[task + "_raw"] += 1
        if is_pseudo(q) or pseudo_tags.intersection(q.get("locus_tag", [])):
            stats[task + "_pseudo"] += 1
            continue
        if task == "CDS":
            product = " ".join(q.get("product", [])).strip()
            if not product or product in {"-", "."}:
                stats["CDS_missing_product"] += 1
                continue
            if re.search(r"\bhypothetical\b", product, flags=re.I):
                stats["CDS_hypothetical"] += 1
                continue
        if not f.location:
            raise ValueError(f"Missing location on {record.id}")
        for p in f.location.parts:
            a, b = int(p.start), int(p.end)
            if p.ref or not 0 <= a < b <= len(expected) or (ch != 4 and p.strand not in (1, -1)):
                raise ValueError(f"Bad {task} location on {record.id}")
            intervals.append([a, b, ch + int(ch != 4 and p.strand == -1)])
        stats[task + "_kept"] += 1
    tier = "RefSeq" if record.id.startswith(("NC_", "NZ_")) else "GenBank"
    return dict(
        tier=tier,
        gold=gold,
        length=len(expected),
        sequence=hashlib.sha256(expected).hexdigest(),
        stats=dict(stats),
        intervals=sorted(intervals),
    )


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build():
    from Bio import SeqIO

    corpus = Corpus("data/v1")
    seqs, gold = sources(corpus)
    labels, summary = {}, {}
    for path, keys in batches(seqs):
        with gzip.open(path, "rt") as handle:
            remaining = set(keys)
            for record in SeqIO.parse(handle, "genbank"):
                remaining.remove(record.id)
                entry = extract(record, seqs[record.id], record.id in gold)
                labels[record.id] = entry
                name = "whole_" if entry["gold"] else "fragment_"
                counts = summary.setdefault(name + entry["tier"], Counter())
                counts.update(entry["stats"])
                counts["parents"] += 1
                for task in ("CDS", "tRNA", "array"):
                    counts[task + "_parents"] += int(entry["stats"].get(task + "_kept", 0) > 0)
                    counts[task + "_annotated"] += int(entry["stats"].get(task + "_raw", 0) > 0)
            if remaining:
                raise ValueError(f"Missing references: {remaining}")
    if labels.keys() != seqs.keys():
        raise ValueError("Incorrect annotation set")
    meta = dict(
        corpus=corpus.digest,
        test=hashlib.sha256((corpus.path / "test.jsonl").read_bytes()).hexdigest(),
        starts=hashlib.sha256((GOLD / "starts.tsv").read_bytes()).hexdigest(),
        labels_sha256=fingerprint(labels),
        summary=summary,
    )
    if meta != json.loads(Path("configs/benchmark_reference.json").read_text()):
        raise ValueError("NCBI annotations or inputs have changed. Preserve the frozen snapshot.")
    tmp = ROOT / "labels.part"
    tmp.write_text(json.dumps(labels, sort_keys=True) + "\n")
    tmp.replace(ROOT / "labels.json")
    (ROOT / "manifest.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


def load(corpus):
    meta = json.loads(Path("configs/benchmark_reference.json").read_text())
    labels = json.loads((ROOT / "labels.json").read_text())
    if (
        fingerprint(labels) != meta["labels_sha256"]
        or meta["corpus"] != corpus.digest
        or hashlib.sha256((corpus.path / "test.jsonl").read_bytes()).hexdigest() != meta["test"]
        or hashlib.sha256((GOLD / "starts.tsv").read_bytes()).hexdigest() != meta["starts"]
    ):
        raise ValueError("Reference snapshot changed")
    seqs, gold = sources(corpus)
    if labels.keys() != seqs.keys() or any(
        labels[k]["sequence"] != hashlib.sha256(s).hexdigest() or labels[k]["gold"] != (k in gold)
        for k, s in seqs.items()
    ):
        raise ValueError("Sequence or panel changed")
    return labels


def ref_for(labels, row):
    if row["panel"] not in (*FRAGMENTS, "gold"):
        raise ValueError("Whole COMPASS input is outside this protocol")
    ref = labels[row["id"].removeprefix("COMPASS_")]
    if (
        ref["gold"] != (row["panel"] == "gold")
        or row["start"] < 0
        or row["length"] <= 0
        or row["start"] + row["length"] > ref["length"]
        or ref["gold"] != (row["length"] == ref["length"])
    ):
        raise ValueError("Reference/input mismatch")
    return ref


def eligible(labels, rows, task):
    # Preserve negatives including windows on parents with only excluded CDS.
    field = task + ("_raw" if task == "CDS" else "_kept")
    return {
        i
        for i, r in enumerate(rows)
        if r["panel"] != "full" and ref_for(labels, r)["stats"].get(field, 0)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    if parser.parse_args().fetch:
        download()
    build()
