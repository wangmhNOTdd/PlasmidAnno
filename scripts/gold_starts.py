"""Build a positive-only reference for translation starts on seven intact plasmids.

The full intervals are strand-aware reference CDSs (0-based, half-open, including
the stop codon). Only the translation starts have N-terminal evidence. Unlisted
sites are unknown. All seven plasmids were in v1 train; hold out their groups.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from xml.etree.ElementTree import fromstring
from zipfile import ZipFile

from genedetect.data import Corpus
from scripts.annotate import read_fasta
from scripts.fetch_tables import ROOT, sha256

MGM = "https://raw.githubusercontent.com/karlgem/metagenemark-2/3389a6bb306acea87ab3ccb63c47281aadafb273/data"
GENELM = "https://raw.githubusercontent.com/Bioinformatics-UM6P/GeneLM/f05cabfd0be2f2b940612d24032880758b4da8a1"
# Both Roseobacter files are byte-identical to the corresponding MGM release above.
SOURCES = {
    "Deinococcus_deserti_VCD115_uid58615": (
        {"NC_012527": 15, "NC_012528": 12, "NC_012529": 16},
        "ce459747e9200301024310c37cffd75efe886fdf91376b6fd7f0ad4dff34dd30",
        "1a5d985d760617e2e4cb9ce245bb2383479a09c85f50a4b353b0bcc3d88565ff",
        "10.1093/gbe/evu069",
    ),
    "Roseobacter_denitrificans_Och114": (
        {"NC_008386.1": 4, "NC_008387.1": 6, "NC_008388.1": 1, "NC_008389.1": 2},
        "19c1630fdd946923829290a8c6258e4b5e1a219426028536d62abef668e4e5e0",
        "fcc65480231254955a04d64fe6b1130810574ef82f3f46132362820cc20489bc",
        "10.1074/mcp.O113.032854",
    ),
}
S3_URL = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC4007540.1/supp_evu069_deGroot_SupplementaryTables.xlsx"
)
S3_HASH = "efa78a69a7608e9f995350609f1cea612b89c6be95d0d37e846f2159d86248ad"


def fetch(url, path, digest, offline):
    if not path.exists() and not offline:
        path.parent.mkdir(parents=True, exist_ok=True)
        with (
            urlopen(url, timeout=90) as response,
            NamedTemporaryFile(dir=path.parent, delete=False) as f,
        ):
            temp = Path(f.name)
            try:
                f.write(response.read())
                f.flush()
                if sha256(temp) != digest:
                    raise ValueError(f"Source changed: {url}")
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
    if sha256(path) != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def de_groot_s3(path):
    """Table S3 column H: (N) marks the N-terminal peptide, independently of x/X."""
    with ZipFile(path) as book:
        strings = ["".join(item.itertext()) for item in fromstring(book.read("xl/sharedStrings.xml"))]
        sheet = fromstring(book.read("xl/worksheets/sheet3.xml"))
    for row in sheet.findall(".//{*}row"):
        cells = {}
        for cell in row.findall("{*}c"):
            col = cell.get("r").rstrip("0123456789")
            value = cell.findtext("{*}v")
            if value:
                cells[col] = strings[int(value)] if cell.get("t") == "s" else value
        if "(N)" in cells.get("H", "") and "p" in cells["G"]:
            yield cells["G"], int(cells["B"]) - 1, int(cells["C"]), cells["D"]


def build(data, out, offline=False):
    corpus = Corpus(data)
    raw = out / "raw"
    records, rows, de_groot = {}, [], set()
    for name, (counts, fa_hash, gff_hash, doi) in SOURCES.items():
        de = name.startswith("Deinococcus")
        fa_base = MGM if de else f"{GENELM}/webtool/input/verified_sequence"
        gff_base = MGM if de else f"{GENELM}/benchmark/results"
        fa = fetch(f"{fa_base}/{name}/sequence.fasta", raw / name / "sequence.fasta", fa_hash, offline)
        gff = fetch(f"{gff_base}/{name}/verified.gff", raw / name / "verified.gff", gff_hash, offline)
        seqs = dict(read_fasta(fa))
        ids = {key: key if "." in key else key + ".1" for key in counts}
        for key, accession in ids.items():
            parent = corpus.parents["COMPASS_" + accession]
            offset = parent["offset"]
            local = corpus.bases[offset : offset + parent["length"]].tobytes()
            if not parent["circular"] or seqs[key].encode() != local:
                raise ValueError(f"v1 sequence mismatch: {accession}")
            records[accession] = seqs[key]
        seen = Counter()
        for line in gff.read_text().splitlines():
            key, _, kind, left, right, _, strand, phase, attributes = line.split("\t")
            if key not in counts:
                continue
            start, end = int(left) - 1, int(right)
            if (
                kind != "CDS"
                or phase != "0"
                or strand not in ("+", "-")
                or not 0 <= start < end <= len(seqs[key])
            ):
                raise ValueError(line)
            segment = seqs[key][start:end]
            if strand == "-":
                segment = segment.translate(str.maketrans("ACGT", "TGCA"))[::-1]
            if (
                len(segment) % 3
                or segment[-3:] not in {"TAA", "TAG", "TGA"}
                or f"codon={segment[:3]}" not in attributes
            ):
                raise ValueError(f"Inconsistent reference CDS: {line}")
            gene = attributes.split()[0].removeprefix("gene_id=")
            if de:
                de_groot.add((gene, start, end, strand))
            tis = start if strand == "+" else end - 1
            rows.append((ids[key], start, end, strand, tis, gene, doi))
            seen[key] += 1
        if seen != counts:
            raise ValueError(f"Unexpected number of starts for {name}: {seen}")
    if len({(x[0], x[3], x[4]) for x in rows}) != len(rows):
        raise ValueError("Duplicate translation starts")
    if de_groot != set(de_groot_s3(fetch(S3_URL, raw / "deGroot.xlsx", S3_HASH, offline))):
        raise ValueError("Plasmid N-termini disagree with de Groot et al. Table S3")
    with (out / "plasmids.fasta").open("w") as fa, (out / "starts.tsv").open("w") as tsv:
        for accession, seq in records.items():
            print(f">{accession}", file=fa)
            for pos in range(0, len(seq), 80):
                print(seq[pos : pos + 80], file=fa)
        writer = csv.writer(tsv, delimiter="\t", lineterminator="\n")
        writer.writerow(("id", "start", "end", "strand", "tis0", "reference_id", "source_doi"))
        writer.writerows(sorted(rows))
    print(f"{len(records)} plasmids, {len(rows)} verified starts ({len(de_groot)} matched S3): {out}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/v1")
    cli.add_argument("--out", type=Path, default=ROOT / "data/external/gold_starts")
    cli.add_argument("--offline", action="store_true", help="Verify cached inputs and rebuild outputs")
    args = cli.parse_args()
    build(args.data, args.out, args.offline)
