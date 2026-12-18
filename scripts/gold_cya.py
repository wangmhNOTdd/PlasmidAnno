"""Extract conservative, peptide-supported translation starts on four complete plasmids.

The only experimental target is the coding strand's first base. The other end
of each interval comes from the paper's annotation, not a validated stop.
"""

import argparse
import csv
import hashlib
import time
from collections import Counter
from itertools import product
from pathlib import Path
from urllib.request import urlopen

from openpyxl import load_workbook

DOI = "10.1038/s41467-026-79174-5"
BOOK = "41467_2026_79174_MOESM3_ESM.xlsx"
BOOK_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-026-79174-5/MediaObjects/" + BOOK
)
BOOK_SHA = "ce2496d755951f1961628cc5729758e821dffe5bc3c27763191a6d1d40813be5"
FASTA_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id={}&rettype=fasta&retmode=text"
# Sequence digests ignore the FASTA header and line wrapping.
DIGESTS = {
    "NC_005229.1": "125ecec26bec2ed844bdc3b02bffd804298606640d2d28ea4334cbd18732768f",
    "NC_005230.1": "70dad5807c1d21f70881cfcc6a7ef6916792cbbadb7065171fffa994d550e36a",
    "NC_005231.1": "2a22d3efa56d6a8bb9bfd2807b7d42be01c2c86d31e90c0620b6d13f96875b7f",
    "NC_005232.1": "3f4b72ad723806a197751b06a80eadfae8e967bc7fb893d04e900d60ddd9d5ee",
}
CODONS = dict(
    zip(
        ("".join(c) for c in product("TCAG", repeat=3)),
        "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
        strict=True,
    )
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def get(path, url, expected, fetch, accession=None):
    missing = not path.exists()
    if missing:
        if not fetch:
            raise FileNotFoundError(f"{path} is missing. Use --fetch to obtain the pinned inputs.")
        if accession:
            time.sleep(0.4)
        with urlopen(url, timeout=120) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if accession:
        header, *lines = data.decode("ascii").splitlines()
        sequence = "".join(lines).upper()
        require(header.split()[0] == f">{accession}", f"Unexpected ID in {path}")
        payload = sequence.encode()
    else:
        payload = data
    require(hashlib.sha256(payload).hexdigest() == expected, f"Digest mismatch for {path}")
    if missing:
        path.write_bytes(data)
    return sequence if accession else path


def rc(seq):
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def translate(seq):
    return "".join(CODONS[seq[i : i + 3]] for i in range(0, len(seq) - 2, 3))


def evidence_rows(book, seqs):
    candidates, chromosome = [], []
    # Zero-based sheet columns for ID, genome, low coordinate, N-term flag, codon and amino acid.
    for sheet, id_col, genome, low, flag, codon, protein in (
        ("Table S2", 0, 1, 4, 13, 58, 62),
        ("Table S3", 1, 3, 42, 10, 47, 51),
    ):
        for number, row in enumerate(book[sheet].iter_rows(min_row=4, values_only=True), 4):
            key = row[genome]
            if key not in seqs:
                if row[protein]:
                    chromosome.append(row[protein].replace("I", "L"))
                continue
            if row[flag] != "Yes":
                continue
            source = f"{DOI} {sheet} row {number}"
            left, right, strand = row[low : low + 3]
            require(row[id_col] == f"{key}:{left}-{right}:{strand}", source)
            require(1 <= left <= right <= len(seqs[key]) and strand in ("+", "-"), source)
            seq = seqs[key][left - 1 : right]
            if strand == "-":
                seq = rc(seq)
            aa = translate(seq)
            require(seq == row[codon + 3] and (seq[:3], seq[-3:]) == row[codon : codon + 2], source)
            require(len(seq) % 3 == 0 and aa.endswith("*") and "*" not in aa[:-1], source)
            # S2 omits the terminal '*', S3 includes it.
            require(aa[:-1] == row[protein].removesuffix("*"), source)
            manual = sheet == "Table S2" or row[5] == "Yes"
            # Custom and standard iPtgxDB are two searches on the same experiment.
            searches = (row[flag + 1 : flag + 16], row[flag + 16 : flag + 31])
            candidates.append((key, left - 1, right, strand, source, manual, searches))
    return candidates, chromosome


def unique_core(core, frames, chromosome):
    # Translate across the circular origin. Exclude hits starting in the artificial suffix.
    if any(core in protein for protein in chromosome):
        return False
    hits = 0
    for protein, starts in frames:
        pos = protein.find(core)
        while 0 <= pos < starts:
            hits += 1
            if hits > 1:
                return False
            pos = protein.find(core, pos + 1)
    return hits == 1


def select(candidates, seqs, chromosome):
    longest = max(len(db[11] or "") for *_, searches in candidates for db in searches)
    frames = []
    for seq in seqs.values():
        for side in (seq, rc(seq)):
            for i in range(3):
                protein = translate(side[i:] + side[: 3 * longest])
                frames.append((protein.replace("I", "L"), (len(side) - i + 2) // 3))

    excluded = Counter()
    sites = {}
    for key, start, end, strand, source, manual, searches in candidates:
        if not manual:
            excluded["S3_not_manually_confirmed"] += 1
            continue
        first = start if strand == "+" else end - 1
        if any(db[0] not in (None, first + 1) or db[10] == "Yes" for db in searches):
            excluded["discordant_proteomics_start"] += 1
            continue
        side = seqs[key] if strand == "+" else rc(seqs[key])
        offset = start if strand == "+" else len(side) - end
        aa = translate(side[offset : offset + end - start])
        prev = translate((side[-3:] + side)[offset : offset + 3])
        support = []
        for db, name in zip(searches, ("custom", "standard"), strict=True):
            pep = db[11]
            if not pep or db[0] is None or db[13] or prev in ("K", "R"):
                continue
            require(db[12] == prev and pep in db[14].split(", "), source)
            # Initiation Met may be cleaved, including at alternative start codons.
            require(("M" + aa[1:]).startswith(pep) or aa[1:].startswith(pep), source)
            core = pep.removeprefix("M").replace("I", "L")
            if unique_core(core, frames, chromosome):
                support.append(name)
        if not support:
            excluded["no_unique_nontryptic_peptide"] += 1
            continue
        site = key, first, strand
        if site in sites:
            require(sites[site][:3] == (key, start, end), source)
            excluded["duplicate_start"] += 1
            continue
        sites[site] = (key, start, end, strand, first, source, ",".join(support))
    return sorted(sites.values()), excluded


def build(folder, fetch=False):
    folder.mkdir(parents=True, exist_ok=True)
    path = get(folder / BOOK, BOOK_URL, BOOK_SHA, fetch)
    seqs = {
        key: get(folder / f"{key}.fa", FASTA_URL.format(key), digest, fetch, key)
        for key, digest in DIGESTS.items()
    }
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        candidates, chromosome = evidence_rows(book, seqs)
    finally:
        book.close()
    sites, excluded = select(candidates, seqs, chromosome)
    counts = Counter(site[0] for site in sites)
    require(len(candidates) == 64 and [counts[k] for k in seqs] == [18, 15, 5, 7], "Unexpected counts")
    with (folder / "starts.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "start", "end", "strand", "first_base", "source", "searches"])
        writer.writerows(sites)
    with (folder / "plasmids.fasta").open("w") as f:
        for key, seq in seqs.items():
            print(f">{key}", file=f)
            for i in range(0, len(seq), 80):
                print(seq[i : i + 80], file=f)
    print(f"{len(candidates)} N-term candidates, {dict(excluded)} excluded")
    print(f"{len(sites)} distinct starts: {dict(counts)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("data/external/cya"))
    parser.add_argument("--fetch", action="store_true", help="Download missing source files")
    args = parser.parse_args()
    build(args.folder, args.fetch)
