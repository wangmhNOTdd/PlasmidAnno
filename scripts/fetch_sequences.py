"""Download the pinned PlasmidScope COMPASS archive and read it without extraction."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
import tempfile
from pathlib import Path
from typing import Iterator
from urllib.request import urlopen

NAME = "COMPASS.fasta.tar.gz"
URL = f"https://plasmidapi.deepomics.org/api/database/files/COMPASS/{NAME}/"
SHA256 = "64f485e981a8d65237ca0f2660e5f2acfef91a5e106c8329c7764beea1791d2c"
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def verify(path: Path) -> None:
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != SHA256:
        raise ValueError(f"COMPASS snapshot mismatch for {path}: got {h.hexdigest()}, expected {SHA256}")


def fetch_sequences(directory: Path = DEFAULT_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / NAME
    if target.exists():
        verify(target)
        return target
    with tempfile.NamedTemporaryFile(dir=directory, prefix=NAME, suffix=".part", delete=False) as out:
        temp = Path(out.name)
        try:
            with urlopen(URL, timeout=120) as src:
                for block in iter(lambda: src.read(1 << 20), b""):
                    out.write(block)
            out.flush()
            verify(temp)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    return target


def iter_sequences(path: Path) -> Iterator[tuple[str, str]]:
    """Yield (versioned Plasmid_ID, uppercase nucleotides) in archive order.

    The public COMPASS snapshot has exactly one FASTA record per member.
    The archive is only read. No member paths are written to disk.
    """
    seen = set()
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".fasta"):
                continue
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"Unreadable archive member {member.name}")
            with stream:
                header = stream.readline().decode("ascii").strip()
                sequence = b"".join(stream.read().split()).decode("ascii").upper()
            record = Path(member.name).stem
            if not header.startswith(">") or header.split()[0] != f">{record}":
                raise ValueError(f"FASTA header does not match member {member.name}")
            if record in seen or not sequence or ">" in sequence:
                raise ValueError(f"Duplicate, empty or multi-record FASTA in {member.name}")
            seen.add(record)
            yield record, sequence
    if not seen:
        raise ValueError(f"No FASTA members found in {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR, help="Raw data directory")
    args = parser.parse_args()
    print(fetch_sequences(args.out))
