"""Fetch the four pinned PlasmidScope tables without replacing existing files."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
TABLES = json.loads((ROOT / "configs/tables.json").read_text())


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_tables(directory, offline=False):
    directory.mkdir(parents=True, exist_ok=True)
    for name, spec in TABLES.items():
        path = directory / name
        if not path.exists() and not offline:
            with NamedTemporaryFile(dir=directory, delete=False) as target:
                temp = Path(target.name)
                try:
                    with urlopen(spec["url"], timeout=180) as source:
                        for chunk in iter(lambda: source.read(1 << 20), b""):
                            target.write(chunk)
                    target.flush()
                    if sha256(temp) != spec["sha256"]:
                        raise ValueError(f"Downloaded snapshot mismatch: {name}")
                    temp.replace(path)
                finally:
                    temp.unlink(missing_ok=True)
        if sha256(path) != spec["sha256"]:
            raise ValueError(f"Existing snapshot mismatch: {path}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "data/raw")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    fetch_tables(args.out, args.check)
    print("Verified all four tables")
