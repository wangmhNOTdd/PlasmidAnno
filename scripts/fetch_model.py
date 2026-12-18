"""Fetch just the verified non-executable files for the public CDS checkpoint."""

import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REPO = "GenerTeam/GENERanno-prokaryote-0.5b-cds-annotator"
REVISION = "f82bd1f782959cd9a30300a644fb0b57c2e32821"
URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}"
SHA256 = {
    "README.md": "842bf5a93f1ded405523f7bf4be6798ee1f1f391f4b36a2cd9b6dc81d58f8649",
    "config.json": "31ce1f766e0f68fc28138670b60cb5e1851a6c9c1406b69c0bd7312b6b69c64f",
    "vocab.txt": "55c6de055e49615c2f5b40977726dbb2c0bb7cf0819bfa6f859f96414f0041eb",
    "model.safetensors": "8de4bc8f6fd73f4e99cbdd4abf933cbfb513373da937d54a7349e63b5deabf59",
}


def verify(path: Path, expected: str) -> None:
    hasher = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            hasher.update(block)
    actual = hasher.hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch in {path}. Expected {expected}, got {actual}")


def fetch(folder: Path, check: bool = False) -> None:
    if not check:
        folder.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA256.items():
        dest = folder / name
        if check or dest.exists():
            verify(dest, digest)
        else:
            print(f"Fetching {name} at {REVISION}", flush=True)
            tmp = NamedTemporaryFile(dir=folder, delete=False)
            work = Path(tmp.name)
            try:
                with tmp, urlopen(f"{URL}/{name}?download=true", timeout=120) as src:
                    shutil.copyfileobj(src, tmp, length=1024 * 1024)
                verify(work, digest)
                work.replace(dest)
            finally:
                work.unlink(missing_ok=True)
        print(f"OK {digest}  {dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts/generanno"
    )
    parser.add_argument("--check", action="store_true", help="offline SHA-256 checks only")
    args = parser.parse_args()
    fetch(args.output, args.check)
