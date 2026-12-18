#!/usr/bin/env bash
# Local handoff archives. Run from the repository root after CPU verification.
set -euo pipefail
mkdir -p dist
sources=(qb4_runs/run*.sh README.md CLAUDE.md .gitignore pyproject.toml requirements.txt requirements-dev.txt requirements-gold.txt configs scripts genedetect tests docs)
target=dist/GeneDetect-v1-ready.tar.zst
tempdir=$(mktemp -d dist/pack.XXXXXX)
trap 'rm -rf -- "$tempdir"' EXIT
zip -q -r "$tempdir/GeneDetect-v1-source.zip" "${sources[@]}" -x '*/__pycache__/*' '*.pyc' '*.part'
tar --exclude='__pycache__' --exclude='*.pyc' --exclude='*.part' \
  --transform='s,^,GeneDetect/,' -cf - "${sources[@]}" data/v1 artifacts/generanno \
  | zstd -q -T4 -1 -o "$tempdir/ready.tar.zst"
unzip -tq "$tempdir/GeneDetect-v1-source.zip"
zstd -tq "$tempdir/ready.tar.zst"
mv "$tempdir/GeneDetect-v1-source.zip" dist/
mv "$tempdir/ready.tar.zst" "$target"
(cd dist && sha256sum GeneDetect-v1-source.zip GeneDetect-v1-ready.tar.zst > SHA256SUMS)
