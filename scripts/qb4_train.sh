#!/bin/bash
set -euo pipefail
umask 077
id=$1 alpha=$2 expected=$3 config=${4:-configs/v1.json} workers=${5:-1}
out="qb4_runs/artifacts_run$id"
stage=setup
trap 'rc=$?; echo "run$id end=$(date -Is) stage=$stage exit=$rc"' EXIT
echo "run$id alpha=$alpha job=${SLURM_JOB_ID:?} nodes=${SLURM_JOB_NODELIST:?} time=$(date -Is) commit=$expected"
[[ $(git rev-parse HEAD) == "$expected" ]] && git diff --quiet HEAD -- || {
    echo "Checkout changed since submission"; exit 1;
}
mkdir "$out"  # A second writer must fail even if the first job crashed.
type module >/dev/null 2>&1 && module purge
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PATH="$PWD/.venv/bin:$PATH" XDG_CACHE_HOME="$PWD/qb4_runs/.state/cache"
[[ -x .venv/bin/python ]]
stage=checks
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python - "$workers" <<'PY'
import sys
import torch, numpy, safetensors
print(torch.__version__, torch.version.cuda, numpy.__version__, safetensors.__version__)
if not torch.cuda.is_available() or torch.cuda.device_count() != int(sys.argv[1]):
    raise RuntimeError("Wrong GPU count")
print(torch.cuda.get_device_name(), "bf16", torch.cuda.is_bf16_supported())
PY
sha256sum -c configs/v1-inputs.sha256
args=(-m scripts.train --config "$config" --device cuda --out "$out" --alpha "$alpha")
if (( workers > 1 )); then
    args=(torchrun --standalone --nproc-per-node="$workers" "${args[@]}" --prefetch)
else
    args=(python "${args[@]}")
fi
echo "config=$config workers=$workers"

stage=first5
srun "${args[@]}" --until 5
stage=resume
srun "${args[@]}" --resume
stage=verify
python - "$out" "$alpha" "$config" <<'PY'
import json, math, sys, torch
from pathlib import Path
root = Path(sys.argv[1])
cfg = json.loads(Path(sys.argv[3]).read_text())
cfg["alpha"] = float(sys.argv[2])
with (root / "steps.jsonl").open() as f:
    rows = [json.loads(line) for line in f]
if [r["step"] for r in rows] != list(range(1, cfg["steps"]+1)):
    raise RuntimeError("Missing or duplicate updates")
scores = {r["step"]: r["monitor"]["macro"] for r in rows if "monitor" in r}
best = max(scores, key=scores.get)
if not all(math.isfinite(x) for x in scores.values()):
    raise RuntimeError("Invalid validation scores")
for name, step in (("last", cfg["steps"]), ("best", best)):
    ck = torch.load(root / (name + ".pt"), map_location="meta", weights_only=True)
    if ck["cfg"] != cfg or ck["step"] != step or ck["best"] != scores[best]:
        raise RuntimeError("Checkpoint mismatch: " + name)
print(json.dumps(dict(alpha=cfg["alpha"], steps=len(rows), best_step=best, val_macro=scores[best])))
PY
stage=PASS
