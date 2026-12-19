#!/bin/bash
#SBATCH -J pa008
#SBATCH -p gpu2
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:2
#SBATCH -t 48:00:00
#SBATCH -o qb4_runs/log008.txt
#SBATCH -e qb4_runs/log008.txt
#SBATCH --open-mode=append
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the checkout root}"
stage=setup
trap 'rc=$?; echo "run008 end=$(date -Is) stage=$stage exit=$rc"' EXIT
expected=${1:?Supply commit}
out=qb4_runs/artifacts_run008
echo "run008 start=$(date -Is) job=${SLURM_JOB_ID:?} nodes=${SLURM_JOB_NODELIST:?} commit=$expected"
[[ $(git rev-parse HEAD) == "$expected" ]] && git diff --quiet HEAD -- || exit 1
mkdir "$out"
type module >/dev/null 2>&1 && module purge
unset PYTHONPATH PYTHONHOME
export PATH="$PWD/.venv/bin:$PATH" XDG_CACHE_HOME="$PWD/qb4_runs/.state/cache"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 EXPECTED_WORKERS=4
[[ -x .venv/bin/torchrun && -x .venv/bin/python ]]
nodes=${SLURM_JOB_NUM_NODES:?}
[[ $nodes == 2 || $nodes == 1 ]] || exit 1
export GPUS_PER_HOST=$((4/nodes))
hosts=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR="${hosts%%$'\n'*}"
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
stage=checks
sha256sum -c configs/v1-inputs.sha256
run=(srun --kill-on-bad-exit=1 --nodes="$nodes" --ntasks="$nodes" --ntasks-per-node=1)
"${run[@]}" nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"${run[@]}" python -c 'import os,torch
n=torch.cuda.device_count()
print("rank",os.environ["SLURM_PROCID"],"GPUs",n,"torch",torch.__version__)
if not torch.cuda.is_available() or n!=int(os.environ["GPUS_PER_HOST"]):
    raise RuntimeError("Unexpected GPU allocation")'
launch() {
    "${run[@]}" bash -c '
        exec torchrun --nnodes="$SLURM_JOB_NUM_NODES" --node-rank="$SLURM_PROCID" \
            --nproc-per-node="$GPUS_PER_HOST" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
            -m scripts.train --device cuda --config configs/coverage.json --alpha 0 --prefetch "$@"
    ' launcher --out "$out" "$@"
}
stage=first5
launch --until 5
stage=resume
export MASTER_PORT=$((MASTER_PORT + 1))
launch --resume
stage=verify
python -m scripts.check_coverage_run "$out"
stage=PASS
