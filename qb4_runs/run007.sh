#!/bin/bash
#SBATCH -J pa007
#SBATCH -p gpu2
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --array=0-2
#SBATCH -t 01:15:00
#SBATCH -o qb4_runs/log007_%a.txt
#SBATCH -e qb4_runs/log007_%a.txt
#SBATCH --open-mode=append
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
rank=${SLURM_ARRAY_TASK_ID:?}
stage=setup
trap 'rc=$?; echo "run007 rank=$rank end=$(date -Is) stage=$stage exit=$rc"' EXIT
echo "run007 job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST rank=$rank commit=${1:?} time=$(date -Is)"
[[ $rank =~ ^[0-2]$ && $(git rev-parse HEAD) == "$1" ]] && git diff --quiet HEAD -- || exit 1
exec 9>"qb4_runs/.state/007/lock$rank"
flock -n 9 || exit 1
type module >/dev/null 2>&1 && module purge
unset PYTHONPATH PYTHONHOME
export PATH="$PWD/.venv/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
stage=checks
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
sha256sum -c configs/v1-inputs.sha256 configs/benchmark.sha256
stage=inference
srun python -m scripts.bench_predict --rank "$rank" --pools 3 --out "qb4_runs/artifacts_run007/shard$rank"
stage=PASS
