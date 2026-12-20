#!/bin/bash
#SBATCH -J pa009
#SBATCH -p gpu4
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --array=0-2
#SBATCH -t 00:25:00
#SBATCH -o qb4_runs/log009_%a.txt
#SBATCH -e qb4_runs/log009_%a.txt
#SBATCH --open-mode=append
#SBATCH --no-requeue
set -euo pipefail
umask 077
root=${SLURM_SUBMIT_DIR:?}
rank=${SLURM_ARRAY_TASK_ID:?}
stage=setup
trap 'rc=$?; echo "run009 rank=$rank end=$(date -Is) stage=$stage exit=$rc"' EXIT
echo "run009 job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST rank=$rank commit=${1:?} time=$(date -Is)"
[[ $rank =~ ^[0-2]$ ]]
state="$root/qb4_runs/.state/009"
exec 9>"$state/lock$rank"
flock -n 9 || exit 1
# Evaluate an immutable epoch in a separate checkout while run008 trains.
cd "$state/src"
[[ $(git rev-parse HEAD) == "$1" ]] && git diff --quiet HEAD -- || exit 1
type module >/dev/null 2>&1 && module purge
unset PYTHONPATH PYTHONHOME
export PATH="$root/.venv/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
out="$root/qb4_runs/artifacts_run009"
ck="$root/qb4_runs/artifacts_run008/epoch-03.pt"
stage=checks
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
sha256sum -c configs/v1-inputs.sha256
grep 'plasmids.fasta$' configs/benchmark.sha256 | sha256sum -c -
echo "4bbb1b2f0b7ae4cca63cfdbf434481e511985e999a4e46875ded161efd1bc53e  $ck" | sha256sum -c -
stage=inference
srun python -m scripts.benchmark_shard --checkpoint "$ck" --rank "$rank" --pools 3 --out "$out"
stage=PASS
