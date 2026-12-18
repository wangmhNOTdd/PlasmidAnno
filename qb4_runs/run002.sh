#!/bin/bash
#SBATCH -J pa002
#SBATCH -p gpu4
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH -t 06:00:00
#SBATCH -o qb4_runs/log002.txt
#SBATCH -e qb4_runs/log002.txt
#SBATCH --open-mode=append
#SBATCH --no-requeue
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
exec bash scripts/qb4_train.sh 002 0.2 "$@"
