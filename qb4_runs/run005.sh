#!/bin/bash
#SBATCH -J pa005
#SBATCH -p gpu2
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:2
#SBATCH -t 04:00:00
#SBATCH -o qb4_runs/log005.txt
#SBATCH -e qb4_runs/log005.txt
#SBATCH --open-mode=append
#SBATCH --no-requeue
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
exec bash scripts/qb4_train.sh 005 0.2 "${1:?Missing commit}" configs/balanced_10e.json 2
