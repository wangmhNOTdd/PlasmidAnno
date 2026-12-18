#!/bin/bash
# Run on Qb4 from a clean checkout. Keep the submission receipts even after failure.
set -euo pipefail
umask 077
account=${1:?Supply the Slurm allocation}
shift
(( $# )) || set -- 001 002
commit=$(git rev-parse HEAD)
git diff --quiet HEAD --
state=qb4_runs/.state
mkdir -p "$state"
exec 9>"$state/submit.lock"
flock -n 9 || { echo "Another submission in progress"; exit 1; }
queue=$(squeue -h -r -u "$(id -un)" -o '%j')
for id in "$@"; do
    [[ $id =~ ^[0-9]{3}$ && -f qb4_runs/run$id.sh ]]
    if grep -Fxq "pa$id" <<<"$queue" || [[ -e $state/$id || -e qb4_runs/artifacts_run$id || -e qb4_runs/log$id.txt ]]; then
        echo "Check squeue, sacct and $state/$id before retrying run$id"; exit 1
    fi
done
sinfo -s -p gpu4
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$PWD/../.cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/../.uv/python"
export UV_HTTP_TIMEOUT=300 UV_LINK_MODE=copy
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.12 .venv; fi
uv pip install --python .venv/bin/python -r requirements.txt
uv pip check --python .venv/bin/python
for id in "$@"; do
    mkdir "$state/$id"
    echo "$commit" > "$state/$id/commit"
    sbatch -A "$account" --parsable "qb4_runs/run$id.sh" "$commit" | tee "$state/$id/receipt"
    # Qb4 writes allocation and charge notices to stdout before the parsable ID.
    job=$(awk '$1 ~ /^[0-9]+(;[^;]+)?$/ {split($1,a,";"); print a[1]; exit}' "$state/$id/receipt")
    [[ $job =~ ^[0-9]+$ ]] || { echo "Check squeue before any retry"; exit 1; }
    echo "run$id job=$job"
done
squeue -r -u "$(id -un)"
