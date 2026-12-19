"""Exercise the submit loop with Slurm and uv replaced by local fixtures."""

import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("valid", [True, False])
def test_qb4_submit(tmp_path, valid):
    root = Path(__file__).resolve().parents[1]
    runs = tmp_path / "qb4_runs"
    runs.mkdir()
    for name in ("run001.sh", "run002.sh"):
        (runs / name).touch()
    for cmd in ("uv", "squeue", "sinfo", "git"):
        (tmp_path / cmd).symlink_to("/bin/true")
    fake = tmp_path / "sbatch"
    fake.write_text(
        """#!/bin/bash
echo "sbatch: 1000.00 SUs available in example"
echo "sbatch: 384.00 SUs estimated for this job."
echo "$4" >> calls
if [[ $VALID == True ]]; then
    if [[ $4 == qb4_runs/run001.sh ]]; then
        echo "sbatch: lua: Submitted job 456"
        echo 456
    else
        echo "789;cluster 616.00"
    fi
fi
"""
    )
    fake.chmod(0o700)
    env = dict(os.environ, PATH=f"{tmp_path}:/usr/bin:/bin", HOME=str(tmp_path), VALID=str(valid))

    def submit():
        return subprocess.run(
            ["bash", str(root / "scripts/qb4_submit.sh"), "example"],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
        )

    result = submit()
    if valid:
        assert result.returncode == 0, result.stderr
        assert "run001 job=456" in result.stdout
        assert "run002 job=789" in result.stdout
    else:
        assert result.returncode != 0
        assert "Check squeue" in result.stdout
    assert submit().returncode != 0
    calls = (tmp_path / "calls").read_text().splitlines()
    assert calls == (["qb4_runs/run001.sh", "qb4_runs/run002.sh"] if valid else ["qb4_runs/run001.sh"])


def test_run008_allocates_four_workers_once_per_phase(tmp_path):
    script = Path(__file__).resolve().parents[1] / "qb4_runs" / "run008.sh"
    bin_dir = tmp_path / ".venv/bin"
    bin_dir.mkdir(parents=True)
    (tmp_path / "qb4_runs").mkdir()
    for cmd in ("sha256sum", "python", "nvidia-smi"):
        (bin_dir / cmd).symlink_to("/bin/true")
    for cmd, body in {
        "git": "echo FAKE",
        "scontrol": "printf 'one\\ntwo\\n'",
        "srun": """while [[ $1 == --* ]]; do shift; done
for i in 0 1; do SLURM_PROCID=$i "$@"; done""",
        "torchrun": 'echo "$*" >> calls',
    }.items():
        p = bin_dir / cmd
        p.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
        p.chmod(0o700)
    env = dict(
        os.environ,
        PATH=f"{bin_dir}:/usr/bin:/bin",
        SLURM_SUBMIT_DIR=str(tmp_path),
        SLURM_JOB_ID="123",
        SLURM_JOB_NODELIST="one,two",
        SLURM_JOB_NUM_NODES="2",
    )

    def submit():
        return subprocess.run(
            ["bash", str(script), "FAKE"], cwd=tmp_path, env=env, text=True, capture_output=True
        )

    result = submit()
    assert result.returncode == 0 and "stage=PASS exit=0" in result.stdout, result.stderr
    assert submit().returncode != 0
    calls = (tmp_path / "calls").read_text().splitlines()
    assert len(calls) == 4
    for i, cmd in enumerate(calls):
        assert f"--nnodes=2 --node-rank={i % 2} --nproc-per-node=2" in cmd
        assert f"--master-addr=one --master-port={20123 + i // 2}" in cmd
        assert "--alpha 0 --prefetch --out qb4_runs/artifacts_run008" in cmd
        assert cmd.endswith("--until 5" if i < 2 else "--resume")
