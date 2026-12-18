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
