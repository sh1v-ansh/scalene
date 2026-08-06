"""CI-friendly CUPTI overhead smoke test (skips without CUDA/GPU)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH = REPO_ROOT / "test" / "cupti_bench.py"
MAX_OVERHEAD_PCT = 25.0


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _cupti_backend_built() -> bool:
    return importlib.util.find_spec("scalene.scalene_cupti_backend") is not None


requires_gpu_cupti = pytest.mark.skipif(
    not (_cuda_available() and _cupti_backend_built()),
    reason="CUDA GPU and CUPTI backend required",
)


@requires_gpu_cupti
@pytest.mark.gpu
def test_scalene_gpu_overhead_single_run(tmp_path: Path) -> None:
    """One bare vs one profiled run; assert modest overhead and no crash."""
    outfile = tmp_path / "overhead-ci.json"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    bare = subprocess.run(
        [sys.executable, "-u", str(BENCH)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    assert bare.returncode == 0, bare.stderr[-500:]

    bare_sec = _parse_wall_seconds(bare.stdout)
    assert bare_sec > 0.0

    profiled = subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "scalene",
            "run",
            "--gpu",
            "--no-browser",
            "-o",
            str(outfile),
            str(BENCH),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    assert profiled.returncode == 0, profiled.stderr[-500:]
    assert outfile.is_file() and outfile.stat().st_size > 0

    profile = json.loads(outfile.read_text(encoding="utf-8"))
    assert profile.get("cupti_gpu") is True

    profiled_sec = _parse_wall_seconds(profiled.stdout)
    if profiled_sec <= 0.0:
        profiled_sec = float(profile.get("elapsed_time_sec", 0) or 0)
    assert profiled_sec > 0.0

    overhead_pct = (profiled_sec / bare_sec - 1.0) * 100.0
    assert overhead_pct < MAX_OVERHEAD_PCT, (
        f"Scalene --gpu overhead {overhead_pct:.1f}% exceeds {MAX_OVERHEAD_PCT}%"
    )

    if os.environ.get("SCALENE_GPU_PM_TEST") == "1":
        assert profile.get("cupti_pm_sampling") is True


def _parse_wall_seconds(stdout: str) -> float:
    for line in stdout.splitlines():
        if "wall=" not in line:
            continue
        fragment = line.split("wall=", 1)[1].strip()
        if fragment.endswith("s"):
            fragment = fragment[:-1]
        try:
            return float(fragment)
        except ValueError:
            continue
    return 0.0
