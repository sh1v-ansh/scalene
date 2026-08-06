"""Tests for --gpu-pm-precise auto/hot resolution."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest

from scalene.scalene_gpu_pm_precise import (
    find_hottest_gpu_lines_from_profile,
    format_gpu_pm_precise_targets,
    gpu_pm_precise_is_special,
    resolve_gpu_pm_precise_for_run,
    resolve_hot_lines_from_profile,
)


def _sample_profile() -> dict:
    return {
        "cupti_gpu": True,
        "files": {
            "bench.py": {
                "lines": [
                    {"lineno": 10, "n_gpu_kernel_time_sec": 0.01},
                    {"lineno": 37, "n_gpu_kernel_time_sec": 1.2},
                    {"lineno": 38, "n_gpu_kernel_time_sec": 0.001},
                ]
            },
            "other.py": {
                "lines": [{"lineno": 5, "n_gpu_kernel_time_sec": 0.5}]
            },
        },
    }


def test_gpu_pm_precise_is_special() -> None:
    assert gpu_pm_precise_is_special("auto")
    assert gpu_pm_precise_is_special("hot")
    assert not gpu_pm_precise_is_special("foo.py:1")


def test_find_hottest_gpu_lines_from_profile() -> None:
    targets = find_hottest_gpu_lines_from_profile(_sample_profile(), top_n=2)
    assert targets == [("bench.py", 37), ("other.py", 5)]


def test_format_gpu_pm_precise_targets() -> None:
    assert format_gpu_pm_precise_targets([("a.py", 1), ("b.py", 2)]) == "a.py:1,b.py:2"


def test_resolve_hot_lines_from_profile(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    path.write_text(json.dumps(_sample_profile()), encoding="utf-8")
    assert resolve_hot_lines_from_profile(str(path), top_n=1) == [("bench.py", 37)]


def test_resolve_gpu_pm_precise_for_run_hot(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    path.write_text(json.dumps(_sample_profile()), encoding="utf-8")
    args = Namespace(
        gpu_pm_precise="hot",
        gpu_pm_precise_from_profile=str(path),
        gpu_pm_precise_top=2,
    )
    resolved = resolve_gpu_pm_precise_for_run(args, left=[])
    assert resolved is not None
    assert "bench.py:37" in resolved
    assert "other.py:5" in resolved


def test_resolve_gpu_pm_precise_for_run_explicit() -> None:
    args = Namespace(gpu_pm_precise="foo.py:9")
    resolved = resolve_gpu_pm_precise_for_run(args, left=[])
    assert resolved is not None
    assert resolved.endswith("foo.py:9") or "foo.py:9" in resolved


def test_resolve_gpu_pm_precise_auto_uses_profile_when_set(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    path.write_text(json.dumps(_sample_profile()), encoding="utf-8")
    args = Namespace(
        gpu_pm_precise="auto",
        gpu_pm_precise_from_profile=str(path),
        gpu_pm_precise_top=1,
        profile_all=False,
        profile_only="",
        profile_exclude="",
        profile_system_libraries=False,
    )
    resolved = resolve_gpu_pm_precise_for_run(args, left=["bench.py"])
    assert resolved is not None
    assert "bench.py:37" in resolved


def test_resolve_gpu_pm_precise_hot_requires_profile() -> None:
    args = Namespace(gpu_pm_precise="hot", gpu_pm_precise_from_profile="", gpu_pm_precise_top=1)
    with pytest.raises(ValueError, match="from-profile"):
        resolve_gpu_pm_precise_for_run(args, left=[])
