"""Tests for CUPTI PM metric CLI aliases."""

from __future__ import annotations

from scalene.scalene_cupti_metrics import (
    GPU_PM_SLOT_DRAM_BW,
    GPU_PM_SLOT_FFMA,
    GPU_PM_SLOT_SM,
    parse_gpu_pm_metric,
    parse_gpu_pm_precise,
)


def test_parse_gpu_pm_metric_aliases() -> None:
    assert parse_gpu_pm_metric("dram-bw") == GPU_PM_SLOT_DRAM_BW
    assert parse_gpu_pm_metric("sm") == GPU_PM_SLOT_SM
    assert parse_gpu_pm_metric("ffma") == GPU_PM_SLOT_FFMA
    assert parse_gpu_pm_metric("") == -1
    assert parse_gpu_pm_metric(None) == -1
    assert parse_gpu_pm_metric("3") == 3
    assert parse_gpu_pm_metric("not-a-metric") == -1


def test_parse_gpu_pm_precise() -> None:
    assert parse_gpu_pm_precise("") == []
    assert parse_gpu_pm_precise(None) == []
    assert parse_gpu_pm_precise("auto") == []
    assert parse_gpu_pm_precise("foo.py:37") == [("foo.py", 37)]
    assert parse_gpu_pm_precise("a.py:1,b.py:2") == [("a.py", 1), ("b.py", 2)]
    assert parse_gpu_pm_precise("bad") == []
    assert parse_gpu_pm_precise("x.py:notnum") == []
