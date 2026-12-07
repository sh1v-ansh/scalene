"""Exercise CUPTI diagnostic entry points without CUDA or a native backend."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

import pytest

import scalene.scalene_cupti as cupti_module
import scalene.scalene_statistics as statistics_module
import scalene.scalene_torch as torch_module


def load_diagnostic(name: str) -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "test" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTensor:
    def __matmul__(self, other: Any) -> FakeTensor:
        return self


@pytest.fixture
def diagnostic_backend(monkeypatch: pytest.MonkeyPatch) -> Mock:
    tensor = FakeTensor()
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, synchronize=lambda: None),
        randn=lambda *args, **kwargs: tensor,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(torch_module, "set_cupti_gpu_profiling_active", Mock())
    backend = Mock()
    backend.is_available.return_value = True
    backend.drain_sync_events.return_value = []
    monkeypatch.setattr(cupti_module, "ScaleneCUPTI", lambda: backend)
    return backend


@pytest.mark.parametrize("name", ["cupti_pm_diag", "cupti_profile_path_diag"])
@pytest.mark.parametrize("layout", ["timed", "metadata", "legacy", "timing_only"])
@pytest.mark.parametrize("has_counters", [True, False])
def test_diagnostics_accept_drain_record_formats(
    name, layout, has_counters, diagnostic_backend, capsys
):
    counters = (
        {"dram__throughput.avg.pct_of_peak_sustained_active": 25.0}
        if has_counters and layout != "timing_only"
        else {}
    )
    record = ("train.py", 10, 0, 1_000_000)
    if layout == "legacy":
        record += (counters,)
    elif layout != "timing_only":
        record += (100, 1_000_100, counters)
        if layout == "metadata":
            record += ({"name": "gemm", "grid": (1, 1, 1)},)
    diagnostic_backend.drain.side_effect = [[record], []]

    with pytest.raises(SystemExit) as exc:
        load_diagnostic(name).main()

    assert exc.value.code == (0 if counters else 2)
    output = capsys.readouterr().out
    assert "kernels drained: 1" in output
    if counters:
        assert "dram__throughput.avg.pct_of_peak_sustained_active" in output
        assert "25" in output
    diagnostic_backend.stop.assert_called_once()


@pytest.mark.parametrize("name", ["cupti_pm_diag", "cupti_profile_path_diag"])
def test_diagnostics_stop_collection_when_drain_fails(name, diagnostic_backend):
    diagnostic_backend.drain.side_effect = RuntimeError("drain failed")

    with pytest.raises(RuntimeError, match="drain failed"):
        load_diagnostic(name).main()

    diagnostic_backend.stop.assert_called_once()


@pytest.mark.parametrize("name", ["cupti_pm_diag", "cupti_profile_path_diag"])
def test_diagnostics_report_no_counters_for_empty_drain(name, diagnostic_backend):
    diagnostic_backend.drain.return_value = []

    with pytest.raises(SystemExit) as exc:
        load_diagnostic(name).main()

    assert exc.value.code == 2
    diagnostic_backend.stop.assert_called_once()


def test_profile_diagnostic_preserves_final_drain_timing_and_metadata(
    diagnostic_backend, monkeypatch
):
    gpu = statistics_module.GPUStatistics()
    monkeypatch.setattr(statistics_module, "GPUStatistics", lambda: gpu)
    meta = {"name": "gemm", "grid": (1, 2, 3), "block": (32, 1, 1)}
    record = (
        "train.py",
        10,
        0,
        1_000_000,
        100,
        1_000_100,
        {"dram__throughput.avg.pct_of_peak_sustained_active": 25.0},
        meta,
    )
    diagnostic_backend.drain.side_effect = [[], [record]]

    with pytest.raises(SystemExit) as exc:
        load_diagnostic("cupti_profile_path_diag").main()

    assert exc.value.code == 0
    assert diagnostic_backend.drain.call_args_list == [call(), call(force=True)]
    assert gpu.gpu_kernel_time["train.py"][10] == pytest.approx(0.001)
    assert gpu.gpu_line_window_start_ns["train.py"][10] == 100
    assert gpu.gpu_line_window_end_ns["train.py"][10] == 1_000_100
    launch = gpu.gpu_kernel_launches["train.py"][10][0]
    assert launch.name == "gemm"
    assert launch.grid == (1, 2, 3)
    diagnostic_backend.stop.assert_called_once()


@pytest.mark.parametrize("has_counters", [True, False])
def test_profile_diagnostic_distinguishes_suppression_from_missing_counters(
    diagnostic_backend, capsys, has_counters
):
    counters = (
        {"dram__throughput.avg.pct_of_peak_sustained_active": 100.0}
        if has_counters
        else {}
    )
    record = ("train.py", 10, 0, 1_000_000, 100, 1_000_100, counters)
    diagnostic_backend.drain.side_effect = [[record], []]

    with pytest.raises(SystemExit) as exc:
        load_diagnostic("cupti_profile_path_diag").main()

    assert exc.value.code == 2
    output = capsys.readouterr().out
    if has_counters:
        assert "PM counters attached, but effective DRAM bandwidth is not reportable" in output
        assert "PM unavailable or attach failed" not in output
    else:
        assert "no PM counters attached" in output
