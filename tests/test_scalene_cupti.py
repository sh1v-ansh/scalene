"""Tests for CUPTI GPU profiling plumbing (Python layer).

These tests exercise the statistics fields, wrapper fallback behavior, and the
profiler's record-drain path. They do not require a CUDA GPU or a compiled
CUPTI backend.
"""

from __future__ import annotations

import importlib.util
from unittest.mock import MagicMock

import pytest

from scalene.scalene_cupti import ScaleneCUPTI, parse_kernel_record
from scalene.scalene_gpu_bottleneck import GPU_BOTTLENECK_MEMORY, GPU_BOTTLENECK_NONE
from scalene.scalene_statistics import (
    GPU_COUNTER_ACHIEVED_OCCUPANCY,
    GPU_COUNTER_ATOMIC_STALL_RATIO,
    GPU_COUNTER_DRAM_BW_PCT,
    GPU_COUNTER_DRAM_BYTES,
    GPU_COUNTER_FFMA_OPS,
    GPU_COUNTER_FLOPS_PCT,
    GPU_COUNTER_FLOPS_PCT_ELAPSED,
    GPU_COUNTER_FP32_OPS,
    GPU_COUNTER_INST_EXECUTED_SUM,
    GPU_COUNTER_L2_HIT_RATE,
    GPU_COUNTER_SM_CYCLES,
    GPU_COUNTER_SYNC_STALL_RATIO,
    GPU_COUNTER_TENSOR_CORE_PCT,
    GPU_COUNTER_TENSOR_CORE_PCT_ALT,
    GPU_SHORT_KERNEL_THRESHOLD_NS,
    Filename,
    GPUStatistics,
    LineNumber,
    ScaleneStatistics,
)

# Every PM counter name from the CUPTI profiling design. The native backend
# stores values under these keys in gpu_counter_samples; availability varies by
# GPU generation and CUDA version.
EXPECTED_PM_COUNTER_NAMES = (
    GPU_COUNTER_DRAM_BYTES,
    GPU_COUNTER_FFMA_OPS,
    GPU_COUNTER_FP32_OPS,
    GPU_COUNTER_SM_CYCLES,
    GPU_COUNTER_ACHIEVED_OCCUPANCY,
    GPU_COUNTER_L2_HIT_RATE,
    GPU_COUNTER_DRAM_BW_PCT,
    GPU_COUNTER_FLOPS_PCT,
    GPU_COUNTER_TENSOR_CORE_PCT,
    GPU_COUNTER_SYNC_STALL_RATIO,
    GPU_COUNTER_ATOMIC_STALL_RATIO,
)


class TestGPUCounterConstants:
    def test_all_design_counters_have_constants(self) -> None:
        """Each PM counter from the design doc maps to a module-level constant."""
        assert len(EXPECTED_PM_COUNTER_NAMES) == 11
        assert len(set(EXPECTED_PM_COUNTER_NAMES)) == 11

    def test_tensor_core_alternate_name_documented(self) -> None:
        """Newer GPUs may use a different tensor-core counter name."""
        assert GPU_COUNTER_TENSOR_CORE_PCT != GPU_COUNTER_TENSOR_CORE_PCT_ALT
        assert "tensor" in GPU_COUNTER_TENSOR_CORE_PCT or "tc" in GPU_COUNTER_TENSOR_CORE_PCT_ALT


class TestGPUStatistics:
    def test_clear_resets_cupti_fields(self) -> None:
        gpu = GPUStatistics()
        gpu.gpu_kernel_time["f.py"][1] = 1.5
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_DRAM_BYTES] = 100.0
        gpu.gpu_sync_count["f.py"][1] = 3.0
        gpu.gpu_short_kernel_count["f.py"][1] = 2.0
        gpu.gpu_kernel_count["f.py"][1] = 5.0

        gpu.clear()

        assert dict(gpu.gpu_kernel_time) == {}
        assert dict(gpu.gpu_counter_samples) == {}
        assert dict(gpu.gpu_sync_count) == {}
        assert dict(gpu.gpu_short_kernel_count) == {}
        assert dict(gpu.gpu_kernel_count) == {}

    def test_arithmetic_intensity(self) -> None:
        gpu = GPUStatistics()
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_DRAM_BYTES] = 200.0
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_FP32_OPS] = 50.0
        assert gpu.arithmetic_intensity("f.py", 1) == pytest.approx(0.25)

    def test_arithmetic_intensity_zero_when_no_bytes(self) -> None:
        gpu = GPUStatistics()
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_FP32_OPS] = 100.0
        assert gpu.arithmetic_intensity("f.py", 1) == 0.0

    def test_roofline_arithmetic_intensity(self) -> None:
        gpu = GPUStatistics()
        gpu.peak_fp32_flops_per_sec = 1e13
        gpu.gpu_kernel_time["f.py"][1] = 1.0
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_DRAM_BYTES] = 1e9
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_ACHIEVED_OCCUPANCY] = 50.0
        gpu.gpu_counter_kernel_count["f.py"][1][GPU_COUNTER_ACHIEVED_OCCUPANCY] = 1.0
        assert gpu.arithmetic_intensity("f.py", 1) == pytest.approx(5000.0)

    def test_arithmetic_intensity_rejects_incompatible_op_scale(self) -> None:
        gpu = GPUStatistics()
        gpu.peak_fp32_flops_per_sec = 1e13
        gpu.gpu_kernel_time["f.py"][1] = 1.0
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_DRAM_BYTES] = 17e9
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_FFMA_OPS] = 463.0
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_ACHIEVED_OCCUPANCY] = 15.0
        gpu.gpu_counter_kernel_count["f.py"][1][GPU_COUNTER_ACHIEVED_OCCUPANCY] = 1.0
        assert gpu.arithmetic_intensity("f.py", 1) == pytest.approx(88.235294, rel=1e-3)

    def test_arithmetic_intensity_prefers_inst_executed_over_mistagged_ffma(
        self,
    ) -> None:
        gpu = GPUStatistics()
        gpu.gpu_kernel_time["f.py"][1] = 1.0
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_DRAM_BYTES] = 17e9
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_FFMA_OPS] = 463.0
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_INST_EXECUTED_SUM] = 17e9
        assert gpu.arithmetic_intensity("f.py", 1) == pytest.approx(1.0)

    def test_utilization_roofline_arithmetic_intensity_occupancy_proxy(self) -> None:
        gpu = GPUStatistics()
        gpu.peak_fp32_flops_per_sec = 88.3e12
        gpu.peak_dram_gbps = 1000.0
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_DRAM_BW_PCT] = 100.0
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_ACHIEVED_OCCUPANCY] = 16.655
        gpu.gpu_counter_kernel_count["f.py"][1][GPU_COUNTER_DRAM_BW_PCT] = 1.0
        gpu.gpu_counter_kernel_count["f.py"][1][GPU_COUNTER_ACHIEVED_OCCUPANCY] = 1.0
        ai, source = gpu.arithmetic_intensity_detail("f.py", 1)
        assert ai == pytest.approx(5.68, rel=0.05)
        assert source == "estimated_roofline"

    def test_increment_gpu_counter_samples(self) -> None:
        dest = GPUStatistics()
        src = GPUStatistics()
        src.gpu_counter_samples["a.py"][1][GPU_COUNTER_DRAM_BYTES] = 10.0
        src.gpu_counter_samples["a.py"][1][GPU_COUNTER_FP32_OPS] = 5.0
        ScaleneStatistics.increment_gpu_counter_samples(
            dest.gpu_counter_samples, src.gpu_counter_samples
        )
        ScaleneStatistics.increment_gpu_counter_samples(
            dest.gpu_counter_samples, src.gpu_counter_samples
        )
        assert dest.gpu_counter_samples["a.py"][1][GPU_COUNTER_DRAM_BYTES] == pytest.approx(
            20.0
        )
        assert dest.gpu_counter_samples["a.py"][1][GPU_COUNTER_FP32_OPS] == pytest.approx(10.0)

    def test_build_function_stats_rolls_up_cupti_fields(self) -> None:
        stats = ScaleneStatistics()
        stats.function_map[Filename("f.py")][LineNumber(10)] = "my_fn"
        stats.gpu_stats.peak_fp32_flops_per_sec = 30e12
        stats.gpu_stats.peak_dram_gbps = 500.0
        stats.gpu_stats.gpu_kernel_time[Filename("f.py")][LineNumber(10)] = 0.5
        stats.gpu_stats.gpu_counter_samples[Filename("f.py")][LineNumber(10)][
            GPU_COUNTER_DRAM_BYTES
        ] = 100.0
        stats.gpu_stats.gpu_counter_kernel_count[Filename("f.py")][LineNumber(10)][
            GPU_COUNTER_DRAM_BW_PCT
        ] = 1.0
        stats.gpu_stats.gpu_counter_samples[Filename("f.py")][LineNumber(10)][
            GPU_COUNTER_DRAM_BW_PCT
        ] = 80.0
        stats.gpu_stats.gpu_counter_kernel_count[Filename("f.py")][LineNumber(10)][
            GPU_COUNTER_ACHIEVED_OCCUPANCY
        ] = 1.0
        stats.gpu_stats.gpu_counter_samples[Filename("f.py")][LineNumber(10)][
            GPU_COUNTER_ACHIEVED_OCCUPANCY
        ] = 40.0
        stats.gpu_stats.gpu_sync_count[Filename("f.py")][LineNumber(10)] = 2.0
        stats.gpu_stats.gpu_short_kernel_count[Filename("f.py")][LineNumber(10)] = 1.0

        fn_stats = stats.build_function_stats(Filename("f.py"))

        assert fn_stats.gpu_stats.gpu_kernel_time["my_fn"][LineNumber(1)] == pytest.approx(
            0.5
        )
        assert fn_stats.gpu_stats.gpu_counter_samples["my_fn"][LineNumber(1)][
            GPU_COUNTER_DRAM_BYTES
        ] == pytest.approx(100.0)
        assert fn_stats.gpu_stats.gpu_sync_count["my_fn"][LineNumber(1)] == pytest.approx(2.0)
        assert fn_stats.gpu_stats.gpu_short_kernel_count["my_fn"][LineNumber(1)] == pytest.approx(
            1.0
        )
        assert fn_stats.gpu_stats.peak_fp32_flops_per_sec == pytest.approx(30e12)
        assert fn_stats.gpu_stats.peak_dram_gbps == pytest.approx(500.0)
        ai, ai_src = fn_stats.gpu_stats.arithmetic_intensity_detail("my_fn", LineNumber(1))
        assert ai > 0.0
        assert ai_src == "estimated_roofline"


class TestScaleneCUPTI:
    def test_unavailable_without_native_backend(self) -> None:
        if importlib.util.find_spec("scalene.scalene_cupti_backend") is not None:
            pytest.skip("native backend is built on this machine")
        cupti = ScaleneCUPTI()
        assert cupti.is_available() is False
        assert cupti.supports_pm_sampling() is False
        assert cupti.num_gpus() == 0

    def test_lifecycle_noop_when_unavailable(self) -> None:
        cupti = ScaleneCUPTI()
        cupti.start()
        cupti.flush()
        assert cupti.drain() == []
        assert cupti.drain_sync_events() == []
        cupti.stop()

    def test_pascal_gpu_activity_without_pm(self) -> None:
        """10-series (compute 6.x): Activity timing yes, PM Sampling no."""
        cupti = ScaleneCUPTI()
        cupti._backend = MagicMock()
        cupti._num_gpus = 1
        cupti._compute_capabilities = [(6, 1)]
        cupti._supports_pm = all(
            cc >= (7, 0) for cc in cupti._compute_capabilities
        )
        cupti._available = all(
            cc >= (3, 5) for cc in cupti._compute_capabilities
        )

        assert cupti.compute_capabilities() == [(6, 1)]
        assert cupti.supports_pm_sampling() is False
        assert cupti.is_available() is True

    def test_volta_gpu_supported_when_backend_present(self) -> None:
        mock_backend = MagicMock()
        mock_backend.is_available.return_value = True
        mock_backend.drain.return_value = []

        cupti = ScaleneCUPTI()
        cupti._backend = mock_backend
        cupti._num_gpus = 1
        cupti._compute_capabilities = [(7, 5)]
        cupti._supports_pm = True
        cupti._available = True

        assert cupti.is_available() is True
        assert cupti.supports_pm_sampling() is True
        cupti.start()
        mock_backend.start.assert_called_once()
        cupti.flush()
        mock_backend.flush.assert_called_once()
        assert cupti.drain() == []
        cupti.stop()
        mock_backend.stop.assert_called_once()


def test_parse_kernel_record_new_format() -> None:
    record = ("train.py", 10, 0, 1_000_000, 100, 2000, {"dram__bytes.sum": 42.0})
    parsed = parse_kernel_record(record)
    assert parsed[0] == "train.py"
    assert parsed[1] == 10
    assert parsed[4] == 100
    assert parsed[5] == 2000
    assert parsed[6]["dram__bytes.sum"] == pytest.approx(42.0)
    assert parsed[7] == {}


def test_parse_kernel_record_with_meta() -> None:
    meta = {"name": "gemm", "grid": (1, 2, 3), "block": (4, 5, 6)}
    record = ("train.py", 10, 0, 1_000_000, 100, 2000, {}, meta)
    parsed = parse_kernel_record(record)
    assert parsed[7]["name"] == "gemm"
    assert parsed[7]["grid"] == (1, 2, 3)


def test_parse_kernel_record_legacy_format() -> None:
    record = ("train.py", 10, 0, 1_000_000, {"dram__bytes.sum": 7.0})
    _fname, _lineno, _dev, _dur, start, end, counters, meta = parse_kernel_record(record)
    assert start == 0
    assert end == 0
    assert counters["dram__bytes.sum"] == pytest.approx(7.0)
    assert meta == {}


class TestGPUStatisticsRecording:
    def test_record_kernel_basic(self) -> None:
        gpu = GPUStatistics()
        gpu.record_kernel(Filename("train.py"), LineNumber(42), 5_000_000)
        assert gpu.gpu_kernel_time[Filename("train.py")][LineNumber(42)] == pytest.approx(0.005)
        assert gpu.gpu_kernel_count[Filename("train.py")][LineNumber(42)] == 1.0
        assert gpu.gpu_short_kernel_count[Filename("train.py")][LineNumber(42)] == 0.0

    def test_record_kernel_short_kernel(self) -> None:
        gpu = GPUStatistics()
        gpu.record_kernel(
            Filename("train.py"),
            LineNumber(10),
            GPU_SHORT_KERNEL_THRESHOLD_NS - 1,
        )
        assert gpu.gpu_short_kernel_count[Filename("train.py")][LineNumber(10)] == 1.0

    def test_record_kernel_with_counters(self) -> None:
        gpu = GPUStatistics()
        counters = {
            GPU_COUNTER_DRAM_BYTES: 1_000_000.0,
            GPU_COUNTER_FP32_OPS: 500_000.0,
            GPU_COUNTER_DRAM_BW_PCT: 72.5,
        }
        gpu.record_kernel(Filename("train.py"), LineNumber(7), 1_000_000, counters)
        line_counters = gpu.gpu_counter_samples[Filename("train.py")][LineNumber(7)]
        assert line_counters[GPU_COUNTER_DRAM_BYTES] == pytest.approx(1_000_000.0)
        assert line_counters[GPU_COUNTER_FP32_OPS] == pytest.approx(500_000.0)
        assert line_counters[GPU_COUNTER_DRAM_BW_PCT] == pytest.approx(72.5)
        assert gpu.arithmetic_intensity(Filename("train.py"), LineNumber(7)) == pytest.approx(
            0.5
        )

    def test_average_counter_ignores_kernels_without_pm_data(self) -> None:
        gpu = GPUStatistics()
        fname = Filename("train.py")
        lineno = LineNumber(7)
        for _ in range(3):
            gpu.record_kernel(fname, lineno, 1_000_000)
        gpu.record_kernel(
            fname,
            lineno,
            1_000_000,
            {GPU_COUNTER_DRAM_BW_PCT: 100.0},
        )
        assert gpu.average_counter(fname, lineno, GPU_COUNTER_DRAM_BW_PCT) == pytest.approx(
            100.0
        )

    def test_record_sync_event(self) -> None:
        gpu = GPUStatistics()
        gpu.record_sync_event(Filename("train.py"), LineNumber(99))
        gpu.record_sync_event(Filename("train.py"), LineNumber(99))
        assert gpu.gpu_sync_count[Filename("train.py")][LineNumber(99)] == 2.0

    def test_line_pm_aggregation_merges_line_query_with_per_kernel(self) -> None:
        gpu = GPUStatistics()
        fname = Filename("train.py")
        lineno = LineNumber(7)
        tensor = GPU_COUNTER_TENSOR_CORE_PCT
        gpu.record_kernel(fname, lineno, 500_000, {tensor: 12.0}, start_ns=100, end_ns=200)
        gpu.record_kernel(fname, lineno, 500_000, {tensor: 18.0}, start_ns=300, end_ns=900)
        assert gpu.gpu_counter_samples[fname][lineno][tensor] == pytest.approx(30.0)

        def query(_start: int, _end: int) -> dict[str, float]:
            assert _start == 100
            assert _end == 900
            return {"dram__throughput.avg.pct_of_peak_sustained_active": 80.0}

        gpu.apply_line_pm_aggregation(query)
        assert gpu.average_counter(
            fname, lineno, "dram__throughput.avg.pct_of_peak_sustained_active"
        ) == pytest.approx(80.0)
        assert gpu.effective_tensor_core_pct(fname, lineno) == pytest.approx(15.0)
        assert gpu.effective_flops_pct(fname, lineno) == pytest.approx(0.0)

    def test_effective_flops_pct_uses_elapsed_sm_before_occupancy(self) -> None:
        gpu = GPUStatistics()
        fname = Filename("train.py")
        lineno = LineNumber(7)
        gpu.record_kernel(
            fname,
            lineno,
            1_000_000,
            {
                GPU_COUNTER_FLOPS_PCT_ELAPSED: 79.7,
                GPU_COUNTER_ACHIEVED_OCCUPANCY: 16.7,
            },
        )
        pct, is_proxy = gpu.effective_flops_pct_detail(fname, lineno)
        assert pct == pytest.approx(79.7)
        assert is_proxy is False

    def test_effective_flops_pct_uses_occupancy_when_sm_and_tensor_missing(
        self,
    ) -> None:
        gpu = GPUStatistics()
        fname = Filename("train.py")
        lineno = LineNumber(7)
        gpu.record_kernel(
            fname,
            lineno,
            1_000_000,
            {GPU_COUNTER_ACHIEVED_OCCUPANCY: 42.0},
        )
        assert gpu.effective_flops_pct(fname, lineno) == pytest.approx(42.0)
        _pct, is_proxy = gpu.effective_flops_pct_detail(fname, lineno)
        assert is_proxy is True

    def test_classify_bottleneck_after_line_pm_aggregation(self) -> None:
        gpu = GPUStatistics()
        fname = Filename("train.py")
        lineno = LineNumber(7)
        for _ in range(200):
            gpu.record_kernel(fname, lineno, 5_000_000, {}, start_ns=100, end_ns=200)
        gpu.apply_line_pm_aggregation(
            lambda _s, _e: {
                GPU_COUNTER_DRAM_BW_PCT: 100.0,
                GPU_COUNTER_ACHIEVED_OCCUPANCY: 15.0,
            }
        )
        assert gpu.classify_bottleneck(fname, lineno) == GPU_BOTTLENECK_NONE

    def test_classify_bottleneck_no_launch_false_positive_after_pm(self) -> None:
        gpu = GPUStatistics()
        fname = Filename("train.py")
        lineno = LineNumber(7)
        for _ in range(180):
            gpu.record_kernel(fname, lineno, 5_000_000, {}, start_ns=100, end_ns=200)
        for _ in range(20):
            gpu.record_kernel(
                fname,
                lineno,
                GPU_SHORT_KERNEL_THRESHOLD_NS - 1,
                {},
                start_ns=100,
                end_ns=200,
            )
        gpu.apply_line_pm_aggregation(
            lambda _s, _e: {GPU_COUNTER_DRAM_BW_PCT: 80.0}
        )
        from scalene.scalene_gpu_bottleneck import GPU_BOTTLENECK_LAUNCH

        assert gpu.classify_bottleneck(fname, lineno) != GPU_BOTTLENECK_LAUNCH

    def test_classify_bottleneck_no_sync_false_positive_after_pm(self) -> None:
        gpu = GPUStatistics()
        fname = Filename("train.py")
        lineno = LineNumber(7)
        for _ in range(200):
            gpu.record_kernel(fname, lineno, 5_000_000, {}, start_ns=100, end_ns=200)
        gpu.record_sync_event(fname, lineno)
        gpu.apply_line_pm_aggregation(
            lambda _s, _e: {GPU_COUNTER_DRAM_BW_PCT: 80.0}
        )
        from scalene.scalene_gpu_bottleneck import GPU_BOTTLENECK_SYNC

        assert gpu.classify_bottleneck(fname, lineno) != GPU_BOTTLENECK_SYNC

    def test_arithmetic_intensity_detail_sources(self) -> None:
        from scalene.scalene_gpu_bottleneck import (
            GPU_AI_SOURCE_COUNTERS,
            GPU_AI_SOURCE_ROOFLINE,
        )

        gpu = GPUStatistics()
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_DRAM_BYTES] = 200.0
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_FP32_OPS] = 50.0
        ai, source = gpu.arithmetic_intensity_detail("f.py", 1)
        assert ai == pytest.approx(0.25)
        assert source == GPU_AI_SOURCE_COUNTERS

        gpu = GPUStatistics()
        gpu.peak_fp32_flops_per_sec = 1e13
        gpu.gpu_kernel_time["f.py"][1] = 1.0
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_DRAM_BYTES] = 1e9
        gpu.gpu_counter_samples["f.py"][1][GPU_COUNTER_ACHIEVED_OCCUPANCY] = 50.0
        gpu.gpu_counter_kernel_count["f.py"][1][GPU_COUNTER_ACHIEVED_OCCUPANCY] = 1.0
        ai, source = gpu.arithmetic_intensity_detail("f.py", 1)
        assert ai == pytest.approx(5000.0)
        assert source == GPU_AI_SOURCE_ROOFLINE


def test_poll_gpu_cupti_skipped_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mid-run CUPTI flush from the Windows timer thread must be a no-op."""
    from scalene import scalene_profiler

    monkeypatch.setattr(scalene_profiler.sys, "platform", "win32")
    mock_cupti = MagicMock()
    monkeypatch.setattr(scalene_profiler.Scalene, "_Scalene__cupti", mock_cupti, raising=False)

    scalene_profiler.Scalene._poll_gpu_cupti_activity()

    mock_cupti.flush.assert_not_called()
    mock_cupti.drain_sync_events.assert_not_called()


def test_scalene_cupti_set_pm_enabled() -> None:
    cupti = ScaleneCUPTI()
    if not cupti.is_available():
        pytest.skip("CUPTI backend not available")
    cupti.set_pm_enabled(False)
    assert cupti.pm_enabled() is False
    cupti.set_pm_enabled(True)
    assert cupti.pm_enabled() is True


def test_counter_is_rate_metric() -> None:
    from scalene.scalene_statistics import counter_is_rate_metric

    assert counter_is_rate_metric(GPU_COUNTER_DRAM_BW_PCT)
    assert counter_is_rate_metric(GPU_COUNTER_ACHIEVED_OCCUPANCY)
    assert not counter_is_rate_metric(GPU_COUNTER_DRAM_BYTES)
    assert not counter_is_rate_metric(GPU_COUNTER_INST_EXECUTED_SUM)


def test_finalization_collects_records_delivered_only_at_stop(monkeypatch):
    from types import SimpleNamespace
    from scalene.scalene_profiler import Scalene

    cupti = MagicMock(pm_mode=0)
    late_kernel = ("late.py", 9, 0, 100)
    cupti.drain.side_effect = [[], [], [late_kernel]]
    collected = []
    gpu_stats = SimpleNamespace(peak_dram_gbps=0, peak_fp32_flops_per_sec=0)

    def diagnostics():
        assert cupti.stop.called
        return {"kernel_records": 1}

    cupti.collection_diagnostics.side_effect = diagnostics
    monkeypatch.setattr(Scalene, "_Scalene__cupti", cupti)
    monkeypatch.setattr(Scalene, "_Scalene__stats", SimpleNamespace(gpu_stats=gpu_stats))
    monkeypatch.setattr(Scalene, "_record_gpu_kernels", lambda batch: collected.extend(batch))
    monkeypatch.setattr(Scalene, "_record_gpu_sync_events", lambda batch: None)
    monkeypatch.setattr(Scalene, "_apply_line_pm_aggregation", lambda: None)
    monkeypatch.setattr(Scalene, "_ensure_gpu_peak_metrics", lambda: None)
    Scalene._finalize_gpu_cupti_stats()
    assert collected == [late_kernel]
    assert gpu_stats.collection_diagnostics == {"kernel_records": 1}


def test_gpu_occupancy_scale_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    import scalene.scalene_statistics as stats_mod

    monkeypatch.setenv("SCALENE_GPU_OCCUPANCY_SCALE", "0.5")
    importlib.reload(stats_mod)
    assert stats_mod.GPU_OCCUPANCY_TO_COMPUTE_UTIL == pytest.approx(0.5)
    monkeypatch.delenv("SCALENE_GPU_OCCUPANCY_SCALE", raising=False)
    importlib.reload(stats_mod)
    assert stats_mod.GPU_OCCUPANCY_TO_COMPUTE_UTIL == pytest.approx(0.386)
