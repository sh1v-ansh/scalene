"""Tests for CUPTI GPU profiling plumbing (Python layer).

These tests exercise the statistics fields, wrapper fallback behavior, and the
profiler's record-drain path. They do not require a CUDA GPU or a compiled
CUPTI backend.
"""

from __future__ import annotations

import importlib.util
from unittest.mock import MagicMock

import pytest

from scalene.scalene_cupti import ScaleneCUPTI
from scalene.scalene_statistics import (
    GPU_COUNTER_ACHIEVED_OCCUPANCY,
    GPU_COUNTER_ATOMIC_STALL_RATIO,
    GPU_COUNTER_DRAM_BW_PCT,
    GPU_COUNTER_DRAM_BYTES,
    GPU_COUNTER_FLOPS_PCT,
    GPU_COUNTER_FP32_OPS,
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
        assert len(EXPECTED_PM_COUNTER_NAMES) == 10
        assert len(set(EXPECTED_PM_COUNTER_NAMES)) == 10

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
        stats.gpu_stats.gpu_kernel_time[Filename("f.py")][LineNumber(10)] = 0.5
        stats.gpu_stats.gpu_counter_samples[Filename("f.py")][LineNumber(10)][
            GPU_COUNTER_DRAM_BYTES
        ] = 100.0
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

    def test_pascal_gpu_falls_back_to_nvml(self) -> None:
        """10-series (compute 6.x) must not enable CUPTI profiling."""
        cupti = ScaleneCUPTI()
        cupti._backend = MagicMock()
        cupti._num_gpus = 1
        cupti._compute_capabilities = [(6, 1)]
        cupti._supports_pm = all(cc >= (7, 0) for cc in cupti._compute_capabilities)
        cupti._available = cupti._supports_pm

        assert cupti.compute_capabilities() == [(6, 1)]
        assert cupti.supports_pm_sampling() is False
        assert cupti.is_available() is False
        assert cupti.drain() == []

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

    def test_record_sync_event(self) -> None:
        gpu = GPUStatistics()
        gpu.record_sync_event(Filename("train.py"), LineNumber(99))
        gpu.record_sync_event(Filename("train.py"), LineNumber(99))
        assert gpu.gpu_sync_count[Filename("train.py")][LineNumber(99)] == 2.0
