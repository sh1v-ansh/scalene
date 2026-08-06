"""Unit tests for NVML/torch peak roofline helpers (no GPU required)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import scalene.scalene_nvidia_gpu as scalene_nvidia_gpu


def _gpu_with_mocks() -> scalene_nvidia_gpu.ScaleneNVIDIAGPU:
    gpu = scalene_nvidia_gpu.ScaleneNVIDIAGPU.__new__(
        scalene_nvidia_gpu.ScaleneNVIDIAGPU
    )
    gpu._ScaleneNVIDIAGPU__has_gpu = True
    gpu._ScaleneNVIDIAGPU__ngpus = 1
    gpu._ScaleneNVIDIAGPU__has_per_pid_accounting = True
    gpu._ScaleneNVIDIAGPU__handle = [mock.Mock()]
    return gpu


def test_peak_dram_bandwidth_uses_bus_width_and_mem_clock() -> None:
    gpu = _gpu_with_mocks()
    props = SimpleNamespace(memory_bus_width=192)
    with mock.patch.object(
        gpu, "_cuda_device_properties", return_value=props
    ), mock.patch.object(gpu, "_mem_clock_mhz", return_value=1313.0):
        peak = gpu.peak_dram_bandwidth_gbps(0)
    assert abs(peak - 63.024) < 0.01


def test_peak_dram_returns_zero_without_bus_or_clock() -> None:
    gpu = _gpu_with_mocks()
    with mock.patch.object(gpu, "_cuda_device_properties", return_value=None), mock.patch.object(
        gpu, "_mem_clock_mhz", return_value=0.0
    ):
        assert gpu.peak_dram_bandwidth_gbps(0) == 0.0


def test_peak_fp32_uses_nvml_clock_when_torch_clock_rate_zero() -> None:
    gpu = _gpu_with_mocks()
    props = SimpleNamespace(
        multi_processor_count=46,
        clock_rate=0,
        major=8,
        minor=9,
    )
    with mock.patch.object(gpu, "_cuda_device_properties", return_value=props), mock.patch.object(
        scalene_nvidia_gpu.pynvml,
        "nvmlDeviceGetMaxClockInfo",
        return_value=2520,
    ):
        peak = gpu.peak_fp32_flops_per_sec(0)
    assert abs(peak - 46 * 128 * 2.0 * 2.52e9) < 1e6
