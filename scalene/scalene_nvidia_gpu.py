import contextlib
import os
import sys
from typing import Tuple

import pynvml

from scalene.scalene_accelerator import ScaleneAccelerator


class ScaleneNVIDIAGPU(ScaleneAccelerator):
    """A wrapper around the nvidia device driver library (pynvml)."""

    def __init__(self) -> None:
        self.__ngpus = 0
        self.__has_gpu = False
        self.__gpu_device = ""
        self.__pid = os.getpid()
        self.__has_per_pid_accounting = False
        with contextlib.suppress(Exception):
            pynvml.nvmlInit()
            # Try to actually get utilization and memory usage.
            # If this fails, we disable GPU profiling.
            self.__ngpus = pynvml.nvmlDeviceGetCount()
            self.__handle = [
                pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(self.__ngpus)
            ]
            self.__has_per_pid_accounting = self._set_accounting_mode()
            self.gpu_utilization(self.__pid)
            self.gpu_memory_usage(self.__pid)
            # If we make it this far, everything is working, so we can profile GPU usage.
            # Handle the case when GPUs are disabled. See https://github.com/plasma-umass/scalene/issues/536.
            self.__has_gpu = self.__ngpus > 0
            self.__gpu_device = "GPU"

    # def disable(self) -> None:
    #    """Turn off GPU accounting."""
    #    self.__has_gpu = False

    def __del__(self) -> None:
        if self.has_gpu() and not self.__has_per_pid_accounting:
            print(
                "NOTE: The GPU is currently running in a mode that can reduce Scalene's accuracy when reporting GPU utilization.",
                file=sys.stderr,
            )
            print(
                "If you have sudo privileges, you can run this command (Linux only) to enable per-process GPU accounting:",
                file=sys.stderr,
            )
            print("  python3 -m scalene.set_nvidia_gpu_modes", file=sys.stderr)

    def _set_accounting_mode(self) -> bool:
        """Returns true iff the accounting mode was set already for all GPUs or is now set."""
        ngpus = self.__ngpus

        for i in range(ngpus):
            # Check if each GPU has accounting mode set.
            h = self.__handle[i]
            if pynvml.nvmlDeviceGetAccountingMode(h) != pynvml.NVML_FEATURE_ENABLED:
                # If not, try to set it. As a side effect, we turn persistence mode on
                # so the driver is not unloaded (which undoes the accounting mode setting).
                try:
                    pynvml.nvmlDeviceSetPersistenceMode(h, pynvml.NVML_FEATURE_ENABLED)
                    pynvml.nvmlDeviceSetAccountingMode(h, pynvml.NVML_FEATURE_ENABLED)
                except pynvml.NVMLError:
                    # We don't have sufficient permissions.
                    return False

        return True

    def gpu_utilization(self, pid: int) -> float:
        """Return overall GPU utilization by pid if possible.
        Otherwise, returns aggregate utilization across all running processes.
        """
        if not self.has_gpu():
            return 0
        ngpus = self.__ngpus
        accounting_on = self.__has_per_pid_accounting
        utilization = 0
        for i in range(ngpus):
            h = self.__handle[i]
            if accounting_on:
                with contextlib.suppress(Exception):
                    utilization += pynvml.nvmlDeviceGetAccountingStats(
                        h, pid
                    ).gpuUtilization
            else:
                with contextlib.suppress(pynvml.NVMLError):
                    # Silently ignore NVML errors. "Fixes" https://github.com/plasma-umass/scalene/issues/471.
                    utilization += pynvml.nvmlDeviceGetUtilizationRates(h).gpu
        return (utilization / ngpus) / 100.0

    def has_gpu(self) -> bool:
        """True iff the system has a detected GPU."""
        return self.__has_gpu

    def gpu_device(self) -> str:
        return self.__gpu_device

    def reinit(self) -> None:
        """Reinitialize the nvidia wrapper."""
        if not self.has_gpu():
            return
        self.__handle = []
        with contextlib.suppress(Exception):
            pynvml.nvmlInit()
            self.__ngpus = pynvml.nvmlDeviceGetCount()
            self.__handle.extend(
                pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(self.__ngpus)
            )

    def gpu_memory_usage(self, pid: int) -> float:
        """Returns GPU memory used by the process pid, in MB."""
        # Adapted from https://github.com/gpuopenanalytics/pynvml/issues/21#issuecomment-678808658
        if not self.has_gpu():
            return 0
        total_used_GPU_memory = 0.0
        for i in range(self.__ngpus):
            handle = self.__handle[i]
            with contextlib.suppress(Exception):
                for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                    # Only accumulate memory stats for the current pid.
                    if proc.usedGpuMemory and proc.pid == pid:
                        # First check is to protect against return of None
                        # from incompatible NVIDIA drivers.
                        total_used_GPU_memory += proc.usedGpuMemory / 1048576
        if total_used_GPU_memory <= 0.0 and self.__ngpus == 1:
            # Windows/WDDM often omits per-process usedGpuMemory. Device-wide
            # memory is only used on single-GPU systems to avoid over-counting.
            with contextlib.suppress(Exception):
                info = pynvml.nvmlDeviceGetMemoryInfo(self.__handle[0])
                total_used_GPU_memory = info.used / 1048576.0
        return total_used_GPU_memory

    def _cuda_device_properties(self, device_index: int):
        """Return torch.cuda device properties, initializing CUDA if needed."""
        with contextlib.suppress(Exception):
            import torch

            if not torch.cuda.is_available():
                return None
            if not torch.cuda.is_initialized():
                torch.cuda.init()
            if device_index < 0 or device_index >= torch.cuda.device_count():
                return None
            return torch.cuda.get_device_properties(device_index)
        return None

    def _mem_clock_mhz(self, device_index: int) -> float:
        clock = 0.0
        with contextlib.suppress(Exception):
            clock = float(
                pynvml.nvmlDeviceGetMaxClockInfo(
                    self.__handle[device_index], pynvml.NVML_CLOCK_MEM
                )
            )
        if clock <= 0.0:
            with contextlib.suppress(Exception):
                clock = float(
                    pynvml.nvmlDeviceGetMaxClockInfo(
                        self.__handle[device_index], pynvml.NVML_CLOCK_SM
                    )
                )
        return clock

    def _memory_bus_width_bits(self, device_index: int) -> int:
        if not self.has_gpu():
            return 0
        if device_index < 0 or device_index >= self.__ngpus:
            device_index = 0
        with contextlib.suppress(Exception):
            return int(
                pynvml.nvmlDeviceGetMemoryBusWidth(self.__handle[device_index])
            )
        props = self._cuda_device_properties(device_index)
        if props is not None:
            return int(getattr(props, "memory_bus_width", 0) or 0)
        return 0

    def peak_dram_bandwidth_gbps(self, device_index: int = 0) -> float:
        """Estimate peak device DRAM bandwidth (GB/s) for roofline fallbacks."""
        if not self.has_gpu():
            return 0.0
        if device_index < 0 or device_index >= self.__ngpus:
            device_index = 0
        mem_clock_mhz = self._mem_clock_mhz(device_index)
        bus_width = self._memory_bus_width_bits(device_index)
        if mem_clock_mhz <= 0.0 or bus_width <= 0:
            return 0.0
        # DDR: 2 transfers per clock; bus width in bits.
        return 2.0 * mem_clock_mhz * 1e6 * float(bus_width) / 8.0 / 1e9

    def peak_fp32_flops_per_sec(self, device_index: int = 0) -> float:
        """Estimate peak FP32 throughput (FLOP/s) for roofline AI fallback."""
        if not self.has_gpu():
            return 0.0
        if device_index < 0 or device_index >= self.__ngpus:
            device_index = 0
        props = self._cuda_device_properties(device_index)
        if props is None:
            return 0.0
        sm_count = int(props.multi_processor_count)
        legacy_clock_khz = float(getattr(props, "clock_rate", 0) or 0)
        clock_hz = 0.0
        if legacy_clock_khz > 0.0:
            clock_hz = legacy_clock_khz * 1e3
        else:
            with contextlib.suppress(Exception):
                sm_clock_mhz = float(
                    pynvml.nvmlDeviceGetMaxClockInfo(
                        self.__handle[device_index], pynvml.NVML_CLOCK_SM
                    )
                )
                clock_hz = sm_clock_mhz * 1e6
        if clock_hz <= 0.0:
            return 0.0
        if props.major >= 8:
            cores_per_sm = 128
        elif props.major == 7:
            cores_per_sm = 64 if props.minor == 0 else 128
        else:
            cores_per_sm = 128
        return sm_count * cores_per_sm * 2.0 * clock_hz

    def get_num_cores(self) -> int:
        return self.__ngpus

    def get_stats(self) -> Tuple[float, float]:
        """Returns a tuple of (utilization %, memory in use)."""
        if self.has_gpu():
            total_load = self.gpu_utilization(self.__pid)
            mem_used = self.gpu_memory_usage(self.__pid)
            return (total_load, mem_used)
        return (0.0, 0.0)
