"""GPU bottleneck classification from CUPTI per-line statistics.

Priority order (highest first): synchronization, launch overhead, occupancy,
memory (roofline), compute (roofline). See the CUPTI GPU profiling design for
rationale.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from scalene.scalene_statistics import (
    GPU_COUNTER_ACHIEVED_OCCUPANCY,
    GPU_COUNTER_ATOMIC_STALL_RATIO,
    GPU_COUNTER_DRAM_BW_PCT,
    GPU_COUNTER_FLOPS_PCT,
    GPU_COUNTER_SYNC_STALL_RATIO,
    GPU_COUNTER_TENSOR_CORE_PCT,
    GPU_COUNTER_TENSOR_CORE_PCT_ALT,
)

# Bottleneck labels stored in profiles and shown in CLI/JSON output.
GPU_BOTTLENECK_SYNC = "sync"
GPU_BOTTLENECK_LAUNCH = "launch"
GPU_BOTTLENECK_OCCUPANCY = "occupancy"
GPU_BOTTLENECK_MEMORY = "memory"
GPU_BOTTLENECK_COMPUTE = "compute"
GPU_BOTTLENECK_NONE = ""

# Heuristic thresholds; PM counter availability varies by GPU generation.
STALL_RATIO_THRESHOLD = 0.25
OCCUPANCY_LOW_PCT = 50.0
UTIL_LOW_PCT = 30.0
SHORT_KERNEL_FRACTION = 0.5
SYNC_TO_KERNEL_RATIO = 0.25
UTIL_DOMINANCE_RATIO = 1.25
# Fallback ridge point (FLOP/byte) when peak FLOPS and peak DRAM BW are unknown.
DEFAULT_RIDGE_POINT = 16.0


def _avg_counter(
    counters: Mapping[str, float], kernel_count: float, *names: str
) -> float:
    if kernel_count <= 0:
        return 0.0
    for name in names:
        if name in counters:
            return counters[name] / kernel_count
    return 0.0


def classify_gpu_bottleneck(
    *,
    sync_count: float,
    kernel_count: float,
    short_kernel_count: float,
    arithmetic_intensity: float,
    counters: Mapping[str, float],
    ridge_point: Optional[float] = None,
) -> str:
    """Return a bottleneck label for one source line, or ``\"\"`` if unknown."""
    sync_stall = _avg_counter(counters, kernel_count, GPU_COUNTER_SYNC_STALL_RATIO)
    atomic_stall = _avg_counter(counters, kernel_count, GPU_COUNTER_ATOMIC_STALL_RATIO)

    if sync_stall >= STALL_RATIO_THRESHOLD or atomic_stall >= STALL_RATIO_THRESHOLD:
        return GPU_BOTTLENECK_SYNC

    if sync_count > 0 and (
        kernel_count <= 0 or sync_count >= max(1.0, kernel_count * SYNC_TO_KERNEL_RATIO)
    ):
        return GPU_BOTTLENECK_SYNC

    if kernel_count > 0 and short_kernel_count / kernel_count >= SHORT_KERNEL_FRACTION:
        return GPU_BOTTLENECK_LAUNCH

    occupancy = _avg_counter(counters, kernel_count, GPU_COUNTER_ACHIEVED_OCCUPANCY)
    dram_bw = _avg_counter(counters, kernel_count, GPU_COUNTER_DRAM_BW_PCT)
    flops_pct = _avg_counter(counters, kernel_count, GPU_COUNTER_FLOPS_PCT)

    if (
        occupancy > 0.0
        and occupancy < OCCUPANCY_LOW_PCT
        and dram_bw < UTIL_LOW_PCT
        and flops_pct < UTIL_LOW_PCT
    ):
        return GPU_BOTTLENECK_OCCUPANCY

    ridge = DEFAULT_RIDGE_POINT if ridge_point is None else ridge_point
    if arithmetic_intensity > 0.0 and ridge > 0.0:
        if arithmetic_intensity < ridge:
            return GPU_BOTTLENECK_MEMORY
        _avg_counter(
            counters,
            kernel_count,
            GPU_COUNTER_TENSOR_CORE_PCT,
            GPU_COUNTER_TENSOR_CORE_PCT_ALT,
        )
        return GPU_BOTTLENECK_COMPUTE

    if dram_bw > 0.0 or flops_pct > 0.0:
        if dram_bw >= flops_pct * UTIL_DOMINANCE_RATIO:
            return GPU_BOTTLENECK_MEMORY
        if flops_pct >= dram_bw * UTIL_DOMINANCE_RATIO:
            return GPU_BOTTLENECK_COMPUTE

    return GPU_BOTTLENECK_NONE


def format_gpu_bottleneck(label: str) -> str:
    """Short CLI-friendly text for a bottleneck label."""
    return {
        GPU_BOTTLENECK_SYNC: "sync",
        GPU_BOTTLENECK_LAUNCH: "launch",
        GPU_BOTTLENECK_OCCUPANCY: "occ",
        GPU_BOTTLENECK_MEMORY: "mem",
        GPU_BOTTLENECK_COMPUTE: "cmp",
    }.get(label, "")


CUPTI_CLI_EXTRA_WIDTH = 18


def cupti_line_display_fields(line_info: Mapping[str, Any]) -> Tuple[str, str, str]:
    """Return ``(bw/flops, ai, bottleneck)`` strings for CLI rows."""
    bw = float(line_info.get("n_gpu_dram_bw_pct", 0) or 0)
    flops = float(line_info.get("n_gpu_flops_pct", 0) or 0)
    util = "" if bw < 1 and flops < 1 else f"{bw:.0f}/{flops:.0f}"
    ai = float(line_info.get("n_gpu_arithmetic_intensity", 0) or 0)
    ai_str = "" if ai <= 0 else f"{ai:.1f}"
    bound = format_gpu_bottleneck(str(line_info.get("gpu_bottleneck", "") or ""))
    return util, ai_str, bound


def profile_has_cupti_gpu_data(gpu_kernel_time: Mapping[Any, Mapping[Any, float]]) -> bool:
    """Return True if any line has nonzero CUPTI kernel time."""
    for line_map in gpu_kernel_time.values():
        for value in line_map.values():
            if value > 0.0:
                return True
    return False
