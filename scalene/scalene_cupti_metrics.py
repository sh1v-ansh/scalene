"""CUPTI PM metric slot names and CLI aliases.

Slot order must match ``kMetricSlots[]`` in ``scalene_cupti_pm_sampling.cpp``.
"""

from __future__ import annotations

from typing import Dict, Optional

# Canonical slot indices (MetricSlot enum in scalene_cupti_pm_sampling.hpp).
GPU_PM_SLOT_DRAM_BW = 0
GPU_PM_SLOT_SM = 1
GPU_PM_SLOT_TENSOR = 2
GPU_PM_SLOT_BYTES = 3
GPU_PM_SLOT_FFMA = 4
GPU_PM_SLOT_OCCUPANCY = 5
GPU_PM_SLOT_SYNC_STALL = 6
GPU_PM_SLOT_FP32 = 7

GPU_PM_METRIC_ALIASES: Dict[str, int] = {
    "dram-bw": GPU_PM_SLOT_DRAM_BW,
    "dram_bw": GPU_PM_SLOT_DRAM_BW,
    "bw": GPU_PM_SLOT_DRAM_BW,
    "sm": GPU_PM_SLOT_SM,
    "flop": GPU_PM_SLOT_SM,
    "flops": GPU_PM_SLOT_SM,
    "flop-pct": GPU_PM_SLOT_SM,
    "tensor": GPU_PM_SLOT_TENSOR,
    "bytes": GPU_PM_SLOT_BYTES,
    "dram-bytes": GPU_PM_SLOT_BYTES,
    "ffma": GPU_PM_SLOT_FFMA,
    "fp32": GPU_PM_SLOT_FP32,
    "occupancy": GPU_PM_SLOT_OCCUPANCY,
    "sync-stall": GPU_PM_SLOT_SYNC_STALL,
}


def parse_gpu_pm_metric(name: Optional[str]) -> int:
    """Return metric slot index, or -1 when unset / auto."""
    if not name:
        return -1
    key = name.strip().lower()
    if key.isdigit():
        slot = int(key)
        if 0 <= slot <= GPU_PM_SLOT_FP32:
            return slot
        return -1
    return GPU_PM_METRIC_ALIASES.get(key, -1)


def parse_gpu_pm_precise(value: Optional[str]) -> list[tuple[str, int]]:
    """Parse ``file.py:36,file.py:40`` targets for range profiling."""
    if not value:
        return []
    text = value.strip()
    if not text or text.lower() == "auto":
        return []
    targets: list[tuple[str, int]] = []
    for part in text.split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        path_part, line_part = part.rsplit(":", 1)
        path_part = path_part.strip()
        line_part = line_part.strip()
        if not path_part or not line_part.isdigit():
            continue
        targets.append((path_part, int(line_part)))
    return targets
