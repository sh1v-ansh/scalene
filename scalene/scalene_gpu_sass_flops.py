"""Static FLOP estimation from kernel metadata and optional SASS disassembly.

Hybrid AI (§20 in CUPTI-GPU-Development.md): combine static per-launch FLOP
estimates with measured DRAM bytes from PM sampling or range profiling.

When ``nvdisasm`` is available and a cubin path is supplied, SASS op weights
are applied. Otherwise name/heuristic estimates are used for well-known GEMM
kernels only (conservative — returns 0 when uncertain).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# Per-instruction FLOP weights for common SASS op families (upper bound, no divergence).
_SASS_OP_WEIGHTS: Tuple[Tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"\bFFMA\b"), 2.0),
    (re.compile(r"\bHFMA2\b"), 4.0),
    (re.compile(r"\bHMMA\b"), 512.0),  # 16x16x16 tile; approximate per-instruction
    (re.compile(r"\bIMMA\b"), 512.0),
    (re.compile(r"\bFADD\b"), 1.0),
    (re.compile(r"\bFMUL\b"), 1.0),
    (re.compile(r"\bMUFU\b"), 1.0),
)

# Kernel names that typically perform dense GEMM (2×M×N×K FLOPs when geometry known).
_GEMM_NAME_HINTS = (
    "gemm",
    "matmul",
    "cutlass",
    "cublas",
    "sgemm",
    "hgemm",
    "bf16gemm",
    "volta884",
    "wmma",
)

def _gemm_problem_size() -> Optional[int]:
    """Optional dense GEMM side length from ``SCALENE_GPU_GEMM_SIZE``."""
    raw = os.environ.get("SCALENE_GPU_GEMM_SIZE", "").strip()
    if not raw:
        return None
    try:
        n = int(raw)
        return n if n > 0 else None
    except ValueError:
        return None


def launches_include_gemm(launches: Sequence[GpuKernelLaunchRecord]) -> bool:
    """True when any recorded launch name looks like a GEMM kernel."""
    for launch in launches:
        lower = launch.name.lower()
        if any(hint in lower for hint in _GEMM_NAME_HINTS):
            return True
    return False


def _infer_bytes_replay_count(
    cumulative_bytes: float, bytes_replay_count: int
) -> int:
    """Infer range replay count when native metadata is missing."""
    if bytes_replay_count > 0:
        return bytes_replay_count
    if cumulative_bytes <= 0.0:
        return 0
    # Typical dense GEMM per-replay DRAM traffic is O(100–500 MB).
    per_replay_guess = 400.0e6
    return max(1, int(round(cumulative_bytes / per_replay_guess)))


def estimate_gemm_static_ai(
    launches: Sequence[GpuKernelLaunchRecord],
    cumulative_bytes: float,
    bytes_replay_count: int = 0,
) -> float:
    """Return FLOP/byte for a known-size GEMM using measured range/PM bytes.

    ``cumulative_bytes`` from range mode is summed across kernel replays; divide
    by ``bytes_replay_count`` to get per-replay bytes comparable to Nsight.
    """
    gemm_n = _gemm_problem_size()
    if gemm_n is None or cumulative_bytes <= 0.0 or not launches_include_gemm(launches):
        return 0.0
    static_flops_per_replay = 2.0 * float(gemm_n) ** 3
    replays = _infer_bytes_replay_count(cumulative_bytes, bytes_replay_count)
    per_replay_bytes = cumulative_bytes / float(replays)
    if per_replay_bytes <= 0.0:
        return 0.0
    return static_flops_per_replay / per_replay_bytes


def gemm_problem_size() -> Optional[int]:
    """Public alias for bench scripts and tests."""
    return _gemm_problem_size()


@dataclass(frozen=True)
class GpuKernelLaunchRecord:
    """One Activity-attributed kernel launch with optional PM byte sample."""

    name: str
    grid: Tuple[int, int, int]
    block: Tuple[int, int, int]
    duration_ns: int
    dram_bytes: float


_sass_flop_cache: Dict[str, float] = {}


def launch_thread_count(grid: Sequence[int], block: Sequence[int]) -> int:
    """Return total CUDA threads for a launch (grid × block)."""
    g0, g1, g2 = (int(grid[0]), int(grid[1]), int(grid[2])) if len(grid) >= 3 else (0, 0, 0)
    b0, b1, b2 = (int(block[0]), int(block[1]), int(block[2])) if len(block) >= 3 else (0, 0, 0)
    return max(0, g0 * g1 * g2 * b0 * b1 * b2)


def parse_kernel_meta(meta: Mapping[str, Any]) -> Tuple[str, Tuple[int, int, int], Tuple[int, int, int]]:
    """Normalize drain ``meta`` dict from the native backend."""
    name = str(meta.get("name", "") or "")
    grid_raw = meta.get("grid", (0, 0, 0))
    block_raw = meta.get("block", (0, 0, 0))
    grid = (
        int(grid_raw[0]) if len(grid_raw) > 0 else 0,
        int(grid_raw[1]) if len(grid_raw) > 1 else 0,
        int(grid_raw[2]) if len(grid_raw) > 2 else 0,
    )
    block = (
        int(block_raw[0]) if len(block_raw) > 0 else 0,
        int(block_raw[1]) if len(block_raw) > 1 else 0,
        int(block_raw[2]) if len(block_raw) > 2 else 0,
    )
    return name, grid, block


def flops_per_thread_from_sass(sass_text: str) -> float:
    """Sum weighted FLOPs per thread from disassembled SASS."""
    per_thread = 0.0
    for line in sass_text.splitlines():
        for pattern, weight in _SASS_OP_WEIGHTS:
            if pattern.search(line):
                per_thread += weight
                break
    return per_thread


def estimate_static_flops_from_sass(
    sass_text: str,
    grid: Sequence[int],
    block: Sequence[int],
) -> float:
    """Upper-bound static FLOPs = per-thread SASS weights × launch thread count."""
    per_thread = flops_per_thread_from_sass(sass_text)
    if per_thread <= 0.0:
        return 0.0
    threads = launch_thread_count(grid, block)
    if threads <= 0:
        return 0.0
    return per_thread * float(threads)


def _disassemble_cubin(cubin_path: str) -> str:
    cache_key = f"cubin:{cubin_path}"
    if cache_key in _sass_flop_cache:
        return ""  # cached via estimate path
    nvdisasm = shutil.which("nvdisasm")
    if not nvdisasm or not os.path.isfile(cubin_path):
        return ""
    proc = subprocess.run(
        [nvdisasm, cubin_path],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return ""
    return proc.stdout


def estimate_static_flops(
    name: str,
    grid: Sequence[int],
    block: Sequence[int],
    *,
    cubin_path: Optional[str] = None,
) -> float:
    """Return static FLOP upper bound for one kernel launch, or 0 when unknown."""
    cache_key = f"{name}|{grid}|{block}|{cubin_path or ''}"
    if cache_key in _sass_flop_cache:
        return _sass_flop_cache[cache_key]

    result = 0.0
    if cubin_path:
        sass = _disassemble_cubin(cubin_path)
        if sass:
            result = estimate_static_flops_from_sass(sass, grid, block)

    if result <= 0.0:
        lower = name.lower()
        gemm_n = _gemm_problem_size()
        if gemm_n and any(hint in lower for hint in _GEMM_NAME_HINTS):
            result = 2.0 * float(gemm_n) ** 3

    _sass_flop_cache[cache_key] = result
    return result


def aggregate_line_static_flops(launches: Sequence[GpuKernelLaunchRecord]) -> float:
    """Sum static FLOP estimates for all launches on one Python line."""
    total = 0.0
    for launch in launches:
        total += estimate_static_flops(launch.name, launch.grid, launch.block)
    return total


def hybrid_arithmetic_intensity(
    launches: Sequence[GpuKernelLaunchRecord],
    line_dram_bytes: float,
) -> Tuple[float, float, float]:
    """Return (AI, static_flops_total, bytes_used) for hybrid sass_static AI.

    Uses per-kernel DRAM bytes when present; otherwise falls back to the
    line-level byte aggregate from PM/range counters.
    """
    if not launches:
        return 0.0, 0.0, 0.0

    static_flops = aggregate_line_static_flops(launches)
    if static_flops <= 0.0:
        return 0.0, 0.0, 0.0

    per_kernel_bytes = sum(max(0.0, launch.dram_bytes) for launch in launches)
    bytes_used = per_kernel_bytes if per_kernel_bytes > 0.0 else max(0.0, line_dram_bytes)
    if bytes_used <= 0.0:
        return 0.0, static_flops, 0.0

    return static_flops / bytes_used, static_flops, bytes_used


def hybrid_ai_enabled() -> bool:
    """True unless hybrid static/dynamic AI is explicitly disabled."""
    raw = os.environ.get("SCALENE_GPU_HYBRID_AI", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")
