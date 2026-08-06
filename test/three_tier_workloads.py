"""Realistic workloads for PM vs range vs Nsight three-tier comparison.

Each entry defines the script path, expected hot line (forward / GEMM loop),
default iteration count, and an Nsight kernel filter for one representative
SOL replay (not full-model parity on multi-kernel forwards).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

WORKLOAD_DIR = "cupti_torchbench"


@dataclass(frozen=True)
class WorkloadSpec:
    """One GPU integration workload for three-tier validation."""

    name: str
    script: str
    expected_hot_line: int
    kind: str  # "gemm" | "forward"
    default_iters: int
    ncu_kernel_regex: str
    gemm_size: Optional[int] = None
    min_kernel_ms: float = 50.0
    warmup: int = 5

    @property
    def script_base(self) -> str:
        return self.script.replace("\\", "/").split("/")[-1]


WORKLOADS: Tuple[WorkloadSpec, ...] = (
    WorkloadSpec(
        name="gemm",
        script="test/cupti_bench.py",
        expected_hot_line=37,
        kind="gemm",
        default_iters=200,
        ncu_kernel_regex=r".*gemm.*",
        gemm_size=4096,
        min_kernel_ms=400.0,
        warmup=5,
    ),
    WorkloadSpec(
        name="resnet50",
        script=f"test/{WORKLOAD_DIR}/resnet50_infer.py",
        expected_hot_line=33,
        kind="forward",
        default_iters=80,
        ncu_kernel_regex=r".*fprop_implicit_gemm.*",
        min_kernel_ms=100.0,
    ),
    WorkloadSpec(
        name="mobilenet",
        script=f"test/{WORKLOAD_DIR}/mobilenet_infer.py",
        expected_hot_line=31,
        kind="forward",
        default_iters=100,
        # No regex alternation (|): Windows ncu/cmd treats | as a pipe.
        ncu_kernel_regex=r".*depthwise.*",
        min_kernel_ms=50.0,
    ),
    WorkloadSpec(
        name="vit",
        script=f"test/{WORKLOAD_DIR}/vit_infer.py",
        expected_hot_line=31,
        kind="forward",
        default_iters=60,
        ncu_kernel_regex=r".*fprop_implicit_gemm.*",
        min_kernel_ms=80.0,
    ),
    WorkloadSpec(
        name="alexnet",
        script=f"test/{WORKLOAD_DIR}/alexnet_infer.py",
        expected_hot_line=31,
        kind="forward",
        default_iters=80,
        ncu_kernel_regex=r".*fprop_implicit_gemm.*",
        min_kernel_ms=30.0,
    ),
    WorkloadSpec(
        name="resnet50_train",
        script=f"test/{WORKLOAD_DIR}/resnet50_train.py",
        expected_hot_line=42,
        kind="forward",
        default_iters=40,
        ncu_kernel_regex=r".*fprop_implicit_gemm.*",
        min_kernel_ms=80.0,
    ),
    WorkloadSpec(
        name="transformer",
        script=f"test/{WORKLOAD_DIR}/transformer_infer.py",
        expected_hot_line=40,
        kind="forward",
        default_iters=60,
        ncu_kernel_regex=r".*fprop_implicit_gemm.*",
        min_kernel_ms=50.0,
    ),
)

QUICK_WORKLOAD_NAMES: Tuple[str, ...] = ("gemm", "resnet50", "mobilenet")


def workload_by_name(name: str) -> WorkloadSpec:
    for spec in WORKLOADS:
        if spec.name == name:
            return spec
    known = ", ".join(w.name for w in WORKLOADS)
    raise KeyError(f"unknown workload {name!r}; known: {known}")


def workloads_for_run(*, quick: bool, names: Optional[Sequence[str]] = None) -> Tuple[WorkloadSpec, ...]:
    if names:
        return tuple(workload_by_name(n) for n in names)
    if quick:
        return tuple(workload_by_name(n) for n in QUICK_WORKLOAD_NAMES)
    return WORKLOADS
