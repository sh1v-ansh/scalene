"""Shared helpers for Phase 2 TorchBench-style integration workloads."""

from __future__ import annotations

import os
from typing import Any, Callable


def require_cuda() -> Any:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for cupti_torchbench workloads")
    return torch.device("cuda")


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    if not raw:
        return default
    return int(raw)


def run_timed_loop(
    fn: Callable[[], None],
    *,
    iters: int,
    warmup: int,
    label: str,
) -> None:
    if warmup > 0:
        for _ in range(warmup):
            fn()
    for _ in range(iters):
        fn()
    print(f"{label}: iters={iters} warmup={warmup}", flush=True)
