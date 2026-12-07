"""Check real CUPTI records and measure steady-state source-adapter overhead.

Run each mode with the same --iters and compare repeated measurements:
  python test/cupti_torch_attribution_diag.py --mode baseline
  python test/cupti_torch_attribution_diag.py --mode stack
  python test/cupti_torch_attribution_diag.py --mode torch
  python test/cupti_torch_attribution_diag.py --mode torch --workers 2

This is a single-GPU test, not distributed/multi-GPU validation. Timings exclude
collector startup/finalization and do not measure whole-Scalene overhead.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scalene.scalene_cupti import _ensure_cuda_dll_paths, parse_kernel_record
from scalene.scalene_cupti_torch import CUPTITorchAttribution


def step(x, a, b):
    one = x @ a
    two = x @ b
    (one.sum() + two.sum()).backward()
    a.grad = None
    b.grad = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "stack", "torch"), default="torch")
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--dump-records", action="store_true")
    args = parser.parse_args()
    if args.iters < 1:
        parser.error("--iters must be positive")
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    _ensure_cuda_dll_paths()
    from scalene import scalene_cupti_backend as backend

    torch.set_num_threads(1)
    tensors = [
        (torch.randn(256, 256, device="cuda"),
         torch.randn(256, 256, device="cuda", requires_grad=True),
         torch.randn(256, 256, device="cuda", requires_grad=True))
        for _ in range(args.workers)
    ]
    for group in tensors:
        for _ in range(3):
            step(*group)
    torch.cuda.synchronize()
    barrier = threading.Barrier(args.workers)
    errors = []
    timings = []

    def run(group):
        try:
            scope = (CUPTITorchAttribution(backend, lambda name: name == __file__)
                     if args.mode == "torch" else contextlib.nullcontext())
            with scope:
                # Warm the collector's instrumentation and the adapter itself,
                # not only CUDA/PyTorch, before measuring steady-state work.
                for _ in range(3):
                    step(*group)
                    torch.cuda.synchronize()
                barrier.wait(timeout=30)
                started = time.perf_counter()
                for _ in range(args.iters):
                    step(*group)
                    torch.cuda.synchronize()
                timings.append(time.perf_counter() - started)
        except BaseException as exc:
            errors.append(repr(exc))

    records = []
    if args.mode != "baseline":
        backend.set_pm_enabled(False)
        backend.start()
    try:
        if args.workers == 1:
            run(tensors[0])
        else:
            threads = [threading.Thread(target=run, args=(group,)) for group in tensors]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=60)
                if thread.is_alive():
                    raise RuntimeError("Worker did not finish within 60 seconds")
        torch.cuda.synchronize()
        elapsed = max(timings, default=0.0)
        if args.mode != "baseline":
            backend.flush()
            records.extend(backend.drain(True))
    finally:
        if args.mode != "baseline":
            backend.stop()
            records.extend(backend.drain(True))
    if errors:
        raise RuntimeError(errors)
    provenance = Counter()
    backward_lines = set()
    forward_lines = set()
    for record in records:
        filename, line, _device, _duration, _start, _end, _counters, meta = (
            parse_kernel_record(tuple(record))
        )
        source = meta.get("attribution_source", "legacy")
        if args.dump_records:
            print(json.dumps({"file": filename, "line": line, "meta": meta}), file=sys.stderr)
        provenance[source] += 1
        if source == "torch_backward":
            backward_lines.add(line)
        elif source in ("torch_forward", "torch_dispatch"):
            forward_lines.add(line)
    expected = {step.__code__.co_firstlineno + 1, step.__code__.co_firstlineno + 2}
    if args.mode == "torch" and not expected <= backward_lines:
        raise AssertionError(
            f"Actual CUPTI backward lines {backward_lines} do not cover {expected}"
        )
    if args.mode == "torch" and not expected <= forward_lines:
        raise AssertionError(
            f"Actual CUPTI forward lines {forward_lines} do not cover {expected}"
        )
    print(json.dumps({
        "mode": args.mode, "workers": args.workers, "iters_per_worker": args.iters,
        "workload_ms": elapsed * 1000, "kernels": len(records),
        "attribution_sources": dict(provenance),
        "backward_lines": sorted(backward_lines), "expected_forward_lines": sorted(expected),
        "forward_lines": sorted(forward_lines),
        "collection": backend.collection_diagnostics() if args.mode != "baseline" else {},
        "scope": "single_gpu_steady_state_excludes_startup_and_drain",
    }))


if __name__ == "__main__":
    main()
