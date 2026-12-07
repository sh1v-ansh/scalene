# CUPTI source attribution: implementation and validation

This branch consolidates the existing CUPTI backend, diagnostic fixes and
standalone source-attribution experiments, then adds an opt-in integration.
New consolidation and implementation commits use their actual creation dates.
The original collaborators' history remains below them; this is not evidence
that the new integration existed in August.

## What is integrated

The native collector still obtains kernel timestamps and correlation IDs from
CUPTI. It saves the source at CUDA launch entry, associates it with the launch
correlation ID, and joins that location to the later kernel activity record.
Python drains those records into GPUStatistics and the JSON profile.

The default `--gpu-attribution stack` uses Python frames. When a native worker
has no originating Python frame, inspecting another Python thread is only a
heuristic. JSON now distinguishes `python_stack`, `other_thread_heuristic`,
`unknown` and explicit framework propagation.

The optional `--gpu-attribution torch` adds a Python interception layer:

1. TorchFunctionMode observes forward outputs after autograd attaches grad_fn.
2. TorchDispatchMode scopes dispatched operations with their user source line.
3. Autograd node pre/post hooks propagate the saved forward line onto the
   executing backward thread through a native thread-local source stack.
4. The same CUPTI callback reads that explicit context, then the normal
   correlation-ID and activity-record pipeline continues.

This mode does **not** start `torch.profiler` or Kineto. It also disables Scalene's
existing TorchProfiler adapter for the run to avoid duplicate tracing. It does
depend on PyTorch's Python modes and autograd hook APIs. PyTorch is not a mandatory
Scalene package dependency; this mode uses the profiled application's existing
installation. Pure CUPTI stack mode remains available.

## Correctness and lifecycle fixes

- Each outstanding CUPTI activity buffer now has distinct ownership. Previously
  every request received the same global buffer, allowing per-thread requests to
  overwrite one another. Completed buffers return to a pool retaining at most
  eight 1 MiB buffers; additional in-flight buffers are allocated as necessary.
- Source sessions can invalidate contexts across threads after an exception.
  Hook handles are weakly tracked and removed when the context exits.
- A second attribution context on the same Python thread is explicitly rejected.
  Separate Python submission threads must each enter their own context, and all
  work must finish before the contexts exit. A retained graph can run backward
  repeatedly while its context remains active.
- After a backward exception, exit the context before resuming work. Catching a
  backward failure and continuing inside that same context is not supported.
- Finalization drains records again after collector stop, and only then reads
  collection diagnostics. Records delivered during stop are no longer omitted.
- Benchmark size, iteration and warmup environment settings are now honored.

`gpu_collection_diagnostics` reports valid kernel records received, records with
no saved correlation mapping, and CUPTI-reported dropped activity records for
this process's collector. These counts are not proof of correct source mapping
and are not an aggregate loss rate across subprocesses.
`n_gpu_attribution_sources` contains per-line or per-function record counts by
attribution method. An unmodified older backend is reported as `legacy_unknown`.

## Measurements on this laptop, 2026-12-07

Hardware: RTX 4060 Laptop GPU, Windows, Python 3.11.15, PyTorch 2.11.0+cu130,
CUDA toolkit 13.3. These are local checks, not an upstream acceptance or release.

The focused regression suite passed **168 tests, with one skipped**. It covers
the CUPTI wrapper, metrics and diagnostics, source-hook lifecycle, package
metadata, benchmark settings, child argument propagation and the existing
PyTorch profiler. See
[`validation/cupti-tests-2026-12-07.txt`](validation/cupti-tests-2026-12-07.txt).
Ruff and the full repository test suite were not run.

The real-CUPTI diagnostic collected 130 records with one submission thread and
260 with two threads, for ten measured iterations plus three collector warmups
per thread. Both distinct forward matmul lines were recovered for forward and
backward kernels. Both runs reported zero unmatched correlation records and
zero CUPTI-reported drops. This validates these controlled single-GPU cases;
it does not establish a general accuracy or miss percentage.

The complete Scalene CLI also ran successfully on ten 256x256 matmuls with PM
disabled: twelve kernel records, including both random-number initialization
kernels, with all ten matmuls attributed to the expected line.

A second full CLI run used
[`../test/cupti_autograd_demo.py`](../test/cupti_autograd_demo.py). It collected
103 records and exported backward provenance on both forward matmul lines,
11 and 12, with zero unmatched correlations and zero reported drops. This is
the recommended interview demo. The compact exported evidence is in
[`validation/cupti-autograd-cli-2026-12-07.json`](validation/cupti-autograd-cli-2026-12-07.json).

Three fresh-process timing trials per mode used two 256x256 FP32 matmuls and
backward, fifty measured iterations, and three collector/adapter warmups. The
execution order was rotated. Median measured workload durations were:

- No collector: 61.55 ms.
- Direct CUPTI with stack attribution: 82.04 ms, **33.3% overhead**.
- CUPTI with optional PyTorch source propagation: 154.91 ms, **151.7% overhead**.

Raw trials and methodology are in
[`validation/cupti-attribution-2026-12-07.json`](validation/cupti-attribution-2026-12-07.json).
These short, launch-heavy measurements exclude startup, finalization, PM counters
and whole-Scalene profiling. They are not universal overhead estimates. The
optional mode trades runtime for better backward provenance and is unsuitable
as an always-on default at this measured cost. No new Nsight comparison was run.

## Installation and scope

This source backend needs a CUDA toolkit at build time, its CUPTI libraries at
runtime, a compiler, and appropriate driver support. An installed PyTorch CUDA
wheel is not a replacement for this backend's build toolchain. The current
ProfilerHost API calls compile with toolkit 13.3; toolkit 12.8 headers lack them.
Setup now checks those APIs and skips the optional CUPTI extension when absent,
allowing the ordinary CPU/NVML build path instead of failing its compilation.
Selecting torch attribution without a suitable native backend produces an error.

Package version discovery no longer imports Scalene or PyTorch during setup.
This prevents loading extension DLLs that the build then needs to replace.
The changed CUPTI extension was freshly compiled and exercised on this laptop.
A fully clean Windows installation was **not** verified: the existing memory
library build needs a Detours download, and GitHub DNS was unavailable here.
The runtime checks used existing baseline native support DLLs plus the rebuilt
CUPTI extension. A clean installation on another machine remains a release gate.

Real multi-GPU/DDP/NCCL, CUDA graph replay, compiled/fused graphs, arbitrary
framework background queues and all supported Python/PyTorch versions have not
been validated. Kernel attribution is at the chosen Python operation's source
line, not an explanation of every internal fused kernel. Windows validation
does not establish Linux behavior.

The GPU memory column remains a sampled residency observation. On single-GPU
Windows systems, unavailable per-process NVML accounting can trigger device-wide
fallback. A displayed 2 GB must not be presented as memory allocated by one
matmul. The existing UI wording is still too strong here; use kernel timing and
the provenance diagnostic for the interview demo. PM `*` values also remain
legitimate when counters are absent or intentionally suppressed. Do not force
numbers into those columns or claim Nsight parity from historical experiments.

## Reproduce and present

From this checkout, using the existing environment in PowerShell:

```powershell
$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3'
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
& C:\Envs\ml-torch\python.exe -B test/cupti_torch_attribution_diag.py --mode torch --iters 10
& C:\Envs\ml-torch\python.exe -B test/cupti_torch_attribution_diag.py --mode torch --iters 10 --workers 2
```

Run the diagnostic directly; do not launch it under Scalene because it owns the
collector itself. For a repeat timing study, run baseline, stack, torch in that
order, then torch, baseline, stack, then stack, torch, baseline, each with
`--iters 50` in a fresh process. Run GPU experiments sequentially.

For the actual Scalene CLI:

```powershell
& C:\Envs\ml-torch\python.exe -B -m scalene run --gpu --no-gpu-pm --gpu-attribution torch --no-memory --no-stacks -o autograd-demo.json test/cupti_autograd_demo.py
```

For the original forward-only benchmark:

```powershell
$env:SCALENE_GPU_GEMM_SIZE = '256'
$env:SCALENE_GPU_BENCH_ITERS = '10'
$env:SCALENE_GPU_BENCH_WARMUP = '0'
& C:\Envs\ml-torch\python.exe -B -m scalene run --gpu --no-gpu-pm --gpu-attribution torch --no-memory --no-stacks -o demo.json test/cupti_bench.py
```

For the interview, explain the existing collaborative CUPTI foundation first.
Then show the source-propagation integration, buffer-ownership fix, tests and
measured tradeoff as concrete engineering work. Walk through the two independent
forward lines and the backward records, showing provenance rather than claiming
all profilers fail this task. PyTorch and Nsight already have powerful tracing
and attribution facilities; this work brings those questions into Scalene's
source-line workflow with direct CUPTI collection. Finish with the remaining
performance and validation work, including Linux and actual distributed runs.

The PM diagnostic was also rerun after rebuilding the backend. It collected
counters on 60 of 60 kernels. The available active-only bandwidth counter
saturated at 100%, and the analysis intentionally declined to report effective
DRAM bandwidth (diagnostic exit code 2). This is evidence of counter collection,
not bandwidth accuracy or full metric coverage. See
[`validation/cupti-pm-2026-12-07.txt`](validation/cupti-pm-2026-12-07.txt).
