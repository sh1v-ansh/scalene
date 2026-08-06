# CUPTI GPU Profiling — Agent Handoff

This document captures context for the **CUPTI fine-grained GPU profiling** work on branch `cupti-profiling-extension` (and related uncommitted changes). Read this **before** touching CUPTI/PM/GUI code.

**Also read:** `CLAUDE.md` (build/test conventions), `Scalene-Debugging.md` (output pipeline), `Scalene-GUI.md` (adding columns/charts). **File inventory:** [Appendix A](#appendix-a-file-inventory-maintained) — keep updated when adding or changing CUPTI-related files.

**Target hardware:** NVIDIA Kepler+ for Activity kernel timing; **Volta+ (CC ≥ 7.0)** for PM Sampling. Primary dev/test: **Windows**, **AD104 (RTX 4070)**, WDDM, admin + GPU perf counter access.

**Design budget:** ~10–20% Scalene overhead; PM interval 2 ms GPU-time (`kSamplingIntervalGpuTimeNs` in `scalene_cupti_pm_sampling.cpp`).

**Measured overhead (Windows AD104, admin, PM active, median of 5 runs, `cupti_bench.py`):**

| Mode | Overhead (median) |
|------|-------------------|
| Single-pass PM (`--gpu`) | **~+17%** |
| Multipass PM (`--gpu-pm-multipass`) | **~+23%** |
| Activity-only (`--no-gpu-pm`) | ~+0.8% |

**Status (2026-06-25):** **Three-tier validation (PM / range / Nsight) green on GEMM** (RTX 4070 SUPER, Windows admin). **Hybrid `sass_static` AI + PM byte estimation** on dense GEMM bench lines; **forward multi-kernel suppression** (no bogus PM bytes/BW/AI on CNN forwards). P0/P1 complete; P2 stall-bound fallback and cubin hook **planned**. See §17.8, §20, §18.5.

**Validated E2E (`test/e2e_cupti.ps1`, admin, AD104):**

| Step | Mode | Hot line (cupti_bench.py:37) | Grade |
|------|------|------------------------------|-------|
| Single-pass | `--gpu` | BW%≈100, FLOP%=0, AI=0, bound=`memory` (BW-only) | B |
| Multipass (5 passes) | `--gpu-pm-multipass` | BW%≈100, FLOP%≈16.7 (occ proxy), AI≈5.7~, **bound=`""`** | B |
| Range (early complete) | `--gpu-pm-precise=test/cupti_bench.py:37` | BW%≈100, AI≈4.7~ `inst_instruction_proxy`, bound=`memory` | B |

---

## 0. Quick reference (human-readable)

### What Scalene GPU profiling is

Scalene tells a Python developer **which source lines launch GPU work**, **how long that work runs on the GPU**, and (when hardware allows) **whether the line is memory-bound or compute-bound** — without opening Nsight. It is **directional by default** and **exact only when you opt in** to range mode on specific lines.

Think of three layers:

1. **Kernel timing (always on with `--gpu`)** — high confidence `_GPUms` from CUPTI Activity API.
2. **Sampled counters (default PM)** — periodic hardware snapshots; good for “is this line DRAM-saturated?”
3. **Exact counters (range mode)** — audit-grade bytes + instruction counts on lines you name; costs more wall time.

### Which command should I use?

| I want… | Command |
|---------|---------|
| Fast profile + kernel ms + rough memory hint | `scalene run --gpu prog.py` |
| Full BW% + FLOP% columns on Ada / counter-limited GPUs | `scalene run --gpu --gpu-pm-multipass prog.py` |
| **Estimated AI** on hot lines (no extra scope) | Same as multipass — see `n_gpu_ai_source=estimated_roofline` |
| **Exact AI** on one hot line before optimizing | `scalene run --gpu --gpu-pm-precise=path/to/file.py:LINE prog.py` |
| **Auto exact on hottest line** (two-pass) | `scalene run --gpu --gpu-pm-precise=auto prog.py` |
| **Exact on hot line from prior profile** | `scalene run --gpu --gpu-pm-precise=hot --gpu-pm-precise-from-profile=prev.json prog.py` |
| Kernel ms only (no admin / no PM) | `scalene run --gpu --no-gpu-pm prog.py` |
| Validate the stack on Windows | Admin PowerShell: `.\test\e2e_cupti.ps1` |

**Windows:** PM counters need **Administrator** (or NVIDIA Control Panel → Developer → GPU performance monitoring). Kernel ms works without admin.

**Reference bench:** `test/cupti_bench.py` line **37** = memory-bound GEMM (`c = a @ b`); line **38** = sync.

### How to read the columns

| Column | Meaning | Trust level (default / multipass / range) |
|--------|---------|-------------------------------------------|
| `_GPUms` | Total GPU time for kernels launched from this line | **High** (Activity API) |
| `BW%` | DRAM throughput as % of peak sustained active | **Good** when PM collected |
| `FLOP%` | SM throughput %, or **occupancy proxy** on Ada when SM pass fails | **Directional** on Ada multipass |
| `AI` | Arithmetic intensity (FLOP/byte) | **GEMM:** `sass_static` hybrid (multipass) or exact (range); **forwards:** often blank |
| `bound` | sync / launch / mem / cmp heuristic | **GEMM range:** high when `sass_static`; **Ada multipass:** blank unless trusted AI; **forwards:** usually blank |

JSON field `n_gpu_ai_source`:

- `""` — no AI computed
- `"sass_static"` — static GEMM/SASS FLOPs ÷ measured or PM-estimated bytes (**high trust on single-kernel GEMM**)
- `"counters"` — from hardware byte + op counters (range mode, GEMM-like kernels)
- `"estimated_roofline"` — from PM throughput % and device peaks (**single-kernel only**; suppressed on multi-kernel forwards)
- `"inst_instruction_proxy"` — inst_executed/byte (**not FLOPs**; suppressed on multi-kernel forwards)

JSON fields for DRAM bytes (2026-06-25):

- `n_gpu_dram_bytes` — cumulative bytes on the line (measured or GEMM PM estimate)
- `n_gpu_dram_bytes_per_replay` — cumulative ÷ replay count
- `n_gpu_dram_bytes_estimated` — `true` when bytes came from PM throughput (not `dram__bytes.sum`)
- `n_gpu_bytes_replay_count` — replays used for per-replay division (bench iters on GEMM, range replay count on range lines)

JSON field `gpu_counter_precision`:

- `"sampled"` — PM overlap attribution
- `"exact"` — range profiler on that line

### Reliability grades (automated)

`test/cupti_validation_matrix.py` assigns **A / B / C / F** per workload. See §17. Rule of thumb:

- **A** — trust AI for optimization hints (range with `ai_source=counters` on GEMM-like kernels)
- **B** — trust kernel ms, PM throughput columns; AI/bound directional or intentionally blank
- **C** — incomplete PM (re-run longer / admin / multipass)
- **F** — broken attribution or validation failure

---

## 0.1 Prerequisites and enabling

### When CUPTI is active

| Condition | Result |
|-----------|--------|
| `scalene run --gpu` (default GPU on) | NVML coarse GPU stats always (if NVIDIA GPU) |
| CUDA toolkit at **build** time | Native module `scalene_cupti_backend` compiled |
| GPU compute ≥ 3.5 (Kepler+) | `ScaleneCUPTI.is_available()` true — **Activity** kernel timing |
| GPU compute ≥ 7.0 (Volta+) | `supports_pm_sampling()` true — PM counters |
| Windows + PM counters | Admin PowerShell and/or NVIDIA Control Panel → Developer → GPU performance monitoring |
| macOS / Apple GPU path | **No CUPTI** — `ScaleneAppleGPU` only; CUPTI is NVIDIA-only in `main()` |

`Scalene.__cupti` is set in `scalene_profiler.main()` only on non-Darwin when `ScaleneCUPTI().is_available()`.

### Build (`setup.py`)

Extension built only if CUDA root found and `cupti.h` exists:

- Sources: `scalene_cupti_backend.cpp`, `scalene_cupti_pm_sampling.cpp`
- Links: `cupti`, `cudart`, `nvperf_host`, `nvperf_target`
- If build skipped: wrapper import fails silently; `--gpu` still gives NVML

### Windows runtime DLLs

`scalene_cupti.py` → `_ensure_cuda_dll_paths()` adds `CUDA_PATH/bin` and `extras/CUPTI/lib64` via `os.add_dll_directory` (Python 3.8+).

### Flags: `gpu` vs `cupti_gpu`

| Flag | Meaning |
|------|---------|
| `gpu: true` (top-level JSON) | NVML/accelerator present; coarse `%` GPU column |
| `cupti_gpu: true` | At least one line has **CUPTI Activity** kernel time |
| `cupti_pm_sampling: true` | At least one kernel contributed **PM counter** samples |

You can have `cupti_gpu` without `cupti_pm_sampling` (kernel ms yes, BW/F empty).

---

## 1. What this feature does

Scalene profiles GPU workloads at **Python line granularity** using NVIDIA CUPTI:

| Layer | Mechanism | Always available? | Columns / data |
|--------|-----------|-------------------|----------------|
| **Activity API** | Kernel start/end timestamps, sync callbacks | When backend built | `_GPUms`, sync bottleneck, line attribution |
| **PM Sampling** | Periodic hardware counters | Volta+; **Windows needs admin / perf counter permission** | BW/F, AI, roofline bottleneck hints |
| **NVML fallback** | Device-wide memory via `ScaleneNVIDIAGPU` | With `--gpu` | GPU memory column (~1 GB on bench) |

PM Sampling is **device-wide and time-sliced** — counter values per kernel are **approximate** (overlap of kernel `[start,end]` with PM sample windows). See header comment in `scalene_cupti_pm_sampling.cpp`.

**Product vision:** Scalene is not Nsight. Target users are ML researchers, simulation engineers, and technical artists who work in Python and need **which line, what kind of slow, what to try next** — plus the AI optimization loop. Nsight remains the tool for expert per-kernel counter sheets.

---

## 1.5 PM tiers (product model)

Three counter modes, **mutually exclusive at runtime** (PM Sampling and range profiling both use the CUPTI Profiler Host but cannot run as overlapping sessions):

| Tier | CLI | Mechanism | Overhead (observed) | Precision | Default? |
|------|-----|-----------|---------------------|-----------|----------|
| **Sampled** | `--gpu` | Activity + PM Sampling @ 2 ms GPU-time | **~+17%** (AD104 bench) | One PM metric on Ada (usually BW%); AI usually empty | **Yes** |
| **Multi-pass sampled** | `--gpu-pm-multipass` | Rotate PM configs (~300 ms/pass); merge by line window | **~+23%** | Full BW% + FLOP% (occ proxy on Ada); **AI ≈ roofline estimate** | Opt-in |
| **Range (precise)** | `--gpu-pm-precise=file:line` | CUPTI Range Profiler (AutoRange + pass rotation per sync) | ~3–4× wall on targeted bench lines | **Exact counters** on targeted lines only | Opt-in |
| **PM off** | `--gpu --no-gpu-pm` | Activity only | **~+0.8%** | Kernel ms only | Opt-in |

**Mutually exclusive at runtime:** PM Sampling (sampled/multipass) and range profiling cannot both be active — they share the CUPTI Profiler Host. `--gpu-pm-precise` disables PM Sampling and sets `gpu_pm_mode: "range"`.

**What each tier fixes:**

| Problem | Sampled | Multi-pass | Range |
|---------|---------|------------|-------|
| Ada single-metric limit (`100/—`) | Partial (one metric) | **Yes** — metrics rotated | **Yes** — per-sync rotation |
| Estimated AI on hot lines | No | **Yes** (`estimated_roofline`) | N/A |
| Exact AI (byte / inst ratio) | No | No | **Yes** (`counters`) |
| Low overhead | **Yes** | Moderate | No (use on 1–3 lines) |

---

## 2. Architecture (current)

High-level data flow from CUDA kernel to GUI column:

```text
User program (PyTorch / CUDA)
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│  scalene_cupti_backend.cpp                                     │
│    Callback API  → Python line stash on launch ENTER/EXIT      │
│    Activity API  → kernel start/end → g_completed_kernels      │
│    Sync hooks    → flush PM or range; drain pending kernels    │
│    Mode dispatch → pm_sampling OR range (never both)           │
└───────────────┬─────────────────────────────┬─────────────────┘
                │                             │
     gpu_pm_mode: sampled/multipass          gpu_pm_mode: range
                │                             │
                ▼                             ▼
┌───────────────────────────┐   ┌───────────────────────────────┐
│ scalene_cupti_pm_sampling │   │ scalene_cupti_range.cpp       │
│  cuptiPmSampling*         │   │  cuptiRangeProfiler (AutoRange)│
│  device-wide 2 ms samples │   │  pass rotation per sync window │
│  overlap → approximate    │   │  exact counters, no overlap math│
└───────────────┬───────────┘   └───────────────┬───────────────┘
                │                               │
                └──────────────┬────────────────┘
                               ▼
              attach counters → CompletedKernel.counters (canonical keys)
                               ▼
Python: scalene_cupti.py → GPUStatistics.record_kernel()
                               ▼
        scalene_json.py / scalene_gpu_bottleneck.py / GUI cupti-display.ts
```

### Python wrapper (`scalene_cupti.py`)

- Never raises if native module missing — `--gpu` degrades to NVML-only.
- `set_pm_mode(False | True | 2)` — `False` = PM off, `True` = sampled/multipass, `2` = range.
- `set_range_targets([(realpath, lineno), ...])` — range mode only.
- `query_pm_window(start_ns, end_ns)` — used by line-level PM aggregation.

### Profiler wiring (`scalene_profiler.py`)

| CLI flag | Effect |
|----------|--------|
| `--gpu` | Enable CUPTI + default PM sampling |
| `--no-gpu-pm` | Activity only; `gpu_pm_mode: "off"` |
| `--gpu-pm-multipass` | `set_pm_mode(True)` + multipass rotation |
| `--gpu-pm-precise=file:line` | `set_pm_mode(2)` + range targets; PM off |
| `--gpu-pm-metric NAME` | Single-pass slot priority override |

Peak device metrics for roofline (`peak_fp32_flops_per_sec`, `peak_dram_gbps`) are populated from `ScaleneNVIDIAGPU` at profiler init and when recording kernels. **Windows note:** peak DRAM uses `nvmlDeviceGetMemoryBusWidth` (PyTorch no longer exposes `memory_bus_width` on all builds).

### Line attribution (Activity API)

1. **Kernel launch** (callback ENTER): read `current_python_line()` (via pywhere), stash in callback `correlationData`.
2. **Launch EXIT**: `store_launch_attribution(correlationId, line)`.
3. **Activity kernel record**: match `correlationId` → `(filename, lineno)`; else `"<unknown>", 0`.

Sync attribution: `cudaDeviceSynchronize` (and equivalents) → `g_sync_events` list.

### Kernel drain record format (Python tuple)

```python
(filename: str, lineno: int, device_id: int, duration_ns: int [, counters: dict[str, float]])
```

- 4-tuple: timing only (no PM data attached).
- 5-tuple: `counters` uses **canonical** metric names (see below).

### Key files (summary)

Core runtime path: **backend** → **pm_sampling** or **range** → **`scalene_cupti.py`** → **`scalene_statistics.py`** → JSON/GUI.

**Full inventory:** see [Appendix A: File inventory](#appendix-a-file-inventory-maintained) — update that table whenever you add or materially change a CUPTI-related file (for cleanup and onboarding).

### Canonical PM metric keys (`scalene_statistics.py`)

| Constant | CUPTI canonical name |
|----------|----------------------|
| `GPU_COUNTER_DRAM_BW_PCT` | `dram__throughput.avg.pct_of_peak_sustained_active` |
| `GPU_COUNTER_FLOPS_PCT` | `sm__throughput.avg.pct_of_peak_sustained_active` |
| `GPU_COUNTER_DRAM_BYTES` | `dram__bytes.sum` |
| `GPU_COUNTER_FFMA_OPS` | `smsp__sass_thread_inst_executed_op_ffma_pred_on.sum` |
| `GPU_COUNTER_FP32_OPS` | `smsp__sass_thread_inst_executed_op_fp32_pred_on.sum` |
| `GPU_COUNTER_INST_EXECUTED_SUM` | `sm__inst_executed_realtime.sum` |
| `GPU_COUNTER_TENSOR_CORE_PCT` | `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active` |
| `GPU_COUNTER_TENSOR_CORE_PCT_ALT` | `sm__pipe_tc_cycles_active.avg.pct_of_peak_sustained_active` |
| `GPU_COUNTER_ACHIEVED_OCCUPANCY` | `sm__warps_active.avg.pct_of_peak_sustained_active` |
| `GPU_COUNTER_SYNC_STALL_RATIO` | `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio` |
| `GPU_COUNTER_ATOMIC_STALL_RATIO` | `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio` |

C++ maps chip-specific raw names to these canonical keys via `canonical_for_metric()` in `scalene_cupti_pm_sampling.cpp`. **Important:** `inst_executed` PM proxies map to `GPU_COUNTER_INST_EXECUTED_SUM`, **not** the FFMA key. SASS FFMA counters are generally **not schedulable** in PM Sampling on Ada.

### Rate vs sum counters in attach

In `counters_for_window()`: metrics matching `.pct`, `.ratio`, or `.avg.` are **rate** metrics — overlap fraction is weighted, then **averaged** across overlapping samples. Sum metrics accumulate `value * overlap_fraction`.

---

## 2.5 Arithmetic intensity (AI) — design and limits

AI = FLOPs per byte moved (roofline x-axis). Scalene computes it in **three tiers**, in priority order:

### Path 1 — Exact counter ratio (`n_gpu_ai_source = "counters"`)

**When:** Range mode collected `dram__bytes.sum` and an op proxy on the same line.

**Formula:** `(fp32_ops + 2×ffma_ops) / bytes`, or `inst_executed / bytes` when SASS FFMA is zero (common on Ada in range mode).

**Example (AD104, `cupti_bench.py:37`):** bytes ≈ 21×10⁹, `inst_executed` ≈ 1.2×10¹¹ → **AI ≈ 5.68**.

### Path 1b — Hybrid static/dynamic (`n_gpu_ai_source = "sass_static"`)

**When:** `scalene_gpu_sass_flops.py` can estimate static FLOPs (dense GEMM with `SCALENE_GPU_GEMM_SIZE`, or measured SASS weights) **and** DRAM bytes are available (range `dram__bytes.sum` **or** PM throughput byte estimate on eligible GEMM lines).

**Formula:** `AI = static_flops / bytes_per_replay` (GEMM: `2×N³ / bytes` when size env is set).

**Validated (2026-06-25, three-tier harness):** multipass PM **AI ≈ 351**, range **≈ 334**, Nsight naive **≈ 347**; bytes/replay PM **≈ 391 MB (est.)**, range **≈ 411 MB**, Nsight **≈ 397 MB** on `cupti_bench.py:37` (4096³ GEMM, 200 iters).

**Not used on multi-kernel forward lines** (ResNet `model(x)`): see §18.5.

### Path 2 — Utilization roofline estimate (`n_gpu_ai_source = "estimated_roofline"`)

**When:** No byte counter, but PM collected throughput % and device peaks are known.

**Formula (standard sampling roofline):**

```text
ridge = peak_fp32_flops_per_sec / (peak_dram_gbps × 10⁹)
AI    = ridge × (compute_throughput% / dram_throughput%)
```

**Ada multipass nuance:** SM throughput % often fails to schedule. Multipass falls back to **occupancy** as FLOP% proxy (scaled by `GPU_OCCUPANCY_TO_COMPUTE_UTIL`, default ≈0.386).

**Suppressed on multi-kernel forward lines** and when DRAM BW% &lt; 5% (avoids AI blowups). Capped at `GPU_ROOFLINE_MAX_AI` (500).

**Legacy note:** early multipass **AI ≈ 5.7 `estimated_roofline`** on the reference GEMM used occupancy×BW roofline before hybrid `sass_static` shipped; prefer **`sass_static`** for GEMM optimization today.

### Path 3 — Time-based roofline fallback

**When:** Bytes present but op counters implausible; uses FLOP% × peak × kernel_time / bytes.

### What does *not* work on Ada PM Sampling

| Counter | PM Sampling multipass | Range mode |
|---------|----------------------|------------|
| `smsp__sass_thread_inst_executed_op_ffma_pred_on.sum` | Not schedulable | Often zero; use `inst_executed` |
| `dram__bytes.sum` | Pass 4 fails `NOT_SUPPORTED` | **Works** (AutoRange API) |
| `sm__inst_executed_realtime.sum` | Collected (pass 2); not used alone for AI without bytes | **Works** |

**Do not** expect Nsight Compute–grade SASS FFMA op counts or **Speed-of-Light elapsed throughput ratios** in default or multipass mode. That requires kernel replay (range mode or `ncu`). See §17.7.

### 2.6 Accuracy limits vs Nsight SOL (read before trusting roofline)

Scalene multipass uses **CUPTI PM Sampling** (periodic snapshots, one counter group per pass on Ada). Nsight Compute uses **kernel replay** with full counter sets. They answer different questions:

| Metric | Scalene multipass (Ada) | Scalene range (exact) | Nsight SOL (same GEMM) | Comparable? |
|--------|-------------------------|----------------------|-------------------------|-------------|
| Per-launch GPU ms | ~5.7 ms | ~6.1 ms | ~5.5 ms | **Yes** (~±10%) |
| DRAM throughput % | ~13–14% (elapsed or bytes/time) | ~13% (bytes/time) | ~14.7% (elapsed) | **Yes** on GEMM |
| DRAM bytes / replay | ~391 MB (**PM est.**) | ~411 MB (measured) | ~397 MB | **Yes** (~±5%) |
| AI (FLOP/byte) | ~351 **`sass_static`** | ~334 **`sass_static`** | ~347 (naive 2N³/bytes) | **Yes** on GEMM |
| SM throughput % | ~17% (occ proxy) or gemm_static est. | ~50% (gemm_static est.) | ~80% (elapsed SM) | **No** — Ada PM lacks SM elapsed |
| Roofline bound | **`compute`** when `sass_static` | **`compute`** | compute-heavy (SM&gt;DRAM) | **Directional** on GEMM |

**Rule:** On **dense single-kernel GEMM**, trust multipass **BW%, hybrid bytes, `sass_static` AI**. On **multi-kernel forwards**, trust **GPU ms + attribution only** — PM bytes/BW/AI are suppressed (§18.5). Do not compare forward hot-line ms to single-kernel `ncu` duration.

Paired scripts: `test/compare_three_tiers.ps1` (full matrix), `test/compare_nsight_range.ps1` (GEMM pair), `test/compare_nsight_scalene.ps1` (legacy).

### Peak DRAM on Windows

Roofline AI requires `peak_dram_gbps > 0`. `ScaleneNVIDIAGPU.peak_dram_bandwidth_gbps()` uses NVML memory clock × **`nvmlDeviceGetMemoryBusWidth`**. Without bus width, peak DRAM was 0 and AI stayed 0 even when FLOP% and BW% were present.

---

## 3. Profiler lifecycle (critical)

### Startup order (`run_profiler`)

```text
1. set_cupti_owns_gpu_profiling(True) + set_cupti_gpu_profiling_active(True)
2. Scalene.__cupti.start()          # Activity + callbacks (PM not yet)
3. library_profilers.initialize()
4. library_profilers.start_all()    # Skips TensorFlow + PyTorch entirely
5. Scalene.start()                # signals; cupti.start() no-op if already on
6. exec(user program)
```

First CUDA kernel launch → callback → `scalene_cupti_pm::start(0)` (retries until success or `g_pm_start_failed`).

### During profile (normal 100 Hz tick)

```python
_poll_gpu_cupti_activity()  # flush + drain_sync_events ONLY — no kernel drain
```

### `--profile-interval` mode (exception)

When `now >= __next_output_time`, `process_cpu_sample` **does** call `drain()` (without `force`) before `output_profile()`. This can drain kernels **mid-run** (only those with nonempty counters while `g_profiling`). Rare for default runs; **gotcha for long interval profiling**.

### At profile stop

```python
# finally block:
library_profilers.stop_all()   # BEFORE CUPTI finalize
_merge_library_profiler_timing()
Scalene.stop()
  → _finalize_gpu_cupti_stats():
       for up to 8 passes:
           flush()
           batch = drain()       # hold empty-counter kernels while g_profiling
           record_kernel(batch)
       cupti.stop()              # see C++ order below
       flush()
       drain(force=True)         # remaining kernels (timing even if PM empty)
       drain_sync_events()
```

### `cupti_stop()` order (C++)

```text
1. pm::flush() + cuptiActivityFlushAll
2. attach_pm_counters_to_pending()   # while PM still active, before unsubscribe
3. g_profiling = false
4. unsubscribe + disable Activity
5. pm::stop()                       # clears g_samples
```

### `cupti_drain(force)` hold logic

```cpp
hold_empty = !force && g_profiling && !pm::start_failed();
```

- If `start_failed` (e.g. privileges): **no hold** → kernels drain immediately **without** counters → `dram_bw` stays 0 even if Activity works.
- If `force=true`: drain all kernels regardless of counter attachment.

---

## 4. Challenges solved (root causes)

### 4.1 BW/F blank despite PM diag showing 100%

**Symptom:** `n_gpu_kernel_time_sec` ≈ 1.15 s, `n_gpu_dram_bw_pct` = 0, GUI `n/a`.

**Causes (layered):**

1. Early drain at 100 Hz recorded kernels before PM attach → **fix:** defer kernel drain; tick flush only.
2. Kineto (torch/TF) owned profiler API → **fix:** skip library GPU profilers.
3. Global timestamp calibration from first/short kernel → **fix:** per-kernel `prepare_calibration_anchor(start_ns)`.
4. attach after Activity teardown → **fix:** attach in `cupti_stop` before unsubscribe.
5. Stale JSON / no rebuild → verify `elapsed_time_sec` changes and `cupti_pm_sampling` key exists.

### 4.2 PM works in `cupti_pm_diag.py` but not in `scalene run`

Diag: no torch/TF profilers, single drain at end, homogeneous kernels.

Scalene run: mixed kernel queue, library profilers, periodic ticks — all addressed by fixes above.

**Kineto still in stderr?** Conflict not fully resolved — should see neither `ActivityProfilerController` nor `Profiler session started`.

### 4.3 Windows PM privileges

`CUPTI_ERROR_INSUFFICIENT_PRIVILEGES` → `g_pm_start_failed` → hold disabled → empty PM forever.

### 4.4 AD104 single-metric PM

See §8. Verified: `PM Sampling active (1 metric, dram__throughput…)`.

### 4.5 Counter averaging

`gpu_counter_kernel_count` — average only over kernels that contributed each metric.

### 4.6 Display `100/—`

Not `100/0`. Em dash may render as `__` in some fonts = **not measured**.

### 4.8 Ada FFMA / inst_executed canonical mapping (2026-06)

**Symptom:** Multipass showed `smsp__sass…ffma` ≈ 498 and AI = 0.

**Cause:** `sm__inst_executed_realtime.avg.per_cycle_active` was stored under the FFMA canonical key (~500 is a rate, not an op count). Separately, `peak_dram_gbps = 0` on Windows blocked roofline AI.

**Fixes:**

1. `canonical_for_metric()` maps `inst_executed` proxies → `sm__inst_executed_realtime.sum`; avg/per-cycle metrics keep raw names (excluded from AI).
2. Multipass tries `inst_executed.sum` before Triage `pipe_fma*` counters.
3. `nvmlDeviceGetMemoryBusWidth` for peak DRAM on Windows.
4. `utilization_roofline_arithmetic_intensity()` when byte counters unavailable.

---

## 5. JSON / GUI / CLI fields

### Per line

| Field | Source |
|-------|--------|
| `n_gpu_kernel_time_sec` | Sum of Activity `duration_ns` — **high confidence** |
| `n_gpu_dram_bw_pct` | `effective_dram_bw_pct()` — throughput % or bytes/peak derived — **good on Ada when multipass BW pass runs** |
| `n_gpu_flops_pct` | `effective_flops_pct()` — SM %, else **occupancy proxy** on Ada pass 2 — **directional only** |
| `n_gpu_arithmetic_intensity` | Counter ratio or utilization roofline (§2.5) |
| `n_gpu_ai_source` | `""`, `"counters"`, or `"estimated_roofline"` |
| `gpu_bottleneck` | `classify_gpu_bottleneck()` with **device ridge** when peaks known |
| `gpu_counter_precision` | `"sampled"` or `"exact"` on range-targeted lines |
| `n_gpu_peak_memory_mb` / `n_gpu_avg_memory_mb` | NVML samples on 100 Hz tick |
| `n_gpu_percent` | Max of signal GPU samples and `(kernel_time / elapsed) * 100` |

### Top-level

`cupti_gpu`, `cupti_pm_sampling`, `cupti_range_profiling`, `gpu_pm_mode` (`off` / `sampled` / `multipass` / `range`), `peak_dram_gbps`, `gpu`, `gpu_device`.

### GUI / CLI columns (when `cupti_gpu`)

`_GPUms`, `BW%`, `FLOP%`, `AI`, `bound` — width `CUPTI_CLI_EXTRA_WIDTH = 28`.

Rebuild GUI after TS edits: `npm --prefix scalene/scalene-gui run build`.

### 5.1 Bottleneck classification priority

(`scalene_gpu_bottleneck.py`)

1. **sync** — stall ratios, or many `cudaDeviceSynchronize` vs kernels  
2. **launch** — majority of kernels &lt; 10 µs (`GPU_SHORT_KERNEL_THRESHOLD_NS`)  
3. **occupancy** — low warps-active %  
4. **memory / compute** — roofline using AI vs **dynamic ridge** (`peak_fp32 / peak_dram_gbps`) or fallback 16 FLOP/byte  
5. **`""`** — insufficient PM data

**Recent fixes:** `classify_bottleneck` no longer passes `kernel_count=1` for sync/launch heuristics after line PM aggregation (was causing false sync/launch labels).

---

## 6. Reference benchmark (`test/cupti_bench.py`)

| Item | Value |
|------|--------|
| Matmul line (target) | **Line 37** — `c = a @ b` |
| Sync line | **Line 38** — `torch.cuda.synchronize()` |
| Warmup | 5 iters at line 51 call (still profiled) |
| Main loop | 200 iters, 4096² tensors |
| Expected (multipass, admin) | ~1.2 s kernel on line 37; BW% ≈ 100; FLOP% ≈ 16.7 (occ); **AI ≈ 5.68** `estimated_roofline`; `bound=memory` |
| Expected (range, admin, early complete default) | ~1.2 s kernel; **AI ≈ 4.7–5.7** `counters`; `gpu_counter_precision=exact`; wall **~1.8 s** |
| Expected (range, `EARLY_COMPLETE=0`) | Same AI/BW%; wall **~5.2 s** (full pass rotation every sync) |

TensorFlow **oneDNN log lines** on import are harmless noise (torch/TF installed).

---

## 7. Tests and diagnostics

| Script / test | Purpose |
|---------------|---------|
| `test/cupti_pm_diag.py` | PM in isolation; exit 0 if counters attached |
| `test/cupti_profile_path_diag.py` | Scalene-like finalize + torch CUPTI flag |
| `test/cupti_bench.py` | Heavy mem-bound GEMM reference |
| `test/cupti_smoke.py` | Minimal end-to-end under Scalene |
| `test/cupti_workloads/*.py` | Diverse workloads (compute, launch, sync) — see §17 |
| `test/cupti_validation_matrix.py` | **Run + validate** workload expectations (§17) |
| `test/cupti_overhead_harness.py` | Median overhead vs bare bench |
| `test/e2e_validate_profile.py` | Human-readable profile summary |
| `test/e2e_cupti.ps1` | Full Windows E2E script |
| `tests/test_cupti_backend_gpu.py` | GPU integration pytest |
| `tests/test_scalene_cupti.py` | Stats + wrapper units (45+ tests) |
| `tests/test_scalene_gpu_bottleneck.py` | Display + classification |
| `.github/workflows/gpu-cupti.yml` | CI unit tests + optional GPU job |

### Verified success (admin, AD104)

```powershell
python -m pip install -e .
python -m pytest tests/test_scalene_cupti.py tests/test_scalene_gpu_bottleneck.py -q
.\test\e2e_cupti.ps1
python test\cupti_validation_matrix.py --run --out-dir $env:TEMP\cupti-matrix --strict
python test\cupti_overhead_harness.py --runs 10
python test\cupti_overhead_harness.py --multipass --runs 5
```

---

## 8. PM metric selection (hardware reality)

`kMetricSlots[]` priority in C++:

1. DRAM throughput %  
2. SM throughput %  
3. Tensor core %  
4. DRAM bytes  
5. FFMA ops  
6. Occupancy %  
7. Sync stall ratio  

Startup tries **single-metric** configs first, then groups 7→2, with `SetConfig` retries (GPU_TIME vs SYSCLK, KEEP_LATEST vs OLDEST).

**On RTX 4070 / AD104:** single-pass typically collects **one metric** (DRAM throughput % wins). Use **`--gpu-pm-multipass`** for full BW% + FLOP% columns.

### Implemented CLI

| Flag | Status |
|------|--------|
| `--gpu-pm-multipass` | **Shipped** — rotates BW → ops probe → SM/occ/tensor → bytes |
| `--gpu-pm-metric METRIC` | **Shipped** — single-pass slot priority (`dram-bw`, `sm`, `bytes`, `ffma`, `fp32`, `occupancy`, `sync-stall`, or slot 0–7) |
| `--no-gpu-pm` | Activity-only; Pascal-friendly |
| `--gpu-pm-precise` | **Shipped** — range mode on `file:line`, `auto`, or `hot` (§16) |
| `--gpu-pm-precise-from-profile` | **Shipped** — profile JSON for `hot` mode |
| `--gpu-pm-precise-top` | **Shipped** — how many hot lines to range-profile (default 1) |

Multipass rotation default **300 ms**/pass; override: `SCALENE_GPU_PM_MULTIPASS_INTERVAL_MS` (50–60000).

### Ada / multipass approximation limits (not bugs)

| Column | Ada multipass reality |
|--------|----------------------|
| BW% | Reliable (`dram__throughput` pass) |
| FLOP% | Often **occupancy proxy** (~16.7%) when SM throughput fails SetConfig |
| AI | **`estimated_roofline`** via ridge × scaled occ / BW — **validated ≈5.68** on reference GEMM |
| bound | Directionally good for mem-bound GEMM when BW% high and AI below ridge |
| PM pass failures | Pass 2 inst SetConfig, pass 4 bytes — expected; estimate path does not need them |

### Multipass pass plan (AD104)

| Pass | Metric | Typical outcome |
|------|--------|-----------------|
| 1 | `dram__throughput…` | OK — BW% |
| 2 | `sm__inst_executed_realtime.sum` (+ smsp fallback) | Often SetConfig fails; inst may still appear from partial collection |
| 3 | `sm__warps_active…` (SM throughput fallbacks) | OK — occupancy as FLOP% proxy |
| 4 | `dram__bytes.sum` / slot 3 | **NOT_SUPPORTED** on Ada PM Sampling |

Range mode uses a **separate API** (`cuptiRangeProfiler`) and successfully collects bytes + inst_executed on targeted lines.

---

## 9. Gotchas checklist

| Gotcha | Detail |
|--------|--------|
| **`pip install -e .`** | Required after any C++ change |
| **Stale JSON** | Same `elapsed_time_sec` = old file; need `profile saved` message |
| **Admin on Windows** | PM requires it; `start_failed` disables hold → permanent empty PM |
| **Kineto lines in stderr** | TF/Torch profiler conflict — must not appear |
| **Windows timer thread** | Do **not** call CUPTI flush from CPU sampling thread while PM active — crashes process (`rc=4294967295`). `_poll_gpu_cupti_activity()` is a no-op on `win32`; sync callbacks + finalize on main thread. |
| **No mid-run kernel drain** | Except `--profile-interval` periodic output (also skipped on Windows for CUPTI) |
| **Per-kernel calibration** | Required for mixed kernel queues |
| **`100/—` not broken** | F side not collected this run |
| **`attach` when `!is_active()`** | No-op — must attach in `cupti_stop` before `pm::stop` |
| **Library profilers off** | No PyTorch JIT CPU attribution during CUPTI GPU runs (tradeoff) |
| **Queue growth** | Kernels held until stop; fine for typical runs (hundreds of kernels) |
| **Python 3.8/3.9 types** | No `\|` unions in runtime-evaluated annotations |
| **Three renderers** | JSON, CLI (`scalene view --cli`), GUI — keep all in sync |
| **Short programs** | PM may miss kernels; Activity kernel ms still works |

---

## 10. Stderr messages catalog

| Message | Meaning |
|---------|---------|
| `PM Sampling active (N metric, …)` | PM started OK — note metric names |
| `GPU PM counters unavailable (insufficient privileges)` | No PM; run admin |
| `PM Sampling failed at …` | Config/start failure |
| `PM Sampling was active but no counters were attached…` | After stop — attach failed (calibration/Kineto/hold bug) |
| `CUPTI kernel time was recorded but PM counters (BW/F, AI) are empty…` | On JSON save — admin hint |
| `ActivityProfilerController` / `Profiler session started` | **Bad** — Kineto conflict |

---

## 11. Failure diagnosis (quick)

```text
kernel ms > 0, dram_bw = 0
├── PM Sampling active in stderr?
│   ├── No → privileges / start_failed / build
│   └── Yes → attach path bug OR stale JSON OR Kineto conflict
│       ├── Kineto lines? → fix library profiler skip
│       ├── cupti_pm_sampling false in JSON? → attach/calibration
│       └── diag scripts pass but scalene run fails? → compare finalize path
```

---

## 12. What lies ahead

### Done (v1 / v1.5 / range v1 + AI fixes)

- Sampled PM + Activity (~17% overhead on mem-bound bench, AD104)  
- Multipass PM rotation + line-level PM aggregation  
- **`--gpu-pm-precise`** range profiling (AutoRange + pass rotation)  
- **`--gpu-pm-metric`**, **`--gpu-pm-multipass`**, **`--no-gpu-pm`**  
- Utilization roofline AI + `n_gpu_ai_source` (multipass ≈ range on reference bench)  
- Ada inst_executed canonical mapping; Windows peak DRAM via NVML bus width  
- Dynamic ridge from peak FP32 / peak DRAM  
- Bottleneck kernel_count fix; GUI/CLI PM formatting aligned  
- Pascal Activity without PM  
- Workload validation matrix + **`test/e2e_cupti.ps1`** (10 steps, admin)  
- **`mem-bound-gemm-range`** grade A in validation matrix  

### P2 (in progress, 2026-06-22)

| Item | Status | Notes |
|------|--------|-------|
| **GUI exact-row highlight** | Shipped | Amber row tint + left accent on `gpu_counter_precision: exact` lines |
| **README / docs sync** | Shipped | Tier table, early-complete env, GUI markers |
| **Linux E2E script** | Shipped | `test/e2e_cupti.sh` (parity with Windows `.ps1`) |
| **Linux hardware validation** | Pending | Run `e2e_cupti.sh` on Volta+ Linux with PM privileges |

### P1 (2026-06-22 — validated)

| Item | Status | Notes |
|------|--------|-------|
| **Range overhead** | Validated | Early stop after min flushes + paired bytes/inst samples; wall ~1.8 s on reference bench |
| **Path key matching (Windows)** | Shipped | `line_keys_match` for sample counts + cumulative lookup (realpath vs callback paths) |
| **FLOP%/BW% on range lines** | Shipped | Cumulative merge + `set_line_pm_counters` at stop; pct values capped at 100 in range attach |
| **Quieter Ada multipass stderr** | Shipped | Expected pass failures gated behind `SCALENE_CUPTI_PM_DEBUG=1` |
| **PM debug clarity** | Shipped | Debug prints averages for rate metrics, totals for `.sum` |
| **Occupancy → compute scale** | Shipped | `SCALENE_GPU_OCCUPANCY_SCALE` env (default 0.386, GEMM-calibrated) |
| **Hot/auto stderr dedupe** | Shipped | Removed duplicate hot banner (`Range profiling active` remains) |

**P1 validation trap:** `SCALENE_CUPTI_RANGE_EARLY_COMPLETE=0` disables early stop (full ~5.2 s rotation). Default is `1` (or unset). Remove stale env from PowerShell profile if wall time stays high despite correct AI.

**Env vars (P1):**

| Variable | Default | Purpose |
|----------|---------|---------|
| `SCALENE_CUPTI_RANGE_EARLY_COMPLETE` | `1` | Stop range pass rotation once enough paired bytes+inst samples are collected |
| `SCALENE_CUPTI_RANGE_WAIT_FOR_BOUND` | `0` | When `1`, keep replaying kernels until elapsed SM+DRAM counters merge (slow on conv models) |
| `SCALENE_CUPTI_RANGE_MAX_FLUSHES` | `16` (only with `WAIT_FOR_BOUND=1`) | Cap bound-wait replays; each flush replays all kernels on the target line |
| `SCALENE_CUPTI_RANGE_MIN_FLUSHES` | `max(8, 2×passes)` | Minimum range decode cycles before early stop |
| `SCALENE_CUPTI_RANGE_MIN_PAIRED` | `4` | Minimum bytes **and** inst samples per target line before early stop |
| `SCALENE_CUPTI_PM_DEBUG` | off | Verbose multipass probe/pass failure messages |
| `SCALENE_GPU_OCCUPANCY_SCALE` | `0.386` | Scale occupancy proxy before roofline AI estimate |

### Done in P0 (2026-06-24)

- **`--gpu-pm-precise=auto`** — subprocess multipass discovery + range on hottest line.  
- **`--gpu-pm-precise=hot --gpu-pm-precise-from-profile`** — range on top-N lines from JSON.  
- **GUI** — AI column † (exact) / ~ (estimated) + tooltips.  
- **`docs/gpu-profiling.md`** — tier table and examples updated.

### Out of scope

- Full Nsight Compute parity in default mode; CUPTI on Apple Silicon; Windows build without CUDA toolkit.

---

## 13. Code patterns

### Add PM metric slot

Edit `kMetricSlots[]` → Python constant → `effective_*` / bottleneck → test on hardware.

### Add CLI option

`scalene_arguments.py` → `scalene_parseargs.py` → pass to `pm::start(device, slot_index)`.

### Debug attach

1. `cupti_pm_diag.py`  
2. `cupti_profile_path_diag.py`  
3. Check stderr catalog (§10)  
4. JSON: `cupti_pm_sampling`, line-level `n_gpu_dram_bw_pct`

---

## 14. Quick commands

```powershell
python -m pip install -e .
python test\cupti_pm_diag.py
python test\cupti_profile_path_diag.py
python -m scalene run --gpu -o cupti-bench.json test\cupti_bench.py
python -m scalene run --gpu --gpu-pm-multipass -o cupti-bench-mp.json test\cupti_bench.py
python -m scalene run --gpu --gpu-pm-precise=test/cupti_bench.py:37 -o cupti-bench-range.json test\cupti_bench.py
python -m scalene view --cli cupti-bench-mp.json
python -m pytest tests/test_scalene_cupti.py tests/test_library_registry_cupti.py tests/test_scalene_gpu_bottleneck.py -q
.\test\e2e_cupti.ps1          # Windows admin E2E
./test/e2e_cupti.sh           # Linux/macOS E2E (PM may need root)
python test\cupti_validation_matrix.py --run --quick --out-dir $env:TEMP\cupti-matrix --strict --min-grade B
python test\cupti_overhead_harness.py --runs 10
python test\cupti_overhead_harness.py --multipass --runs 5
npm --prefix scalene/scalene-gui run build
```

---

## 15. Email / owner summary (decisions)

**Vision:** Line-level GPU insight for Python users + AI suggestions — not Nsight replacement.

**Decisions to align on:**

1. **Sampled PM as default** (~5.6% overhead on GPU-bound bench) — directional BW/F/bottleneck for optimization hints.  
2. **Multi-pass PM as v1.5** — feasible within 10–20% budget; fixes Ada `100/—` without range profiling cost.  
3. **Range profiling as opt-in `--gpu-pm-precise`** — exact per-kernel counters for hot lines; higher overhead, explicit scope.  
4. **Scalene owns GPU** — disable PyTorch/TensorFlow GPU profilers (Kineto conflict); CPU-only torch follow-up.  
5. **Approximate PM acceptable** for default tier; label in UI; range mode for precision.  
6. **Split BW and F columns** — separate fields, empty when not collected.

---

## 16. Range profiling — shipped design (v1)

Range mode is **implemented** in `scalene_cupti_range.cpp` and enabled via **`--gpu-pm-precise=file:line[,...]`**. It uses the **CUDA 13 `cuptiRangeProfiler` API** (AutoRange), not the legacy `cuptiProfilerBeginSession` path (which broke Activity on admin GPUs during development).

### 16.1 Design principles (as built)

1. **Activity API always on** — `_GPUms` from Activity regardless of counter mode.  
2. **One counter mode at a time** — PM Sampling **or** range; `set_pm_mode(2)` disables PM.  
3. **Same Python output path** — counters → `record_kernel()` → JSON/GUI/bottleneck.  
4. **Same line attribution** — correlation-ID → `(filename, lineno)` from launch callbacks.  
5. **Opt-in cost** — only targeted lines get exact counters; banner in stderr.  
6. **Windows** — no CUPTI flush from CPU sampling thread; sync + finalize on main thread.

### 16.2 Architecture (as built)

```text
scalene run --gpu --gpu-pm-precise=bench.py:37
        │
        ▼
ScaleneCUPTI.set_pm_mode(2) + set_range_targets(realpath lines)
        │
        ▼
scalene_cupti_backend.cpp
  • Activity → kernel timing (all lines)
  • On targeted launch/sync → range::on_target_launch / on_sync
  • attach → range::attach_counters (exact, no overlap math)
        │
        ▼
scalene_cupti_range.cpp
  • ensure_session (AutoRange, passIndex = 0 per window)
  • Pass rotation per sync: BW% → bytes → inst_executed → SM/occ
  • Batch attach; skip re-attach on kernels that already have counters
        │
        ▼
GPUStatistics → AI via inst_executed/bytes (n_gpu_ai_source=counters)
```

**Not yet extracted:** shared `scalene_cupti_metrics_common.cpp` — metric slots still live in pm_sampling + range separately.

### 16.3 Range pass rotation (v1)

Hardware allows **one metric group per sync window**. Range rotates passes across targeted sync cycles:

| Slot | Primary metric | Fallback |
|------|----------------|----------|
| 0 | `dram__throughput…` (BW%) | — |
| 1 | `dram__bytes.sum` | — |
| 2 | `sm__inst_executed_realtime.sum` | SASS FFMA / FP32 |
| 3 | `sm__throughput…` | occupancy |

Counters merge onto the line by `(filename, lineno)`; `gpu_counter_precision: "exact"` on targeted lines only.

**Warmup:** `SCALENE_CUPTI_SKIP_WARMUP=1` in bench scripts avoids polluting range windows.

### 16.4 CLI and JSON (shipped)

```bash
# Exact counters on line 37 only (~5 s wall on reference bench vs ~1.7 s multipass)
scalene run --gpu --gpu-pm-precise=test/cupti_bench.py:37 -o profile.json test/cupti_bench.py
```

| JSON field | Range mode value |
|------------|------------------|
| `gpu_pm_mode` | `"range"` |
| `cupti_pm_sampling` | `false` |
| `cupti_range_profiling` | `true` |
| Line `gpu_counter_precision` | `"exact"` on targets |
| Line `n_gpu_ai_source` | `"counters"` when bytes + ops validate |

**Not implemented:** `--gpu-pm-precise=hot` without `--gpu-pm-precise-from-profile`; batch auto on multiple GPUs.

**Implemented:** `--gpu-pm-precise=auto`, `--gpu-pm-precise=hot --gpu-pm-precise-from-profile[=N]`.

### 16.5 Interaction with PM Sampling

| Concern | Behavior |
|---------|----------|
| Profiler Host double-init | Prevented — range OR pm_sampling active |
| Line PM aggregation | Skipped when `gpu_pm_mode == range` |
| Multipass + precise | Mutually exclusive at argparse level |
| Kineto / Torch profiler | Still disabled when CUPTI owns GPU |

### 16.6 Mode selection (mermaid)

```mermaid
flowchart TD
  A[scalene run --gpu] --> B{gpu_pm_mode?}
  B -->|sampled default| C[Activity + PM Sampling 2ms]
  B -->|multipass| D[Activity + rotate PM configs]
  B -->|range| E[Activity + Profiler API ranges]
  C --> F[overlap attach approximate]
  D --> G[merge metrics per kernel window]
  E --> H[exact counters on target lines]
  F --> I[GPUStatistics.record_kernel]
  G --> I
  H --> I
  I --> J[JSON / GUI / AI loop]
```

### 16.7 Manual validation — `auto` and `hot` (AD104 admin, 2026-06-22)

Reference commands:

```powershell
python -m scalene run --gpu --gpu-pm-precise=auto -o auto-precise.json test\cupti_bench.py
python -m scalene run --gpu --gpu-pm-multipass -o explore.json test\cupti_bench.py
python -m scalene run --gpu --gpu-pm-precise=hot --gpu-pm-precise-from-profile=explore.json -o hot-precise.json test\cupti_bench.py
```

**Expected stderr during discovery / multipass (not bugs on Ada):**

- Pass 2 (`sm__inst_executed_realtime.sum`) → `cuptiPmSamplingSetConfig (CUPTI_ERROR_NOT_SUPPORTED)`
- Pass 4 (`dram__bytes.sum`) → `config_add_metrics (CUPTI_ERROR_NOT_SUPPORTED)`
- Multipass still collects BW% + occupancy proxy on lines 32–37; range mode collects bytes + inst on line 37 via a different API path.

**Observed timings (`cupti_bench.py`, size=4096, iters=200):**

| Mode | Wall | Line 37 counters |
|------|------|------------------|
| Multipass discovery | ~1.38 s | BW%, inst_executed, occupancy (partial passes) |
| Range on `:37` (early complete) | **~1.8 s** | `dram__bytes.sum`, `sm__inst_executed_realtime.sum`, exact AI ~4.7† |
| Range on `:37` (`EARLY_COMPLETE=0`) | ~5.2 s | Same counters; full pass rotation |
| `auto` (discovery + range) | ~1.4 s + ~1.8 s | Same as range on hottest line (`:37`) |
| `hot` from `explore.json` | ~1.8 s | Same exact counters on line picked from prior profile |

**PM debug on line 37 (range pass):** `dram__bytes.sum` ≈ 21×10⁹, `sm__inst_executed_realtime.sum` ≈ 1.2×10¹¹ → AI ≈ 5.68 (`n_gpu_ai_source=counters`, `gpu_counter_precision=exact`).

**stderr hygiene:** One `auto` invocation should print `pass 1/2` once, then `pass 2/2`, then `Range profiling active`. If you see two full discovery blocks before a single range run, you likely pasted or ran multiple commands in one session (each `auto`/`hot` resolution prints its own banner).

**P1 range overhead:** With default `SCALENE_CUPTI_RANGE_EARLY_COMPLETE=1`, range rotation stops after **≥8 flushes** and **≥4 paired** bytes+inst samples per target line (tunable via env). Validated on AD104: AI ~4.7–5.7, wall **~1.8 s** vs **~5.2 s** with early complete off. Set `SCALENE_CUPTI_RANGE_EARLY_COMPLETE=0` to rotate on every sync (fullest counter sums, slowest).

---

## 17. Validation methodology (before range profiling)

**Goal:** Prove sampled + multipass is **directionally correct** across workload types, document where approximations lie, and establish baselines so range mode can be judged against roofline fallback.

### 17.1 What we can validate without range mode

| Metric | Method | Confidence |
|--------|--------|------------|
| GPU ms | Activity vs bare wall time on synced loops | High |
| Line attribution | `CUPTI_*_LINE` markers in test scripts | High |
| BW% (multipass) | Mem-bound GEMM high; compute-bound **FLOP%** higher (BW% may still peg at 100 on Ada) | Directional |
| FLOP% | Presence; may be occupancy proxy on Ada | Directional |
| AI | `n_gpu_ai_source`; multipass **≈5.68 estimated** on GEMM; range **≈5.68 counters** | Label + magnitude check on range |
| bound | Soft per-workload expectations | Directional |
| Overhead | `cupti_overhead_harness.py` | Quantitative |

**Do not** assert exact AI/FLOP% in CI — assert presence, source tag, and plausibility ranges.

### 17.2 Four-layer test pyramid

```text
L1  Unit (no GPU)     pytest tests/test_scalene_cupti.py tests/test_scalene_gpu_bottleneck.py …
L2  GPU smoke         pytest tests/test_cupti_backend_gpu.py -m gpu
L3  E2E scripts       test/e2e_cupti.ps1  (Windows admin)
L4  Workload matrix   test/cupti_validation_matrix.py --run --strict --range
L5  Edge + Nsight     test/edge_cases_cupti.ps1  (matrix + optional compare_nsight_scalene.ps1)
```

### 17.3 Workload matrix cases

See `test/cupti_validation_matrix.py` for line numbers and thresholds.

| Case | Script | Hot line | Checks |
|------|--------|----------|--------|
| smoke-default | `test/cupti_smoke.py` | 29 | kernel ms |
| mem-bound-gemm-multipass | `test/cupti_bench.py` | 37 | BW%, FLOP%, AI~, bound may be blank |
| mem-bound-gemm-single-pass | `test/cupti_bench.py` | 37 | BW% only (Ada) |
| compute-bound-multipass | `test/cupti_workloads/compute_bound.py` | 25 | FLOP% > GEMM |
| launch-overhead | `test/cupti_workloads/launch_overhead.py` | 26 | bound=`launch` (Activity tier) |
| sync-heavy | `test/cupti_workloads/sync_heavy.py` | 24 / sync **26** | sync line bound=`sync` |
| mem-bound-gemm-range | `test/cupti_bench.py` | 37 | range BW% + AI (often inst proxy on Ada) |

**Runtime:** full matrix (7 cases with `--range`) typically **10–20 min** on AD104 admin (multipass = **5 passes** each). Use `--quick` for smoke + mem-bound only (~3–5 min). `launch-overhead` defaults to 400 sync iters (`CUPTI_LAUNCH_ITERS` env to override).

### 17.4 Approximation quality rubric (automated)

The validation matrix assigns each workload an **A/B/C/F grade** via
``test/cupti_validation_grades.py`` and prints per-column trust flags
(``gpu_ms``, ``pm``, ``bound``, ``ai``).

| Grade | Meaning | Trust flags |
|-------|---------|-------------|
| **A** | Use for optimization hints | gpu_ms + pm + bound; AI exact when `ai_source=counters` |
| **B** | Directional only | gpu_ms + pm throughput; AI/bound approximate |
| **C** | Incomplete PM | Re-run longer, admin, or multipass |
| **F** | Broken | Validation failed or wrong attribution |

```powershell
# Fail on validation errors (F) OR any case below grade B (default min-grade):
python test\cupti_validation_matrix.py --run --out-dir $env:TEMP\cupti-matrix --strict --min-grade B
```

Expected on AD104 admin (2026-06-24 E2E + edge runs):

- smoke-default: **B** (single-pass, BW only)  
- mem-bound-gemm-multipass: **B** (AI `estimated_roofline` ≈ 5.7; **bound blank**)  
- mem-bound-gemm-range: **B** on Ada (AI `inst_instruction_proxy`; not grade A unless sass counters validate)  
- launch-overhead: **A** Activity-only (`bound=launch` on line 26)  
- sync-heavy: **A** Activity-only (`bound=sync` on line 26)  
- compute-bound-multipass: **B** (FLOP% > mem-bound GEMM)

```powershell
# Full E2E (10 steps, ~5–10 min)
.\test\e2e_cupti.ps1

# Edge cases + full matrix + optional Nsight (~15–25 min)
.\test\edge_cases_cupti.ps1

# Quick matrix (smoke + multipass GEMM)
python test\cupti_validation_matrix.py --run --quick --out-dir $env:TEMP\matrix --strict --min-grade B

# Full matrix including range tier
python test\cupti_validation_matrix.py --run --range --out-dir $env:TEMP\matrix --strict --min-grade B

# Nsight paired comparison (cupti_bench GEMM)
.\test\compare_nsight_scalene.ps1
```

### 17.5 Nsight spot checks (completed AD104)

Paired run (`test/compare_nsight_scalene.ps1`, 2026-06-24):

| Check | Result |
|-------|--------|
| Per-launch GPU ms | **PASS** (~4% vs Nsight) |
| Occupancy vs Scalene FLOP% | **PASS** (16.7% exact) |
| SOL SM:DRAM ratio | **Not comparable** in multipass (see §2.6) |
| Bound label | Scalene blank (correct); Nsight compute-heavy |

Open `gemm.ncu-rep` roofline chart for visual SOL bound on the replayed cutlass kernel.

### 17.6 Pre–range-profiling checklist

- [x] L1 pytest green (72+ CUPTI tests)  
- [x] Validation matrix `--strict --min-grade B` green (`--quick`)  
- [x] Overhead documented (single + multipass)  
- [x] Full `e2e_cupti.ps1` green (admin) — includes range tier  
- [x] `--gpu-pm-precise` shipped (§16)  
- [x] Multipass roofline AI magnitude check on reference GEMM  
- [x] Bound sanity: blank when occupancy proxy + estimated AI (no false `memory`)  
- [x] Nsight spot check on mem-bound GEMM (§17.5)  
- [x] Edge workloads: launch + sync bound labels  
- [ ] Full matrix `--range` on Linux (optional)

### 17.7 Accuracy limitations summary (product guidance)

**Trust for optimization decisions:**

| Tier | GPU ms | BW% (GEMM) | AI (GEMM) | Bound mem/cmp (GEMM) | Forwards |
|------|--------|------------|-----------|----------------------|----------|
| `--gpu` (sampled) | ✓ | directional | usually empty | BW-only heuristic | ms + attribution |
| `--gpu-pm-multipass` | ✓ | ✓ (~13% on GEMM) | **`sass_static` hybrid** | **`compute`** when `sass_static` | ms only (PM roofline suppressed) |
| `--gpu-pm-precise` | ✓ | ✓ bytes/time on target | **`sass_static`** on GEMM | high on GEMM | line-aggregate bytes |
| Nsight / `ncu` replay | ✓ per kernel | SOL elapsed | naive / SOL | **expert SOL** | single-kernel reference |

**What we tested (admin, RTX 4070 SUPER):**

1. `test/e2e_cupti.ps1` — 10/10 steps green  
2. `test/compare_nsight_scalene.ps1` — timing + occupancy match; SOL ratios documented as non-comparable  
3. `launch_overhead.py` — `gpu_bottleneck=launch` without PM  
4. `sync_heavy.py` — `gpu_bottleneck=sync` on synchronize line  

**What multipass is good for:** finding hot lines, kernel ms, occupancy tuning, “is DRAM active saturated?”  

**What multipass is not good for:** Nsight-equivalent roofline bound, SOL SM:DRAM ratios, exact AI on conv/attention.

**User-facing message when bound is blank:** GUI tooltip / optimization insights explain occupancy-proxy limitation; prefer `--gpu-pm-precise=file:line` or Nsight for mem vs compute verdicts on **conv/forwards**. On **dense GEMM**, `bound=compute` with `sass_static` AI is actionable.

### 17.8 Three-tier validation harness (PM / range / Nsight)

Automated comparison for **realistic workloads** (reference GEMM + TorchBench forwards):

| Script | Purpose |
|--------|---------|
| `test/three_tier_workloads.py` | Workload registry (hot lines, iters, ncu kernel regex) |
| `test/compare_three_tiers.ps1` | Run multipass → range → `ncu` per workload, then compare |
| `test/compare_three_tiers.py` | Side-by-side table + reliability matrix from saved JSON/`ncu-rep` |
| `tests/test_compare_three_tiers.py` | Unit tests (no GPU) |

```powershell
pip install -e .
.\test\compare_three_tiers.ps1 -Quick          # gemm, resnet50, mobilenet
.\test\compare_three_tiers.ps1 -Workload gemm -Iters 200
python test/compare_three_tiers.py --out-dir $env:TEMP\scalene-three-tier-... --matrix --quick
```

**How to read results:**

| Workload kind | Trust PM for | Trust range for | Trust Nsight for |
|---------------|--------------|-----------------|------------------|
| **GEMM** (`cupti_bench.py:37`) | ms, BW%, hybrid bytes/AI, bound (with `sass_static`) | ms, BW%, bytes, AI, bound | SOL SM/DRAM%, bytes, naive AI |
| **Forward** (ResNet, MobileNet) | **ms + attribution only** | ms vs PM; bytes = line aggregate | single-kernel SOL reference (not full forward) |

**Env isolation:** `compare_three_tiers.ps1` clears `SCALENE_GPU_GEMM_SIZE` / `SCALENE_GPU_BENCH_ITERS` between workloads so ResNet uses registry iters (80), not GEMM’s 200.

**Nsight on MobileNet:** kernel regex must avoid PowerShell `|` parsing — script uses argument splatting (`& ncu @ncuArgs`).

---

## 18. Phase 2 — TorchBench / PyTorch workloads

Real-model integration tests live in `test/cupti_torchbench/`. These validate **line attribution** and **PM usability** on PyTorch — not Nsight SOL parity on every fused kernel.

### 18.1 Scripts

| Script | Purpose |
|--------|---------|
| `test/phase2_torchbench_profile.ps1` | Profile all torchbench models (default + multipass) |
| `test/summarize_phase2_torchbench.py` | Attribution + grade summary |
| `test/compare_nsight_torchbench.ps1` | ResNet50 multipass + optional ncu on one conv2d kernel |
| `test/compare_nsight_torchbench.py` | Attribution table + **LLM/programmer decision guide** |

```powershell
.\test\phase2_torchbench_profile.ps1          # all models
.\test\phase2_torchbench_profile.ps1 -Quick   # resnet, mobilenet, transformer
.\test\compare_nsight_torchbench.ps1          # ResNet50 + decision guide
```

Env vars: `CUPTI_TB_BATCH`, `CUPTI_TB_ITERS`, `CUPTI_TB_WARMUP`.

### 18.2 Line attribution (ResNet50 infer)

Expected hot line: **`resnet50_infer.py:33`** (`y = model(x)`). Function `step()` rollup must show the same BW/FLOP/AI as aggregated lines (peaks copied in `build_function_stats`).

### 18.3 Nsight on full models

ResNet forward = hundreds of kernels. Compare **hot-line ms/iter** and **attribution**, not single-kernel ncu duration to full forward time. Use ncu SOL on top kernels for expert mem/cmp only.

### 18.4 Optimization decisions (programmer / LLM)

| Scalene signal | Safe action | Do not |
|----------------|-------------|--------|
| High GPU ms on forward line | Optimize that line; try `--gpu-pm-precise=hot` | Change dtype from AI~ alone |
| `bound=sync` | Reduce sync frequency | Assume compute-bound |
| `bound=` blank on conv | Uncertain mem/cmp | Memory opts from BW% active alone |
| `AI~` estimated | Rank lines relatively | Compare to Nsight naive AI |

See `test/compare_nsight_torchbench.py` for automated decision text.

### 18.5 Multi-kernel forward suppression (2026-06-25)

CNN/transformer **forward lines** (`y = model(x)`) launch **hundreds of distinct kernels** per iteration. PM sampling sees a **merged GPU window** — not one replayable kernel.

**Implemented in `scalene_statistics.py`:**

| Signal | GEMM hot line | Multi-kernel forward |
|--------|---------------|----------------------|
| PM byte estimate (`n_gpu_dram_bytes_estimated`) | ✓ when `SCALENE_GPU_GEMM_SIZE` + ≤2 kernel names | **Suppressed** (was bogus ~8 GB “per replay”) |
| PM active DRAM BW% export | ✓ (~13% elapsed/bytes-time on GEMM) | **Suppressed** when only active counter (was ~58%) |
| `estimated_roofline` AI | Rare on GEMM (prefer `sass_static`) | **Suppressed** |
| `inst_instruction_proxy` AI | N/A | **Suppressed** |
| Range measured bytes | Per-replay GEMM traffic | **Line aggregate** (many replays/kernels — not Nsight-comparable) |
| Range bytes/time BW% | Matches Nsight on GEMM | Low % on forwards (expected) |

**Detection:** `line_is_multi_kernel_forward()` — many unique kernel names, kernel count ≫ bench iters, or range replay count &gt; 10 with heterogeneous launches.

**Programmer rule:** On forwards, optimize using **GPU ms** and **PM vs range ms agreement**. Use **`--gpu-pm-precise=hot`** for byte trends on the hot line only; use **`ncu` on top 1–3 kernels by time** for SOL mem/cmp — not hot-line totals.

---

## 19. Phase 3 — Range (expert roofline) workloads

Phase 3 validates **optional** range profiling: exact counters and bound labels on **target lines only**, with line attribution checks on synthetic GEMM and TorchBench models.

| Script | Purpose |
|--------|---------|
| `test/phase3_range_torchbench_profile.ps1` | Multipass discovery + `--gpu-pm-precise=hot` per workload |
| `test/summarize_phase3_range_torchbench.py` | Attribution, `gpu_counter_precision=exact`, grade summary |

```powershell
.\test\phase3_range_torchbench_profile.ps1
.\test\phase3_range_torchbench_profile.ps1 -Quick   # gemm, resnet50, mobilenet
```

**Overhead:** Range is **not** subject to the ~20% PM sampling budget — it replays kernels on targeted lines. Default `--gpu` / multipass remains the low-overhead tier.

**Tensor cores:** Range pass 4 and multipass PM slot 2 collect `sm__pipe_tensor_cycles_active`. **`n_gpu_tensor_core_pct`** is exported separately from **FLOP%** (SM throughput). When TC% is low while SM% is high, **`n_gpu_tensor_core_underutilized`** is set and the GUI/LLM insights suggest FP16/BF16/WMMA paths.

---

## 20. Hybrid static/dynamic AI (Ada consumer)

**Status:** **P0 + P1 implemented and validated** (`scalene_gpu_sass_flops.py`, `sass_static`, PM byte estimation on GEMM, forward suppression). **P2** stall-bound fallback and cubin/`nvdisasm` hook **planned**.

**Problem (validated Phase 3, RTX 4070 SUPER):** `sass_thread_inst_executed_op_*` and often `sm__throughput…` do not schedule or read zero via PM sampling and range replay on Ada consumer (WDDM). `inst_executed/byte` is **not** FLOP/byte. Fast range completes in ~1–2× wall but **bound stays blank** without optional `SCALENE_CUPTI_RANGE_WAIT_FOR_BOUND=1` (slow).

**Design goal:** PM sampling tier (~20% overhead) gets **directional AI + mem/cmp bound** without full kernel replay. Range stays optional expert tier.

### Component 1 — Static FLOPs (SASS / cubin)

On first sight of a kernel (CUPTI demangled name + cubin/module hash):

1. Obtain cubin (CUPTI module callback or `cuobjdump` / `nvdisasm` on cached binary).
2. Parse SASS; weight ops: FFMA→2, FADD/FMUL→1, HFMA2→4, HMMA/IMMA→per-arch table.
3. Multiply by launch geometry (grid × block) → **static FLOPs upper bound** (assumes no divergence).
4. Cache in-process keyed by `(device, cubin_hash, kernel_name)`.

**New code:** `scalene/scalene_gpu_sass_flops.py` (shipped). Optional native cubin hook in `scalene_cupti_backend.cpp` remains **P2**.

### Component 2 — Dynamic bytes (PM / range, not Activity today)

**Correction:** CUPTI **Activity API currently records timing only** — not `dram__bytes`. Bytes come from PM overlap or range replay (`dram__bytes.sum` on target lines). On Ada, bytes often schedule in **range** and sometimes in **multipass** pass rotation.

Per line:

```text
AI_static = sum(static_flops(kernel_i)) / sum(dram_bytes(kernel_i))
```

Aggregate static FLOPs and measured bytes from all kernels attributed to the Python line (weighted by kernel duration or byte sum).

**New `n_gpu_ai_source` values:**

| Tag | Meaning |
|-----|---------|
| `sass_static` | Static FLOPs ÷ measured or PM-estimated bytes (**GEMM validated**) |
| `stall_classification` | *(P2 planned)* Bound from stall counters; AI may be absent |
| (existing) `counters`, `inst_instruction_proxy`, `estimated_roofline` | See §2.5; proxies suppressed on multi-kernel forwards |

### Component 3 — Stall-based bound fallback

When SASS parse fails (PTX-only, missing cubin, JIT without cache):

Probe multipass PM for (Ada-schedulable):

- `smsp__warp_cycles_per_issue_stall_long_scoreboard` → memory pressure
- `smsp__warp_cycles_per_issue_stall_math_pipe_throttle` → compute pressure

(Also evaluate existing `short_scoreboard` / barrier stall slots in `kMetricSlots[]`.)

Classify **memory** vs **compute** by dominant stall family; label `gpu_bottleneck` with metadata `bound_method=stall` in JSON (GUI: “stall-based”).

### Output contract (honest UI)

Report per line:

1. **AI value** (if any) + **source tag** + **confidence** (`high` = sass_static + bytes; `low` = stall-only).
2. **bound** — only when confidence ≥ threshold; never from `estimated_roofline` or `inst_proxy` alone.
3. Tooltips: “upper-bound FLOPs (no divergence)”, “DRAM bytes not L2-resident traffic”.

### Implementation phases

| Phase | Work | Overhead |
|-------|------|----------|
| **P0** | Activity: capture kernel name + grid/block in drain tuple | negligible |
| **P1** | SASS FLOP cache + line aggregation with existing `dram__bytes` from PM/range | PM unchanged |
| **P2** | Stall-counter multipass pass + bound fallback | +1 PM pass |
| **P3** | Validation vs ncu on GEMM + one conv kernel; Phase 3 `--RequireBound` optional | test only |

Range replay remains for users who want **measured** bytes on one hot line without static parse across all kernels.

---

## Appendix A: File inventory (maintained)

**Convention:** add or update a row here whenever you touch a file for the CUPTI GPU extension. One line per file — purpose only, not API detail. Use this for cleanup passes and onboarding.

### Native extensions and build

| File | One-liner |
|------|-----------|
| `scalene/scalene_cupti_backend.cpp` | CUPTI Activity API: kernel/sync callbacks, event queue, drain, mode dispatch to PM or range |
| `scalene/scalene_cupti_pm_sampling.cpp` | PM Sampling session: start/stop/flush, multipass rotation, metric discovery/probes, canonical name mapping |
| `scalene/scalene_cupti_pm_sampling.hpp` | C++ declarations for PM Sampling (`MetricSlot`, multipass state, Python bindings) |
| `scalene/scalene_cupti_range.cpp` | Range Profiler (AutoRange): per-sync pass rotation, exact counter attach on target lines |
| `scalene/scalene_cupti_range.hpp` | C++ declarations for range profiling targets and session lifecycle |
| `setup.py` | Builds `scalene_cupti_backend`, `scalene_cupti_pm_sampling`, and `scalene_cupti_range` when CUDA is present |

### Python core

| File | One-liner |
|------|-----------|
| `scalene/scalene_cupti.py` | Python façade over native backend; safe no-op when CUPTI unavailable |
| `scalene/scalene_cupti_metrics.py` | PM metric slot aliases and `file:line` parsing for `--gpu-pm-precise` |
| `scalene/scalene_gpu_pm_precise.py` | Resolves `auto` (subprocess multipass discovery) and `hot` (lines from profile JSON) |
| `scalene/scalene_profiler.py` | Profiler lifecycle: CUPTI init, mode flags, range targets, finalize, peak metrics |
| `scalene/scalene_statistics.py` | `GPUStatistics`: kernel records, hybrid AI, GEMM-only PM byte estimate, forward suppression, roofline guards |
| `scalene/scalene_gpu_sass_flops.py` | Hybrid static/dynamic AI: GEMM static FLOPs, SASS weights, `sass_static` helper |
| `scalene/scalene_gpu_bottleneck.py` | Bottleneck labels, validation grades, CLI/GUI display helpers, AI precision markers (†/~) |
| `scalene/scalene_json.py` | Exports CUPTI fields (`cupti_gpu`, `gpu_pm_mode`, line counters, AI source) to profile JSON |
| `scalene/scalene_output.py` | Terminal table columns for GPU ms, BW%, FLOP%, AI, bound |
| `scalene/scalene_arguments.py` | Default values for `--gpu-pm-*` and `--gpu-pm-precise*` CLI options |
| `scalene/scalene_parseargs.py` | Argparse definitions and mutual-exclusion rules for GPU PM tiers |
| `scalene/scalene_nvidia_gpu.py` | NVML device stats and peak DRAM/FP32 (incl. Windows `memory_bus_width` fallback) |
| `scalene/scalene_library_registry.py` | Disables competing framework GPU profilers when Scalene CUPTI owns the session |
| `scalene/scalene_torch.py` | Torch profiler integration; respects CUPTI ownership flag |

### GUI (TypeScript)

| File | One-liner |
|------|-----------|
| `scalene/scalene-gui/cupti-display.ts` | CUPTI column formatting, PM missing `*`, AI tooltips († exact, ~ estimated), exact-row helper |
| `scalene/scalene-gui/scalene-gui.ts` | Wires CUPTI display into table rows and optimization insights |
| `scalene/scalene-gui/optimizations.ts` | AI optimization prompts include GPU counter precision context |
| `scalene/scalene-gui/scalene-gui-bundle.js` | Generated esbuild bundle (rebuild after TS changes) |

### Unit and integration tests (`tests/`)

| File | One-liner |
|------|-----------|
| `tests/test_scalene_cupti.py` | Python wrapper, kernel tuple parsing, availability guards |
| `tests/test_cupti_backend_gpu.py` | Native backend smoke tests (skip without GPU/CUDA build) |
| `tests/test_scalene_cupti_metrics.py` | Metric slot aliases and `--gpu-pm-precise` string parsing |
| `tests/test_scalene_gpu_pm_precise.py` | `auto`/`hot` resolution, hottest-line selection from JSON |
| `tests/test_scalene_gpu_bottleneck.py` | Bottleneck classification and `gpu_pm_mode` resolution |
| `tests/test_scalene_json_cupti.py` | JSON export of CUPTI line fields and mode metadata |
| `tests/test_cupti_validation_grades.py` | A/B/C/F grade rubric for validation matrix |
| `tests/test_cupti_overhead_ci.py` | CI-friendly overhead ratio checks (optional GPU job) |
| `tests/test_library_registry_cupti.py` | Framework profilers stay off when CUPTI is active |
| `tests/test_scalene_gpu_sass_flops.py` | Hybrid AI, PM byte estimation, forward suppression unit tests |
| `tests/test_compare_three_tiers.py` | Three-tier compare helpers (no GPU) |
| `tests/test_torch_profiler.py` | Torch profiler defers to Scalene CUPTI when configured |

### Bench, validation, and E2E scripts (`test/`)

| File | One-liner |
|------|-----------|
| `test/cupti_bench.py` | Primary reference GEMM workload; line **37** = hot kernel, **38** = sync |
| `test/cupti_smoke.py` | Minimal CUDA loop for quick CUPTI kernel attribution checks |
| `test/cupti_pm_diag.py` | Standalone PM Sampling drain diagnostic (no full Scalene run) |
| `test/cupti_profile_path_diag.py` | Simulates profiler flush/drain/finalize path for attribution debugging |
| `test/cupti_overhead_harness.py` | Compares bare vs `--gpu` wall time over N iterations |
| `test/cupti_validation_grades.py` | Grade computation shared by matrix and pytest |
| `test/cupti_validation_matrix.py` | Runs/validates workload matrix with `--strict` / `--min-grade` |
| `test/cupti_workloads/compute_bound.py` | Compute-heavy validation case (chained elementwise ops) |
| `test/cupti_workloads/sync_heavy.py` | Sync-bound validation case (many small kernels + barriers) |
| `test/cupti_workloads/launch_overhead.py` | Launch-overhead validation case (many tiny kernels) |
| `test/compare_three_tiers.ps1` | Three-tier E2E: multipass + range + ncu + compare table |
| `test/compare_three_tiers.py` | Load artifacts; print per-workload and matrix summary |
| `test/three_tier_workloads.py` | Workload specs for three-tier harness |
| `test/compare_nsight_range.ps1` | GEMM-only range vs Nsight validation |
| `test/compare_nsight_tiers.py` | PM vs range summary for GEMM |
| `test/e2e_cupti.ps1` | Windows admin E2E script (build, pytest subset, bench tiers, range grade A) |
| `test/e2e_cupti.sh` | Linux/macOS E2E script (same steps as `.ps1`; PM may need root/CAP) |
| `test/e2e_validate_profile.py` | Prints CUPTI fields from a saved JSON profile for E2E assertions |

### Docs and CI

| File | One-liner |
|------|-----------|
| `CUPTI-GPU-Development.md` | This handoff doc: architecture, tiers, validation, file inventory |
| `docs/gpu-profiling.md` | User-facing GPU profiling guide (quick start, Windows admin, tier examples) |
| `.github/workflows/gpu-cupti.yml` | Optional Windows GPU workflow (workflow_dispatch + CUPTI path filters) |
| `README.md` | Top-level pointer to GPU profiling and CUPTI requirements |
| `CLAUDE.md` | Agent dev guide; links GPU profiling concepts and test commands |

---

*Last updated: 2026-06-25 — Hybrid `sass_static` + GEMM PM bytes validated (three-tier); forward multi-kernel suppression; P2 stall-bound + cubin hook still planned.*
