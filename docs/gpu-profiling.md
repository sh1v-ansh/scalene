# GPU profiling with Scalene

For the experimental `--gpu-attribution torch` integration, its measured
overhead and validation limits, see [CUPTI source attribution](cupti-source-attribution.md).

Scalene profiles NVIDIA GPUs at **Python line granularity**: which lines launch kernels, how long they run, and (when hardware counters are available) whether the GPU is memory- or compute-bound.

This is aimed at Python users (ML, simulation, rendering) who want actionable hints tied to source code—not a replacement for Nsight.

## Quick start

```bash
scalene run --gpu your_script.py
scalene view
```

Requirements:

- NVIDIA GPU with compute capability **7.0+** (Volta or newer) for PM counters; **3.5+** for kernel timing only
- CUDA toolkit present when you **build** Scalene (`pip install -e .`)
- PyTorch, TensorFlow, or other CUDA workloads you want to profile

On macOS, `--gpu` uses Apple GPU memory stats only; fine-grained CUPTI profiling is NVIDIA-only.

## What you get

| Column | Source | Needs PM? |
|--------|--------|-----------|
| **GPU %** | NVML + CUPTI kernel time | No |
| **GPU ms** | CUPTI Activity API (per-line kernel time) | No |
| **BW%** | PM Sampling (DRAM bandwidth % of peak) | Yes |
| **FLOP%** | PM Sampling (SM/compute throughput % of peak) | Yes |
| **AI** | PM bytes + ops, or hybrid static FLOPs ÷ bytes on GEMM | Partial |
| **bound** | Heuristic (sync, launch, memory, compute, …) | Partial |

If a line has GPU kernel time but a PM column shows **`*`**, kernels ran but that counter was not collected (see below).

**Multi-kernel forward lines** (e.g. `y = model(x)` on ResNet): Scalene **suppresses misleading PM bytes, active-only BW%, and roofline AI**. Trust **GPU ms + line attribution**; see [Forward models (CNN / transformers)](#forward-models-cnn--transformers).

## Windows: admin and PM counters

On Windows, **kernel time (GPU ms) works without admin**. Hardware PM counters (BW%, FLOP%, AI) need elevated privileges:

1. Open **PowerShell as Administrator**, or
2. NVIDIA Control Panel → **Developer** → enable **GPU performance monitoring**

Without PM access you still get line-level kernel time and GPU memory. Use:

```bash
scalene run --gpu --no-gpu-pm your_script.py
```

to skip PM entirely (no privilege warnings, slightly lower overhead).

## Getting meaningful PM data

PM Sampling collects device-wide counter snapshots every ~2 ms of GPU time. For stable numbers:

1. **Warm up** — run one or two iterations before the section you care about.
2. **Steady-state loop** — profile a loop that runs long enough for several PM samples (roughly **≥50–100 ms** of GPU work on hot lines).
3. **Avoid one-shot tiny scripts** — very short runs may show `*` in PM columns even when kernel ms is nonzero. Do not use `--gpu-pm-multipass` on short smoke tests; multipass needs enough GPU work for all passes to rotate.

Example pattern:

```python
for _ in range(3):          # warmup
    model(x)
torch.cuda.synchronize()

for _ in range(20):         # profile this loop
    model(x)
torch.cuda.synchronize()
```

## Counter-limited GPUs (consumer / single-metric)

Many NVIDIA GPUs (not only Ada) expose **one PM metric group per session**. In a single pass you may get **BW%** *or* **FLOP%**, not both. Empty or `*` columns are expected—not a bug.

Use **`--gpu-pm-multipass`** to rotate metrics in one profile and populate BW%, FLOP%, and on **dense GEMM lines** hybrid **`sass_static` AI**. Accuracy depends on the workload, hardware, and whether DRAM bytes were measured or estimated; multipass is not an accuracy guarantee.

For example, the recorded [RTX 4060 Laptop validation](../GPU-PROFILING-4060-RESULTS.md) reported GEMM arithmetic intensity of **1621** with PM-estimated bytes, **234** with range-measured bytes, and **203** with Nsight. These are historical results for that configuration, not a fresh benchmark or a general error bound. Check `n_gpu_dram_bytes_estimated` alongside `n_gpu_ai_source`: `sass_static` identifies the FLOP calculation, not the quality of the byte denominator.

Set **`SCALENE_GPU_GEMM_SIZE=N`** when profiling a square GEMM bench so hybrid AI/bytes can use `2N³` static FLOPs (see `test/cupti_bench.py`).

## PM tiers (overview)

| Mode | CLI | Overhead (typical) | Use when |
|------|-----|-------------------|----------|
| **Sampled PM** (default) | `--gpu` | ~15–20% on GPU-bound code | Directional “memory vs compute” hints per line |
| **PM off** | `--gpu --no-gpu-pm` | ~1% extra vs bare | No admin, or you only need kernel ms |
| **Multi-pass** | `--gpu --gpu-pm-multipass` | ~20–25% on reference benches; pass count depends on the metric plan | BW%, FLOP%/occ; **GEMM:** hybrid bytes + `sass_static` AI |
| **Range / precise** | `--gpu-pm-precise=file:line` | **Expert tier** — not capped at ~20%; kernel replay on target line(s) | Exact bytes + ops + elapsed bound on selected lines |
| **Auto precise** | `--gpu-pm-precise=auto` | Discovery + range (~2× program wall time) | Exact **sass/byte** AI on GEMM-like hot lines |
| **Hot from profile** | `--gpu-pm-precise=hot --gpu-pm-precise-from-profile=prev.json` | Range only (recommended after multipass) | Expert roofline on hottest line without re-discovery |

**Default stays PM sampling** (`--gpu` or `--gpu-pm-multipass`) with a design goal of keeping overhead modest. The reference overhead figures above are workload- and hardware-dependent, not upper bounds. The RTX 4060 validation did not rerun the overhead harness. **Range profiling is opt-in** when you need more detailed counters on specific lines and accept higher overhead.

Range mode rotates **DRAM BW (active + elapsed)**, **bytes**, **sass / inst_executed ops**, and **SM / tensor-core / occupancy** passes on the target line only. Tensor-core throughput (`sm__pipe_tensor_cycles_active…`) is collected when the GPU schedules it and feeds **FLOP%** when SM throughput is missing (same as multipass).

### Trust tiers for AI and bounds

| `n_gpu_ai_source` | GUI | Trust for optimization |
|-------------------|-----|------------------------|
| `sass_static` | AI **†** | Static GEMM FLOPs ÷ bytes; check whether those bytes were measured or PM-estimated |
| `counters` | AI **†** | Exact sass op / byte ratio when range collects both (GEMM-like kernels) |
| `estimated_roofline` | AI **~** | Directional on **single-kernel** lines only — **suppressed on multi-kernel forwards** |
| `inst_instruction_proxy` | AI **~** | **Not FLOPs** — suppressed on multi-kernel forwards |
| (empty) | AI **\*** | PM missing or forward line (bytes/BW/AI suppressed) |

| `gpu_bottleneck` | Trust | Notes |
|------------------|-------|-------|
| `sync`, `launch` | **High** | From Activity API + sync/launch heuristics |
| `memory`, `compute` | Heuristic; depends on measurement quality and scope | `sass_static` alone does not establish measured bytes; validate the counters and workload |
| (empty) | **Expected** on Ada multipass forwards | Occupancy FLOP% proxy + no trusted AI — use range or Nsight on one kernel |

**DRAM bytes JSON fields:** `n_gpu_dram_bytes`, `n_gpu_dram_bytes_per_replay`, `n_gpu_dram_bytes_estimated`, `n_gpu_bytes_replay_count`. PM byte estimation runs **only on eligible GEMM bench lines** (not ResNet forwards).

Range mode sets `gpu_counter_precision: "exact"` on **target lines** that received merged range counters (bytes + ops). Grade **A** when `n_gpu_ai_source=counters` (sass FLOP/byte). Grade **B** means exact **bytes** on the target line but AI may be `inst_instruction_proxy` (not FLOP/byte) — **do not use for mem/cmp decisions**.

**Fast range (default):** stops after bytes+inst (~1–2× program wall on the hot loop). **Bound labels** need optional slow mode:

```powershell
$env:SCALENE_CUPTI_RANGE_WAIT_FOR_BOUND = "1"
scalene run --gpu --gpu-pm-precise=hot --gpu-pm-precise-from-profile=mp.json prog.py
```

Each extra flush **replays all kernels** on the target line (very slow on ResNet). Do not set `SCALENE_CUPTI_RANGE_MAX_FLUSHES` high unless `WAIT_FOR_BOUND=1`.

### Why PM sampling AI and mem/cmp bound are imprecise (research notes)

PM sampling is **device-wide periodic snapshots** (~2 ms GPU-time interval), not per-kernel replay. On Ada (RTX 40xx) and most consumer GPUs:

1. **One metric group per pass** — you cannot read DRAM bytes, sass FLOPs, and SM elapsed throughput in a single pass. Multipass rotates passes, but many SM/sass counters **fail to schedule** (`CUPTI_ERROR_NOT_SUPPORTED`).

2. **FLOP% is often an occupancy proxy** — when `sm__throughput…` does not schedule, we fall back to `sm__warps_active…`, which measures warp occupancy, not SOL SM throughput.

3. **AI~ (`estimated_roofline`)** — ridge × (compute%/BW%). **Not used on multi-kernel forward lines.** On GEMM, prefer **`sass_static`** hybrid AI from multipass or range.

4. **Hybrid `sass_static` AI** — `2N³ / bytes` (or SASS-weighted FLOPs) when `SCALENE_GPU_GEMM_SIZE` is set. PM tier estimates bytes from DRAM throughput when `dram__bytes.sum` does not schedule. Those estimates can substantially inflate AI, as in the RTX 4060 result above; use range or Nsight to validate conclusions.

5. **Attribution overlap** — PM samples match kernels by time overlap. Multi-kernel forwards aggregate many launches; PM roofline columns are suppressed.

6. **Windows WDDM** — scheduling and counter availability differ from Linux TCC; peak DRAM needs NVML bus width.

**Research directions to improve PM-tier AI/bound:**

- Schedule **SM elapsed + DRAM elapsed** in the same multipass session (partially implemented; Ada often skips SM elapsed).
- Add **sass op counter** passes that succeed on target kernel types (GEMM vs conv).
- **Kernel-aware sampling** or short range windows without full-program replay.
- Separate **TC vs CUDA-core** throughput when `sm__pipe_tensor_cycles_active` schedules.
- Validate against **ncu** per-kernel on hot lines; use measured AI only when `ai_source=counters`.

**Range tier** uses **kernel replay** on target line(s) — exact bytes, but sass ops often missing on cuDNN conv; `inst_executed/byte` ≠ FLOP/byte for bound.

Launch bound (`launch`) is only applied when most kernels are short **and** total GPU time on the line is below ~50 ms (override: `SCALENE_GPU_LAUNCH_MAX_MS`).

### Accuracy vs Nsight Speed-of-Light

Scalene is a **sampling profiler**; Nsight Compute **replays** one kernel with full counter sets.

**On dense GEMM (`test/cupti_bench.py:37`, validated three-tier 2026-06-25):**

| Metric | PM multipass | Range | Nsight |
|--------|-------------|-------|--------|
| GPU ms / iter | ~5.7 ms | ~6.1 ms | ~5.5 ms |
| DRAM BW% | ~13–14% | ~13% | ~14.7% |
| Bytes / replay | ~391 MB (est.) | ~411 MB | ~397 MB |
| AI | ~351 `sass_static` | ~334 `sass_static` | ~347 naive |

**On multi-kernel forwards:** compare **hot-line GPU ms** only — not bytes, BW%, or AI vs single-kernel Nsight.

Run the full comparison:

```powershell
pip install -e .
.\test\compare_three_tiers.ps1 -Quick
```

Legacy GEMM pair: `.\test\compare_nsight_range.ps1`

For expert roofline on a hot line:

```powershell
python -m scalene run --gpu --gpu-pm-precise=your_script.py:LINE -o precise.json your_script.py
# or paired Nsight check:
.\test\compare_nsight_scalene.ps1
```

See `CUPTI-GPU-Development.md` §2.6 and §17.7 for the full comparison table and test sign-off.

Range mode stops pass rotation early by default once enough bytes+inst samples are collected (`SCALENE_CUPTI_RANGE_EARLY_COMPLETE=1`). Set `SCALENE_CUPTI_RANGE_EARLY_COMPLETE=0` for full rotation (slower, slightly fuller counter sums). FLOP% may show `*` on range lines because early stop skips the occupancy pass.

### Range profiling examples

```powershell
# Explicit line (exact AI, BW%, bytes on that line)
python -m scalene run --gpu --gpu-pm-precise=test/cupti_bench.py:37 -o precise.json test/cupti_bench.py

# Two-pass: multipass discovery, then range on hottest line
python -m scalene run --gpu --gpu-pm-precise=auto -o precise.json test/cupti_bench.py

# Range on top line from an earlier profile
python -m scalene run --gpu --gpu-pm-multipass -o explore.json test/cupti_bench.py
python -m scalene run --gpu --gpu-pm-precise=hot --gpu-pm-precise-from-profile=explore.json -o precise.json test/cupti_bench.py
```

Target lines get `gpu_counter_precision: "exact"` in JSON when sass op counters validate AI. In the GUI:

- AI shows **†** for sass counter AI and **~** for roofline or inst_executed proxy
- Range-target lines with exact sass AI get an **amber row highlight** (left accent + warm background)

Sampled PM is **approximate**: counters are attributed by overlapping kernel windows with PM sample intervals. Treat BW%/FLOP% as directional unless you use range mode. **Function profile** rows aggregate line CUPTI metrics; AI requires device peaks in the rollup (fixed 2026-06-24). See `test/cupti_validation_matrix.py` for automated **A/B/C/F reliability grades**.

See `CUPTI-GPU-Development.md` §2.6, §17.7, and §17.8 for comparison tables and test sign-off.

### Forward models (CNN / transformers)

TorchBench scripts under `test/cupti_torchbench/` (ResNet, MobileNet, ViT, …) launch **hundreds of kernels** per `model(x)` line.

| What to trust | PM multipass | Range on hot line | Nsight (one kernel) |
|---------------|--------------|-------------------|---------------------|
| GPU ms / iter | ✓ | ✓ (compare vs PM) | ✗ (single conv only) |
| Line attribution | ✓ | ✓ | n/a |
| DRAM bytes / AI / BW% | **Suppressed** (misleading) | Line aggregate bytes | Single-kernel SOL |

```powershell
# Three-tier validation (recommended)
.\test\compare_three_tiers.ps1 -Quick

# Profile only
.\test\phase2_torchbench_profile.ps1 -Quick
```

Env vars per workload: `CUPTI_TB_ITERS`, `CUPTI_TB_WARMUP`, `CUPTI_TB_BATCH`. The three-tier script clears `SCALENE_GPU_*` env between workloads.

For mem vs compute on forwards: profile with **`ncu` on the top 1–3 kernels by GPU time**, or `--gpu-pm-precise=hot` for byte **trends** on the hot line — not Nsight parity on totals.

### PyTorch / TorchBench workloads (legacy scripts)

```powershell
.\test\phase2_torchbench_profile.ps1 -Quick
.\test\compare_nsight_torchbench.ps1
python test\compare_nsight_torchbench.py --scalene-json OUT.json --script resnet50_infer.py --hot-line 33
```

On full models, trust **GPU ms + line attribution** first; treat multipass bound/AI as directional. See `CUPTI-GPU-Development.md` §18.

### Phase 3 — range (expert roofline) validation

After a multipass profile, run range on the hottest line and validate attribution + exact counters:

```powershell
.\test\phase3_range_torchbench_profile.ps1 -Quick -Iters 40
python test\summarize_phase3_range_torchbench.py --out-dir $env:TEMP\scalene-phase3-range --quick
```

Or manually:

```powershell
python -m scalene run --gpu --gpu-pm-multipass -o mp.json test/cupti_torchbench/resnet50_infer.py
python -m scalene run --gpu --gpu-pm-precise=hot --gpu-pm-precise-from-profile=mp.json -o range.json test/cupti_torchbench/resnet50_infer.py
```

### Linux validation

On Linux with CUDA and PM privileges (often root or `CAP_SYS_ADMIN`):

```bash
chmod +x test/e2e_cupti.sh
./test/e2e_cupti.sh
```

Windows equivalent: `.\test\e2e_cupti.ps1` (Administrator for full PM columns).

## Interpreting bottlenecks

| Label | Meaning | Typical action | Trust on Ada multipass |
|-------|---------|----------------|------------------------|
| **sync** | Time in `cuda.synchronize()` / sync API | Reduce sync points, batch work | **High** |
| **launch** | Many tiny kernels | Fuse ops, increase batch size | **High** (Activity tier) |
| **mem** | DRAM-bound (high BW%, low FLOP%) | Improve locality, smaller dtypes, fusion | **GEMM only** with trusted AI; blank/suppressed on forwards |
| **cmp** | Compute-bound | Different algorithm, mixed precision, bigger tiles | **GEMM** when `sass_static` + bound agree |
| *(empty)* | Uncertain mem vs compute | Use `--gpu-pm-precise` or Nsight on one kernel | Expected on Ada multipass **forwards** |

## Validation and edge-case testing

Automated reliability grades (**A/B/C/F**) per workload:

```powershell
# Quick (smoke + multipass GEMM)
python test\cupti_validation_matrix.py --run --quick --strict --min-grade B

# Full matrix + range + launch/sync edge workloads (~15–20 min, admin)
python test\cupti_validation_matrix.py --run --range --strict --min-grade B

# Or use the bundled script:
.\test\edge_cases_cupti.ps1
```

Edge workloads in `test/cupti_workloads/`:

| Script | Expected signal |
|--------|-----------------|
| `launch_overhead.py` | `bound=launch` on tiny-kernel line (no PM required) |
| `sync_heavy.py` | `bound=sync` on `torch.cuda.synchronize()` line |
| `compute_bound.py` | Higher FLOP% than mem-bound GEMM |
| `memory_bound.py` | High BW% (manual / matrix-adjacent) |

Full E2E: `.\test\e2e_cupti.ps1` (10 steps, admin).

## PyTorch / TensorFlow

When CUPTI is active, Scalene **disables framework GPU profilers** (Kineto) to avoid conflicts. You keep Scalene’s line-level GPU view; framework-internal CPU attribution may be limited until CPU-only torch profiling is re-enabled.

## Troubleshooting

| Symptom | Likely cause |
|---------|----------------|
| No CUPTI columns | GPU below Volta, or extension not built |
| GPU ms OK, PM columns `*` | No admin, `--no-gpu-pm`, short run, or single-metric GPU |
| `cupti_pm_sampling: false` in JSON | PM did not attach; check stderr for privilege message |
| Multipass incomplete (planned passes not all collected) | Run too short for pass rotation; use a longer benchmark |
| Bound column empty on hot GEMM line | On Ada, use range or check for `sass_static` AI; bound needs trusted AI |
| Bound empty on ResNet forward line | **Expected** — PM bytes/AI suppressed; trust GPU ms |
| PM bytes/AI blank on forward, show on GEMM | Forward suppression (2026-06-25); not a bug |
| ResNet PM BW% was ~58%, now blank | Active-only DRAM on multi-kernel line — intentionally suppressed |
| FLOP% matches Nsight occupancy but not SM throughput | FLOP% is occupancy proxy, not SM elapsed % |
| Process crash on Windows mid-run | Report as bug—mid-run CUPTI flush is disabled on Windows |

Check stderr for `PM Sampling active (...)` when PM started successfully.

## Further reading

- Developer handoff: [`CUPTI-GPU-Development.md`](../CUPTI-GPU-Development.md) (§17.7 accuracy, §17.8 three-tier, §18.5 forward suppression, §20 hybrid AI)
- Three-tier validation: `test/compare_three_tiers.ps1`, `test/compare_three_tiers.py`
- Validation matrix: `test/cupti_validation_matrix.py --run --quick --strict --min-grade B`
- Edge cases: `test/edge_cases_cupti.ps1`
- Nsight comparison (GEMM): `test/compare_nsight_range.ps1`, `test/compare_nsight_scalene.ps1`
- Overhead benchmark: `test/cupti_overhead_harness.py`
- PM sanity check: `test/cupti_pm_diag.py`
