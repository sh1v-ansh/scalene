# GPU Profiling (CUPTI PM/Range) — Handoff Note

**Date:** 2026-08-07
**Branch:** `cupti-profiling-extension`
**Hardware validated on:** RTX 4070 SUPER (Ada/AD104), Windows 10, WDDM, admin PowerShell, GPU perf counters enabled.

This is a **decision-and-priority handoff**, not a full technical reference. For API-level detail (metric slots, pass plans, C++ structures), read **`CUPTI-GPU-Development.md`** first — this doc assumes you've skimmed it. For user-facing behavior, see `docs/gpu-profiling.md`.

---

## 1. TL;DR for the next developer

- Scalene's **GPU line attribution + kernel-ms** (Activity API) is solid and validated. This is Scalene's actual differentiator vs Nsight (line-level, low-overhead, unified with CPU/memory profiling).
- **PM Sampling roofline metrics (BW%/AI/bound) are only trustworthy on dense single-kernel lines** (e.g. GEMM benchmarks). On CNN/transformer forward passes (hundreds of kernels per line), those same columns are either suppressed or misleading — **this is a scope mismatch, not a counter bug**.
- We just shipped a round of P1 fixes (see §3) that suppress more misleading forward BW% and improve range/multipass counter completeness. **These have not been re-validated on hardware since the fixes** — that's the first thing the next developer should do.
- The bigger unresolved design gap is **§5: no `counter_scope` metadata and no kernel drill-down** — until that exists, any AI/LLM optimization layer built on top of this JSON risks generating confident-but-wrong advice on forward passes.

---

## 2. Current validated state (GEMM reference benchmark)

`test/cupti_bench.py:37` (4096³ FP32 GEMM, 200 iters), three-tier comparison (PM multipass / range `--gpu-pm-precise` / Nsight Compute):

| Metric | PM multipass | Range (exact) | Nsight | Agreement |
|---|---|---|---|---|
| Kernel ms/iter | 5.79 | 6.25 | 5.48 | within ~10-15% |
| DRAM BW% | 13.3% | 13.1% (bytes/time) | 14.7% (SOL elapsed) | close |
| AI (FLOP/byte) | 353 (`sass_static`, hybrid bytes) | 334 (`sass_static`) | 347 (naive) | close |
| DRAM bytes/replay | 389 MB (estimated) | 411 MB (measured) | 396 MB | close |
| Bound label | `compute` | `compute` | SM > DRAM | agrees |

**This is the tier that works end-to-end and should be the reference case for regression testing.**

Forward passes (ResNet50, MobileNet) validated for **GPU ms + attribution + range TC%** only — see §4.

Reproduce with:
```powershell
pip install -e .
.\test\compare_three_tiers.ps1 -Quick
python test/compare_three_tiers.py --out-dir <OutDir> --matrix --quick
```

---

## 3. Fixes already made this session (uncommitted-state note: these ARE committed as of `780c2e36`)

| Fix | File(s) | What changed |
|---|---|---|
| Hybrid PM byte estimation on GEMM | `scalene_statistics.py` (`estimate_dram_bytes_from_pm`, `line_hybrid_pm_bytes_eligible`) | When `dram__bytes.sum` doesn't schedule in PM multipass, estimate bytes from BW% × kernel time, gated to GEMM-only lines |
| Forward multi-kernel suppression | `scalene_statistics.py` (`line_is_multi_kernel_forward`) | No PM byte estimate, no roofline AI, **no BW% at all now** (this session's change) on lines detected as CNN/transformer forwards |
| Range BW% fix on forwards | `scalene_statistics.py` (`effective_dram_bw_pct`) | Previously showed misleading bytes/time BW% (e.g. 0.7% on ResNet — real bytes ÷ full-forward time); now suppressed for `line_is_multi_kernel_forward` lines |
| Fixed false-positive forward detection | `scalene_statistics.py` | `kernel_count > max(10.0, bench_iters*ratio)` was flagging GEMM (200 iters, ~1 kernel/iter but >10 total) as a forward; removed the `max(10.0, ...)` floor when `SCALENE_GPU_BENCH_ITERS` is set |
| Range compute-pass early-stop budget | `scalene_cupti_range.cpp` (`range_max_flushes_for_compute`) | Raised from `min_flushes + passes*3` (≥20) to `min_flushes + passes*8` (≥48) — GEMM range runs were reporting "compute pass incomplete after 30 flushes" |
| Range compute-sample counting | `scalene_cupti_range.cpp` | `g_compute_sample_count` now only counts SM elapsed/active (not tensor/occ) so early-stop logic actually waits for the SM pass, not any compute-adjacent pass |
| PM multipass: dedicated tensor-core pass | `scalene_cupti_pm_sampling.cpp` (`build_multipass_plan`) | TC (slot 2) previously shared a rotation pass with SM/occ and often lost; now has its own pass. Multipass banner goes from "5 passes" to "6 passes" |
| Tensor-core underutilization logic | `scalene_statistics.py` (`tensor_core_underutilized`) | Was gated behind `not is_proxy` (never fired on Ada PM where SM is almost always an occupancy proxy). Now fires on forward lines when TC% > 0 and < 15%, independent of proxy status |
| MobileNet Nsight kernel regex | `test/three_tier_workloads.py`, `test/compare_three_tiers.ps1` | `.*(scudnn\|depthwise\|cutlass\|gemm).*` broke on Windows because `ncu`'s subprocess treats `\|` as a shell pipe. Changed to `.*depthwise.*` (no alternation). PS1 now warns if a workload regex still contains `\|` |
| Compare harness: TC display | `test/compare_three_tiers.py` | Added `tc_underutilized` to `TierSnapshot`; new "TC underutilized?" row; matrix summary shows `Rg TC%` / `TC low` columns; reliability table separates PM/Range/Nsight trust per metric |
| Compare harness: Host API note | `test/compare_three_tiers.py` | Prints "Counters: CUPTI Profiler Host API (PM + range); Activity API for kernel timing" per workload, since this came up as a user question |

**Tests:** `tests/test_scalene_gpu_sass_flops.py`, `tests/test_compare_three_tiers.py` — 64 passed, 1 skipped as of last run.

**⚠️ Not yet re-validated on real hardware after these fixes.** The forward-suppression and range-flush-budget changes were only unit-tested with mocked `GPUStatistics` state. **First task for next developer: re-run `.\test\compare_three_tiers.ps1 -Quick` in admin PowerShell and confirm:**
- GEMM range no longer says "compute pass incomplete" (or at least needs fewer retries)
- ResNet/MobileNet PM and Range BW% now show `—` instead of 58.9% / 0.7%
- PM multipass TC% appears on forward lines where it was previously blank
- MobileNet Nsight step succeeds (regex fix)

---

## 4. What's real vs what's a design gap (read before making more "fixes")

### Real bugs (worth fixing directly)
- Range early-stop timing (fixed above, needs re-validation)
- PM multipass tensor-core pass starvation (fixed above, needs re-validation)
- Windows shell quoting issues in ncu invocations (fixed above)
- MobileNet PM vs Range kernel-ms disagreement (7.55ms vs 4.04ms in last observed run) — **not yet root-caused**, likely a range replay-window timing issue on fast forwards; see `_range_per_launch_kernel_sec` in `scalene_statistics.py`

### Design gaps (suppression is a stopgap, not the fix)
The fundamental issue: **Scalene attributes GPU counters to a Python source line**, but roofline metrics (BW%, AI, bound) are only meaningful when that line corresponds to **one representative kernel**. A `model(x)` forward line launches hundreds of heterogeneous kernels — no single BW%/AI number describes it honestly. See conversation history for the full writeup; summary:

| Gap | Symptom | Real fix (not done yet) |
|---|---|---|
| No scope metadata | GUI/JSON don't distinguish "this number is per-kernel-exact" from "this number is a blended line aggregate" | Add `n_gpu_counter_scope: "single_kernel" \| "line_aggregate" \| "exact_range_sample"` to JSON export; gate GUI/LLM consumption on it |
| No kernel drill-down | User/LLM sees one row for a 400-kernel forward line with no way to see which kernel dominates | Surface `gpu_kernel_launches` (already collected in `GPUStatistics`) as a top-k-by-time table in GUI + JSON for hot forward lines |
| Range on forwards profiles "some" kernels, not "the" kernel | `--gpu-pm-precise=hot_line` on a forward samples a subset of the 400+ launches; bytes/BW numbers are partial-samples-over-full-time, structurally tiny | Target range profiling at specific kernel **names** on a line, not the whole line; or make this limitation explicit in output |
| Bound heuristic starves without elapsed SM+DRAM pair | Forward lines usually get blank `gpu_bottleneck` | P2 stall-counter multipass pass (see `CUPTI-GPU-Development.md` §12 "P2") |

**Recommendation: do not chase more forward-line "accuracy" fixes without first adding scope metadata.** Otherwise every fix is another special case in `line_is_multi_kernel_forward()` gating logic, which is already getting complex (false-positive bug fixed this session is a symptom of that).

---

## 5. If an LLM/optimization layer consumes this JSON

Currently `scalene_json.py` exports counters (`n_gpu_dram_bw_pct`, `n_gpu_flops_pct`, `n_gpu_arithmetic_intensity`, `gpu_bottleneck`, `n_gpu_tensor_core_pct`, `n_gpu_tensor_core_underutilized`, `n_gpu_ai_source`, `gpu_counter_precision`) but **does not tag which fields are safe to reason about on forward lines**. Before wiring an AI optimization prompt to these fields:

1. Never let an AI/optimization layer infer "memory-bound" vs "compute-bound" from `n_gpu_dram_bw_pct`/`n_gpu_flops_pct` unless `gpu_counter_precision == "exact"` **and** the line is not a multi-kernel forward (`n_gpu_ai_source` non-empty is a decent proxy today, since it's already suppressed on forwards).
2. `n_gpu_tensor_core_pct` + `n_gpu_tensor_core_underutilized` **are** safe on forward lines (range tier) — this is the one metric that survived scope-mismatch scrutiny and should be a first-class recommendation trigger ("switch to FP16/BF16/TF32").
3. `n_gpu_kernel_time_sec` (GPU ms) is always safe — it's Activity API, not PM/range.
4. Anywhere `gpu_bottleneck == ""`, the AI layer should say "insufficient data for compute/memory verdict; profile this line with `--gpu-pm-precise=file:line` or Nsight" rather than guessing from ms alone.

---

## 6. Prioritized next steps

**P0 — do first**
1. Re-run `.\test\compare_three_tiers.ps1 -Quick` (admin) and confirm the §3 fixes behave as expected on hardware. Update `CUPTI-GPU-Development.md` §2.6/§17.8 status line with the new date and results.
2. Root-cause the MobileNet PM (7.55ms) vs Range (4.04ms) kernel-ms disagreement.

**P1 — scope/trust metadata (unblocks safe AI consumption)**
3. Add `n_gpu_counter_scope` field to `scalene_json.py` export (`single_kernel` / `line_aggregate` / `exact_range_sample`).
4. Surface top-k kernels by time on hot multi-kernel-forward lines (data already exists in `GPUStatistics.gpu_kernel_launches`; needs export + GUI table).
5. If/when an AI optimization prompt path is built against GPU data, gate it per §5 rules.

**P2 — planned, not started (see `CUPTI-GPU-Development.md` §12)**
6. Stall-counter multipass pass → bound fallback (`sync`/`launch`/`mem`/`cmp`) when roofline AI is absent.
7. cubin/`nvdisasm` hook for static FLOP estimation on non-GEMM (conv) kernels — would let hybrid AI work beyond dense GEMM.
8. Linux E2E validation (`test/e2e_cupti.sh`) — everything above has only been validated on Windows/WDDM/Ada.

---

## 7. Key files for orientation

| File | Role |
|---|---|
| `CUPTI-GPU-Development.md` | Full technical reference — metric slots, pass plans, lifecycle, stderr catalog, P0-P2 backlog |
| `docs/gpu-profiling.md` | User-facing docs — trust tiers, forward-pass caveats, CLI examples |
| `scalene/scalene_statistics.py` | `GPUStatistics` — all the `effective_*`, suppression, and hybrid-estimation logic lives here |
| `scalene/scalene_cupti_pm_sampling.cpp` | PM Sampling multipass rotation, metric slots |
| `scalene/scalene_cupti_range.cpp` | Range profiling (`--gpu-pm-precise`), AutoRange pass rotation, early-stop logic |
| `scalene/scalene_gpu_bottleneck.py` | `classify_gpu_bottleneck` heuristic, tensor-core underutilization thresholds |
| `scalene/scalene_gpu_sass_flops.py` | `sass_static` hybrid AI estimation (GEMM-only today) |
| `scalene/scalene_json.py` | JSON export field list — where to add `n_gpu_counter_scope` |
| `test/three_tier_workloads.py` | Workload registry (gemm, resnet50, mobilenet, etc.) for the comparison harness |
| `test/compare_three_tiers.ps1` / `.py` | Three-tier (PM/range/Nsight) validation harness — run this after any counter-path change |
| `tests/test_scalene_gpu_sass_flops.py` | Unit tests for hybrid AI, forward suppression, TC underutilization |

---

## 8. Commands cheat sheet

```powershell
# Rebuild native extension after any .cpp change
pip install -e .

# Fast regression check (no hardware needed)
python -m pytest tests/test_scalene_gpu_sass_flops.py tests/test_compare_three_tiers.py -q

# Full hardware validation (admin PowerShell, GEMM + ResNet50 + MobileNet)
.\test\compare_three_tiers.ps1 -Quick

# Single workload, custom iters
.\test\compare_three_tiers.ps1 -Workload gemm -Iters 200

# Re-analyze an existing three-tier output dir without re-running profiles
python test/compare_three_tiers.py --out-dir <dir> --matrix --quick

# Manual single-tier runs
python -m scalene run --gpu --gpu-pm-multipass -o mp.json test\cupti_bench.py
python -m scalene run --gpu --gpu-pm-precise=test/cupti_bench.py:37 -o range.json test\cupti_bench.py
```
