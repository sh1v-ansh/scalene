# CUPTI GPU Profiling — RTX 4060 Validation Results

**Date:** 2026-08-09
**Branch:** `cupti-4060-validation`
**Hardware:** NVIDIA GeForce RTX 4060 **Laptop** GPU (Ada, AD107), compute capability **8.9**, 8 GB, driver 591.66, Windows 11, WDDM.
**Toolchain:** CUDA **13.3** (CUPTI API v130301), PyTorch **2.11.0+cu130** in conda env `ml-torch` (Python 3.11), Nsight Compute **2026.2.1**, MSVC 14.44.
**Counter access:** NVIDIA Control Panel → Developer → *GPU performance counters for all users* enabled ⇒ **PM + Nsight counters work without an admin shell.**

This reproduces the three-tier validation from `GPU-PROFILING-HANDOFF.md` / `docs/gpu-profiling.md` on a smaller Ada laptop part. The reference numbers there were captured on an RTX 4070 SUPER (AD104).

---

## 0. Build note — CUDA version dependency (important)

The extension **does not build against CUDA 12.8**. `scalene_cupti_pm_sampling.cpp` calls two CUPTI Profiler-Host discovery APIs that were added after CUDA 12.8:

```
cuptiProfilerHostGetSinglePassSets          (…GetSinglePassSets_Params)
cuptiProfilerHostGetMetricsInSinglePassSet  (…GetMetricsInSinglePassSet_Params)
```

- CUDA 12.8 CUPTI is `CUPTI_API_VERSION 26` — its `cupti_profiler_host.h` declares 14 host functions but **not** these two ⇒ `error C2065 / C3861: identifier not found`.
- CUDA **13.3** CUPTI (`130301`) declares both ⇒ compiles cleanly.

**Build recipe (into `ml-torch`, against v13.3):**
```bat
call "…\VC\Auxiliary\Build\vcvars64.bat"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3"   REM default was still v12.8
set KMP_DUPLICATE_LIB_OK=TRUE
C:\Envs\ml-torch\python.exe -m pip install -e .
```
At **runtime**, `CUDA_PATH` must also point at v13.3 so the wrapper's `_ensure_cuda_dll_paths()` loads the matching `cupti64_*.dll` (CUPTI DLLs are version-named, so a stale v12.8 on PATH would fail to resolve the v13.3 symbols).

Backend load confirmed: `cupti_version=130301, is_available=True, supports_pm=True`.
PM attach smoke test (`test/cupti_pm_diag.py`): **59/59 kernels received non-empty counters**, no admin. *(The diag script crashes in its own print section — `len()` on an int at line 45 — after the real work succeeds; cosmetic.)*

---

## 1. GEMM three-tier (the reference case)

`test/cupti_bench.py:37` — dense **4096³ FP32** GEMM (`ampere_sgemm_64x64_nn`, SIMT/CUDA-core kernel), 200 iters.
`SCALENE_GPU_GEMM_SIZE=4096 SCALENE_GPU_BENCH_ITERS=200`.

| Metric | PM multipass | Range (exact) | Nsight (SOL) | Verdict |
|---|---|---|---|---|
| Kernel ms / iter | 18.37 | 18.57 | 21.14 | agree (~13%) |
| DRAM BW % | 8.8% | 12.4% | 13.6% | agree |
| SM / compute % | 29.0% (occ proxy) | 63.7% | 74.2% (elapsed) | range≫PM, →Nsight |
| Arithmetic intensity | **1621** `sass_static` | **234** `sass_static` | **203** (naive) | **range→Nsight; PM 8× high** |
| DRAM bytes / replay | 84.8 MB (est.) | 588.5 MB (exact) | 677.7 MB | range→Nsight |
| Tensor-core % | — | — | — | n/a (FP32 SIMT) |
| Bound | compute | compute | SM > DRAM | **agree** |

Device peaks (NVML): **peak DRAM 256 GB/s, peak FP32 11.6 TFLOP/s ⇒ ridge ≈ 45 FLOP/byte.** Measured AI (≈203–234) ≫ ridge ⇒ compute-bound. ✔

### What this shows
- **Tier hierarchy is real and visible.** PM multipass estimates DRAM bytes from `BW%×time` and got **84.8 MB** (≈8× low), inflating AI to **1621**. The range tier measures bytes exactly (**588.5 MB**) → AI **234**, right next to Nsight's **203**. This is the concrete argument for why the opt-in exact tier exists.
- **FLOP% honesty.** PM's 29% is an occupancy proxy (Ada `sm__throughput` doesn't schedule in PM sampling); range recovers real SM throughput (63.7%), close to Nsight's 74.2%.
- **Cross-GPU: lower AI than the 4070 SUPER (234 vs ~334).** The 4060's exact bytes/replay (588 MB) are *higher* than the 4070 SUPER's (~411 MB) for the identical GEMM — consistent with the 4060's **smaller L2 cache** forcing more DRAM re-reads. Arithmetic intensity is a function of the memory hierarchy, not just the FLOP count.
- Verdict (`compute-bound`) agrees across all three tiers.

---

## 2. ResNet-50 forward — multi-kernel suppression

`test/cupti_torchbench/resnet50_infer.py:33` — `y = model(x)`, batch 32, 60 iters, `resnet50(weights=None)`. One Python line launches **hundreds** of heterogeneous kernels (conv/bn/relu/pool/fc).

| Field on line 33 | Value | Note |
|---|---|---|
| `n_gpu_kernel_time_sec` | **4.31 s** | ✔ trustworthy (Activity API) |
| `n_gpu_flops_pct` | 39.2% | directional |
| `n_gpu_tensor_core_pct` | **7.4%** | survives aggregation |
| `n_gpu_tensor_core_underutilized` | **True** | ✔ the "switch to AMP/FP16/TF32" trigger |
| `n_gpu_dram_bw_pct` | **— (suppressed)** | would be a meaningless blend |
| `n_gpu_arithmetic_intensity` / `n_gpu_ai_source` | **— (suppressed)** | ditto |
| `gpu_bottleneck` | **— (blank)** | refuses a false memory/compute verdict |

Contrast **line 35** (`_ = float(y.sum())`, a *single* reduction kernel): it *does* get `dram_bw_pct=100`, `AI=6.9 estimated_roofline`, `bound=sync` — proof the suppression is scoped to genuine multi-kernel forward lines, not blanket.

**Takeaway:** on a forward pass, trust **GPU ms + attribution + tensor-core underutilization**; the roofline columns are deliberately blank. This is the central design judgment of the project — the profiler knows *when a per-line counter is meaningful* and refuses to print it otherwise.

---

## 3. How to reproduce (this machine)

All runs use `ml-torch` python with the CUDA 13.3 env (`tmp/pyrun.bat` sets `CUDA_PATH=v13.3`, `KMP_DUPLICATE_LIB_OK`, ml-torch python):

```powershell
# PM attach sanity
python test\cupti_pm_diag.py

# GEMM: multipass, range (exact), Nsight
$env:SCALENE_GPU_GEMM_SIZE="4096"; $env:SCALENE_GPU_BENCH_ITERS="200"
python -m scalene run --gpu --gpu-pm-multipass            -o gemm-mp.json    test\cupti_bench.py
python -m scalene run --gpu --gpu-pm-precise=test/cupti_bench.py:37 -o gemm-range.json test\cupti_bench.py
ncu --section SpeedOfLight --section MemoryWorkloadAnalysis_Tables --section Occupancy `
    --launch-count 1 --kernel-name "regex:.*gemm.*" --export gemm.ncu-rep python test\cupti_bench.py

# Canonical three-tier table (needs ncu on PATH to read the .ncu-rep)
python test\compare_three_tiers.py --out-dir . --workload gemm --iters 200

# ResNet-50 forward (suppression demo)
$env:CUPTI_TB_ITERS="60"; $env:CUPTI_TB_WARMUP="10"
python -m scalene run --gpu --gpu-pm-multipass -o resnet50-mp.json test\cupti_torchbench\resnet50_infer.py
```

**Gotchas found on this box**
- `CUDA_PATH` still pointed at v12.8 after the v13.3 install — must override for build *and* runtime.
- `ncu`/`ncu-ui` PATH entry pointed at the removed `Nsight Compute 2025.1.0`; the installed one is **2026.2.1** — call `"…\Nsight Compute 2026.2.1\ncu.bat"` by full path or fix PATH.
- base-env `torch` is CPU-only (`2.11.0+cpu`); GPU work must use `ml-torch` (`+cu130`). `KMP_DUPLICATE_LIB_OK=TRUE` is required (Intel OpenMP double-load).

---

## 4. Status vs the handoff checklist

- ✔ Extension builds + loads on Ada AD107 / CUDA 13.3 / Windows.
- ✔ PM counters attach without admin (dev-access enabled).
- ✔ GEMM three-tier reproduced; verdict `compute` agrees across tiers; range AI ≈ Nsight AI.
- ✔ Forward suppression reproduced on ResNet-50 (BW%/AI/bound blank, GPU ms + TC-underutilized survive).
- ◻ Not re-run here: mobilenet/vit forwards, `--gpu-pm-precise=hot` on a forward, overhead harness, Linux E2E.
