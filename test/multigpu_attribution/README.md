# Multi-GPU / Worker-Thread Line Attribution — Prototypes & Overhead Study

> **Update, 2026-12-07:** The scripts below remain standalone historical
> prototypes. A new opt-in CUPTI integration and fresh single-GPU validation
> are documented in [CUPTI source attribution](../../docs/cupti-source-attribution.md).
> The measurements below are not measurements of that integration.

**Date:** 2026-09-19
**Branch:** `cupti-4060-validation` (worktree)
**Hardware:** NVIDIA GeForce RTX 4060 **Laptop** GPU (Ada, AD107), CC 8.9, 8 GB, driver 591.66, Windows 11, WDDM.
**Toolchain:** PyTorch **2.11.0+cu130**, torchvision, conda env `ml-torch` (Python 3.11), CUDA 13.3.

> **STATUS — READ FIRST.** Everything in this directory is a **standalone research prototype**.
> It is **not integrated into Scalene**, **not wired to the CLI or web UI**, and it does **not**
> import the profiler. These scripts run as `python <file>.py` and demonstrate/measure a *proposed*
> attribution layer for the unshipped multi-GPU work described in the design doc. The shipped,
> UI-wired GPU profiling is the CUPTI **sampling** backend (kernel-ms + PM roofline); see
> [`../../GPU-PROFILING-4060-RESULTS.md`](../../GPU-PROFILING-4060-RESULTS.md),
> [`../../CUPTI-GPU-Development.md`](../../CUPTI-GPU-Development.md), and
> [`../../GPU-PROFILING-HANDOFF.md`](../../GPU-PROFILING-HANDOFF.md).

---

## 1. TL;DR

- **The problem is real and measurable.** On a fwd+bwd where autograd runs backward on its own
  engine thread (and DDP runs replicas on worker threads), naive stack-walking attributes only
  **5 of 16** ops to a source line — it misses every op that executes off the launching thread.
- **The prototype recovers full attribution.** Capturing the source line on the launching thread
  and propagating it across the thread boundary via `grad_fn` prehooks recovers **16/16** ops and,
  in the two-branch case, correctly separates interleaved backward ops back to their **distinct**
  originating forward lines with **0 misses**.
- **Memory is solved; latency is the catch.** A bounded per-line design is flat (**+1 KB/iter**),
  but per-op Python interception costs **+36–50%** wall time — above Scalene's always-on budget.
  **Conclusion: this belongs as an opt-in mode, not the default path.** (§4, §5)
- **Not done:** integration into `scalene/`, real multi-GPU/NCCL DDP, CUDA-graph capture. (§7)

---

## 2. The problem — attribution breaks off the main thread

`01_worker_thread_problem.py` runs two cases and compares two attribution strategies per aten op:
*naive* (walk the Python stack at dispatch time) vs *stamp* (line captured on the launching thread).

Fresh run (this machine):

| Strategy | Ops attributed to a user line | Notes |
|---|---|---|
| NAIVE (stack-walk at dispatch) | **5 / 16** | works only for ops still on the launching thread |
| STAMP (capture on launching thread) | **16 / 16** | survives the thread hop |

**11 of 16 ops executed off the main thread** — backward ops on autograd's engine thread
(`Dummy-1`) and forward+backward ops on a DDP-style worker (`ddp-worker-0`). Those 11 are exactly
where naive attribution returns `<MISS>`: the Python frames that launched the work are gone (async)
or live on a different thread (worker), so a stack walk at dispatch time sees only framework code.

This is the core finding of the multi-GPU design doc, reproduced on one GPU by recreating the
thread structure DDP creates.

---

## 3. The mechanism — a three-tier attribution ladder

The key correction (learned the hard way, see §6) is that **`grad_fn` is not attached to outputs
at the `TorchDispatchMode` layer** — dispatch runs *below* autograd. So the prototype uses **two**
interception layers plus a fallback breadcrumb:

1. **`TorchFunctionMode` (above autograd)** — outputs have a `grad_fn` here. Tag each newly-created
   `grad_fn` with the current source line and register a **prehook** on it. When the autograd engine
   later runs that node's backward *on its engine thread*, the prehook stamps a thread-local line
   just before the node's backward ops dispatch.
2. **`TorchDispatchMode` (below autograd)** — sees every aten op (forward and backward) and does the
   actual attribution using the ladder below.
3. **Section context** — a main-thread breadcrumb (`_section["line"]`) as a last-resort fallback for
   ops that predate any tagging.

**Attribution ladder (per op):** `op-stamp` (same-thread frame walk) → `grad_fn-prop` (thread-local
set by the node prehook) → `section-ctx` (breadcrumb) → `MISS`.

Fresh run of `03_gradfn_propagation.py` (two forward branches: `mm` @ line 91, `mm` @ line 92,
combine @ line 93; then `.backward()`; repeated on a DDP worker thread):

| Result | Value |
|---|---|
| Ops attributed by `op-stamp` (same thread) | 18 |
| Ops attributed by `grad_fn-prop` (cross-thread backward) | 22 |
| **Unattributed (MISS)** | **0** |
| Distinct forward lines recovered for BACKWARD ops | **`:91`, `:92`, `:93`** |
| Prehooks registered on grad_fns | 8 |

The important part is the last row: two backward chains that **interleave on a single autograd
engine thread** are each traced back to the *specific* forward line that created their node — line 91
vs line 92 — not collapsed to one `backward()` call site. `02_correlation_id_fix.py` shows the
simpler intermediate step (a correlation-id / launching-thread stamp) in isolation.

---

## 4. Latency overhead

`overhead_bench.py` — ResNet-18 fwd+bwd, batch 16 (~266 aten ops/iter), 20 timed iters after warmup.

Fresh run (baseline **34.73 ms/iter**):

| Configuration | ms/iter | Overhead | Verdict vs. Scalene's ~10–25% budget |
|---|---|---|---|
| baseline (no interception) | 34.73 | — | — |
| dispatch (count only) | 47.37 | **+36%** | already over |
| dispatch + `inspect.stack()` | 1012.68 | **+2816%** | catastrophic — never use |
| dispatch + fast `sys._getframe` walk | 51.37 | **+48%** | over for always-on |
| dual mode + `grad_fn` prehooks | 52.02 | **+50%** | over for always-on |

Notes:
- `inspect.stack()` reads source and builds a full `FrameInfo` list *per op* → ~27× slowdown. The
  production-style `sys._getframe` walk (lazy, early-exit) is ~20× cheaper and is what the prototype
  uses. This is the single most important overhead lesson.
- These are **laptop-4060** numbers and vary run-to-run with clocks/thermals (earlier runs measured
  +31–37%); the qualitative conclusion is stable: **per-op Python interception is tens of percent**,
  which exceeds the budget of Scalene's signal-sampling design for an always-on path.

---

## 5. Host memory overhead

`memory_bench.py` — ResNet-18 fwd+bwd, 80 iters, host RSS. Compares a **naive** implementation
(unbounded op log + a growing `id(grad_fn)` "seen" set) against a **bounded** one (fold into a
per-source-line dict; no seen set — GC frees prehooks with the graph).

Fresh run:

| Configuration | Growth | Per-iter |
|---|---|---|
| baseline (no interception) | +0.0 MB | **+0 KB/iter** |
| NAIVE (growing log + seen set) | +4.2 MB | **+53 KB/iter (leak)** |
| BOUNDED (per-line agg, no seen) | +0.1 MB | **+1 KB/iter (flat)** |

The naive version accumulated 22,610 log entries and a 461-entry id-set over the run; the bounded
version held **1** aggregate key. **Memory is a solved problem** — the design must aggregate into a
fixed per-line structure and must not retain `grad_fn` ids (they'd pin freed graphs and grow forever).

---

## 6. Hardships (symptom → cause → fix)

| Symptom | Cause | Fix |
|---|---|---|
| Backward ops all `MISS` in v1 | `TorchDispatchMode` runs **below** autograd; `out.grad_fn is None` there, so no prehooks were registered | Tag + prehook at the **`TorchFunctionMode`** layer (above autograd); log ops at the dispatch layer (dual mode) |
| ~27× slowdown with attribution on | `inspect.stack()` reads source for every frame, every op | Lazy `sys._getframe(n)` walk with early exit on the first user frame |
| Host RSS climbing ~53 KB/iter | Unbounded op log + `id(grad_fn)` seen-set never released | Aggregate into a per-line dict; drop the seen-set (let GC free prehooks with the graph) |
| cuBLAS "no current CUDA context" warning on worker thread | New Python thread has no CUDA context bound yet | Benign for the PoC (PyTorch sets the primary context lazily); real DDP binds a device per worker |

---

## 7. Integration status — what is and isn't done

**Done (here):** the mechanism is proven and the two overhead axes are quantified on real hardware.

**Not done (the gap to production):**
- ◻ **No integration into `scalene/`.** These are standalone scripts; nothing here is imported by the
  profiler, exposed as a flag, or rendered in the CLI/web UI. Wiring would mean a new opt-in mode
  (e.g. `--gpu-attribution`) that folds op→line data into `ScaleneStatistics` and a new UI column.
- ◻ **Single GPU only.** Multi-GPU is emulated by reproducing DDP's thread structure on one 4060.
  Real multi-device / NCCL DDP is untested.
- ◻ **CUDA graphs not handled.** A captured/replayed graph collapses all kernels to one replay call
  site; the doc notes this as a known limitation to flag, not silently mis-attribute.
- ◻ **Prehook coverage** is validated on these small graphs (0 MISS); large models with detached
  subgraphs or custom autograd `Function`s need broader testing before any production claim.

**Bottom line for a reviewer:** this validates the *approach* and honestly bounds its *cost*. It is a
prototype that de-risks the hardest part of the design (cross-thread attribution), not a shipped
feature.

---

## 8. How to reproduce (this machine)

All runs use the `ml-torch` python with the CUDA 13.3 env
(`KMP_DUPLICATE_LIB_OK=TRUE`, `CUDA_PATH` → `v13.3`):

```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
$env:CUDA_PATH="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3"
$py = "C:\Envs\ml-torch\python.exe"

& $py test\multigpu_attribution\01_worker_thread_problem.py   # the problem: 5/16 vs 16/16
& $py test\multigpu_attribution\02_correlation_id_fix.py      # launching-thread stamp in isolation
& $py test\multigpu_attribution\03_gradfn_propagation.py      # backward attribution, 0 MISS
& $py test\multigpu_attribution\overhead_bench.py             # latency table
& $py test\multigpu_attribution\memory_bench.py               # memory table
```

## 9. File index

| File | What it demonstrates |
|---|---|
| `01_worker_thread_problem.py` | Naive stack-walk vs launching-thread stamp; quantifies the off-thread miss rate |
| `02_correlation_id_fix.py` | Correlation-id / launching-thread capture as the first fix step |
| `03_gradfn_propagation.py` | Dual-mode (`TorchFunctionMode` + `TorchDispatchMode`) per-branch backward attribution + DDP worker |
| `overhead_bench.py` | Wall-time overhead of each interception strategy vs baseline |
| `memory_bench.py` | Host RSS growth: naive (leak) vs bounded (flat) |
