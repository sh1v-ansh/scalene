#!/usr/bin/env bash
# Scalene CUPTI end-to-end validation (Linux / macOS with NVIDIA CUDA).
# Run from repo root. PM counters need root or CAP_SYS_ADMIN on some distros.

set -euo pipefail
export TF_ENABLE_ONEDNN_OPTS=0
cd "$(dirname "$0")/.."

OUT_DIR="${TMPDIR:-/tmp}/scalene-e2e-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT_DIR"
TOTAL_STEPS=10

echo "=== Scalene CUPTI E2E ==="
echo "Output dir: $OUT_DIR"
echo "Root:       $(id -u 2>/dev/null || echo unknown)"
echo ""

run_scalene_logged() {
  python -u -m scalene "$@" 2>&1 | while IFS= read -r line; do
    if [[ "$line" =~ ^Scalene:|^cupti_bench:|multi-pass|PM\ Sampling\ active|Range\ profiling\ active|Range\ exact\ counters\ ready ]]; then
      echo "$line"
    fi
  done
}

echo "[1/$TOTAL_STEPS] pytest (CUPTI tests)..."
python -m pytest tests/test_scalene_cupti.py tests/test_scalene_cupti_metrics.py \
  tests/test_scalene_gpu_bottleneck.py tests/test_scalene_json_cupti.py \
  tests/test_library_registry_cupti.py tests/test_cupti_backend_gpu.py -q

step=2
for spec in \
  "smoke-default run --gpu --no-browser -o $OUT_DIR/smoke-default.json test/cupti_smoke.py" \
  "smoke-no-pm run --gpu --no-gpu-pm --no-browser -o $OUT_DIR/smoke-no-pm.json test/cupti_smoke.py" \
  "bench-default run --gpu --no-browser -o $OUT_DIR/bench-default.json test/cupti_bench.py" \
  "bench-metric-bw run --gpu --gpu-pm-metric dram-bw --no-browser -o $OUT_DIR/bench-metric-bw.json test/cupti_bench.py" \
  "bench-multipass run --gpu --gpu-pm-multipass --no-browser -o $OUT_DIR/bench-multipass.json test/cupti_bench.py" \
  "bench-range run --gpu --gpu-pm-precise=test/cupti_bench.py:37 --no-browser -o $OUT_DIR/bench-range.json test/cupti_bench.py"
do
  set -- $spec
  label=$1
  shift
  json=""
  for arg in "$@"; do
    if [[ "$arg" == *.json ]]; then
      json=$arg
      break
    fi
  done
  echo "[$step/$TOTAL_STEPS] scalene $label..."
  run_scalene_logged "$@"
  python test/e2e_validate_profile.py "$json" "$label"
  step=$((step + 1))
done

echo "[$step/$TOTAL_STEPS] validation matrix (quick)..."
python test/cupti_validation_matrix.py --run --quick --out-dir "$OUT_DIR" --strict --min-grade B
step=$((step + 1))

echo "[$step/$TOTAL_STEPS] validation matrix (range tier)..."
python test/cupti_validation_matrix.py --run --range-only --out-dir "$OUT_DIR" --strict --min-grade A
step=$((step + 1))

echo "[$step/$TOTAL_STEPS] CLI view (bench hot line)..."
python -m scalene view --cli "$OUT_DIR/bench-default.json" 2>&1 | grep -E "line 37|1212|sync|_GPUms" || true

echo ""
echo "=== Done ==="
echo "Profiles: $OUT_DIR"
if [[ "$(id -u 2>/dev/null || echo 1)" -ne 0 ]]; then
  echo ""
  echo "Not root — kernel ms OK; PM counters may be empty (* in CLI)."
  echo "Re-run with sudo if BW/FLOP/AI validation fails on your distro."
fi
