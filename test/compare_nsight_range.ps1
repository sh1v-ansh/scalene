# Paired Scalene range + Nsight comparison for cupti_bench GEMM (admin PowerShell).
# Run from repo root.

param(
    [int]$Iters = 200,
    [int]$HotLine = 37
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$OutDir = Join-Path $env:TEMP "scalene-nsight-range-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Write-Host "=== Scalene range + Nsight paired comparison ===" -ForegroundColor Cyan
Write-Host "Output: $OutDir"
Write-Host ""

$mpJson = Join-Path $OutDir "multipass.json"
$rangeJson = Join-Path $OutDir "range-gemm.json"
$ncuRep = Join-Path $OutDir "gemm.ncu-rep"

$env:SCALENE_GPU_GEMM_SIZE = "4096"
$env:SCALENE_GPU_BENCH_ITERS = "$Iters"
# Default range waits for compute/tensor pass; set to 1 for legacy bytes-only fast path.
Remove-Item Env:SCALENE_CUPTI_RANGE_FAST -ErrorAction SilentlyContinue

Write-Host "[1/4] Scalene multipass (discover hot line)..." -ForegroundColor Yellow
python -u -m scalene run --gpu --gpu-pm-multipass --no-browser `
    -o $mpJson test\cupti_bench.py
if ($LASTEXITCODE -ne 0) { throw "scalene multipass failed" }

Write-Host "[2/4] Scalene range on hot line $HotLine..." -ForegroundColor Yellow
$benchPath = (Resolve-Path "test\cupti_bench.py").Path
python -u -m scalene run --gpu --gpu-pm-precise="${benchPath}:${HotLine}" `
    --no-browser -o $rangeJson test\cupti_bench.py
if ($LASTEXITCODE -ne 0) { throw "scalene range failed" }

Write-Host "[3/4] Nsight (one cutlass GEMM)..." -ForegroundColor Yellow
$env:SCALENE_CUPTI_SKIP_WARMUP = "1"
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    ncu --section SpeedOfLight --section SpeedOfLight_RooflineChart `
        --section MemoryWorkloadAnalysis_Tables --section Occupancy `
        --launch-count 1 --kernel-name-base demangled `
        --kernel-name 'regex:.*gemm.*' `
        --export $ncuRep `
        python test\cupti_bench.py
    if ($LASTEXITCODE -ne 0) { throw "ncu failed (exit $LASTEXITCODE)" }
} finally {
    $ErrorActionPreference = $prevEap
    Remove-Item Env:SCALENE_CUPTI_SKIP_WARMUP -ErrorAction SilentlyContinue
}

Write-Host "[4/5] Compare range vs Nsight..." -ForegroundColor Yellow
python test\compare_nsight_range.py `
    --scalene-json $rangeJson `
    --ncu-rep $ncuRep `
    --hot-line $HotLine --iters $Iters

Write-Host ""
Write-Host "[5/5] PM vs range tier summary..." -ForegroundColor Yellow
python test\compare_nsight_tiers.py `
    --multipass-json $mpJson `
    --range-json $rangeJson `
    --ncu-rep $ncuRep `
    --hot-line $HotLine --iters $Iters

Write-Host ""
Write-Host "=== Done ===" -ForegroundColor Green
Write-Host "PM JSON:    $mpJson"
Write-Host "Range JSON: $rangeJson"
Write-Host "Nsight:     $ncuRep"
