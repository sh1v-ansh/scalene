# Paired Scalene + Nsight comparison for cupti_bench GEMM (admin PowerShell).
# Run from repo root.

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$OutDir = Join-Path $env:TEMP "scalene-nsight-pair-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Write-Host "=== Scalene + Nsight paired comparison ===" -ForegroundColor Cyan
Write-Host "Output: $OutDir"
Write-Host ""

$scaleneJson = Join-Path $OutDir "scalene-multipass.json"
$ncuRep = Join-Path $OutDir "gemm.ncu-rep"

Write-Host "[1/3] Scalene multipass..." -ForegroundColor Yellow
python -u -m scalene run --gpu --gpu-pm-multipass --no-browser `
    -o $scaleneJson test\cupti_bench.py
if ($LASTEXITCODE -ne 0) { throw "scalene failed" }

Write-Host "[2/3] Nsight (one cutlass GEMM, roofline sections)..." -ForegroundColor Yellow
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

Write-Host "[3/3] Compare..." -ForegroundColor Yellow
python test\compare_nsight_scalene.py `
    --scalene-json $scaleneJson `
    --ncu-rep $ncuRep `
    --hot-line 37 --iters 200

Write-Host ""
Write-Host "=== Done ===" -ForegroundColor Green
Write-Host "Scalene: $scaleneJson"
Write-Host "Nsight:  $ncuRep"
