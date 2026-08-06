# Edge-case + full workload validation (Windows admin PowerShell).
# Runs the complete CUPTI validation matrix including launch/sync edge workloads.
# Run from repo root.

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$OutDir = Join-Path $env:TEMP "scalene-edge-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

function Test-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $p = New-Object Security.Principal.WindowsPrincipal($id)
    return $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

Write-Host "=== Scalene CUPTI edge-case validation ===" -ForegroundColor Cyan
Write-Host "Output: $OutDir"
Write-Host "Admin:  $(Test-Admin)"
Write-Host ""

Write-Host "[1/2] Full validation matrix (7 workloads with --range)..." -ForegroundColor Yellow
python test\cupti_validation_matrix.py --run --range `
    --out-dir $OutDir --strict --min-grade B
if ($LASTEXITCODE -ne 0) { throw "validation matrix failed" }

Write-Host ""
Write-Host "[2/2] Optional Nsight comparison (cupti_bench GEMM)..." -ForegroundColor Yellow
Write-Host "  Skip if ncu is not installed; run manually: .\test\compare_nsight_scalene.ps1"
if (Get-Command ncu -ErrorAction SilentlyContinue) {
    & (Join-Path $PSScriptRoot "compare_nsight_scalene.ps1")
} else {
    Write-Host "  ncu not found - skipped" -ForegroundColor DarkYellow
}

Write-Host ""
Write-Host "=== Done ===" -ForegroundColor Green
Write-Host "Profiles: $OutDir"
