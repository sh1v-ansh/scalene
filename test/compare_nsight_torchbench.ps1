# Scalene + optional Nsight on TorchBench workloads (admin PowerShell).
# Default: resnet50_infer.py (Phase 2 integration test).

param(
    [string]$Script = "test\cupti_torchbench\resnet50_infer.py",
    [string]$ScriptBase = "resnet50_infer.py",
    [int]$HotLine = 33,
    [int]$Iters = 40,
    [switch]$SkipNsight
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$OutDir = Join-Path $env:TEMP "scalene-torchbench-pair-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# Save/restore so a short compare run does not leak ITERS into phase2_torchbench_profile.ps1
$prevIters = $env:CUPTI_TB_ITERS
$prevWarmup = $env:CUPTI_TB_WARMUP
$env:CUPTI_TB_ITERS = "$Iters"
$env:CUPTI_TB_WARMUP = "5"
$env:TF_ENABLE_ONEDNN_OPTS = "0"

Write-Host "=== Scalene TorchBench + Nsight ===" -ForegroundColor Cyan
Write-Host "Output: $OutDir"
Write-Host "Script: $Script  hot line: $HotLine  iters: $Iters (need ~40+ for 5 multipass passes)"
Write-Host ""

$scaleneJson = Join-Path $OutDir "scalene-multipass.json"
$ncuRep = Join-Path $OutDir "torchbench.ncu-rep"
$ncuOk = $false

try {
    Write-Host "[1/3] Scalene multipass..." -ForegroundColor Yellow
    python -u -m scalene run --gpu --gpu-pm-multipass --no-browser `
        -o $scaleneJson $Script
    if ($LASTEXITCODE -ne 0) { throw "scalene failed" }

    if (-not $SkipNsight) {
        Write-Host "[2/3] Nsight (one cuDNN conv kernel, SOL sections)..." -ForegroundColor Yellow
        Write-Host "  kernel filter: fprop_implicit_gemm (PyTorch/cuDNN conv on Ada)"
        $env:SCALENE_CUPTI_SKIP_WARMUP = "1"
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        $ncuLog = Join-Path $OutDir "ncu.log"
        try {
            ncu --section SpeedOfLight --section SpeedOfLight_RooflineChart `
                --launch-count 1 --kernel-name-base demangled `
                --kernel-name 'regex:.*fprop_implicit_gemm.*' `
                --export $ncuRep `
                python $Script 2>&1 | Tee-Object -FilePath $ncuLog
            if ($LASTEXITCODE -ne 0) { throw "ncu failed (exit $LASTEXITCODE)" }
            $ncuText = Get-Content -Raw $ncuLog -ErrorAction SilentlyContinue
            if ($ncuText -match "No kernels were profiled") {
                Write-Host "  WARN: ncu matched no kernels; try -SkipNsight or edit kernel regex" -ForegroundColor DarkYellow
            } elseif (Test-Path $ncuRep) {
                $ncuOk = $true
            }
        } finally {
            $ErrorActionPreference = $prevEap
            Remove-Item Env:SCALENE_CUPTI_SKIP_WARMUP -ErrorAction SilentlyContinue
        }
    } else {
        Write-Host "[2/3] Nsight skipped (-SkipNsight)" -ForegroundColor DarkYellow
    }

    Write-Host "[3/3] Analysis + decision guide..." -ForegroundColor Yellow
    $compareArgs = @(
        "test\compare_nsight_torchbench.py",
        "--scalene-json", $scaleneJson,
        "--script", $ScriptBase,
        "--hot-line", "$HotLine",
        "--iters", "$Iters"
    )
    if ($ncuOk) {
        $compareArgs += @("--ncu-rep", $ncuRep)
    }
    python @compareArgs
    if ($LASTEXITCODE -ne 0) { throw "compare failed" }
} finally {
    if ($null -eq $prevIters) {
        Remove-Item Env:CUPTI_TB_ITERS -ErrorAction SilentlyContinue
    } else {
        $env:CUPTI_TB_ITERS = $prevIters
    }
    if ($null -eq $prevWarmup) {
        Remove-Item Env:CUPTI_TB_WARMUP -ErrorAction SilentlyContinue
    } else {
        $env:CUPTI_TB_WARMUP = $prevWarmup
    }
}

Write-Host ""
Write-Host "=== Done ===" -ForegroundColor Green
Write-Host "Scalene: $scaleneJson"
if ($ncuOk) { Write-Host "Nsight:  $ncuRep" }
Write-Host "GUI:     scalene view $scaleneJson"
