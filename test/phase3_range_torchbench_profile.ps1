# Phase 3 — Range (expert roofline) profiling (Windows admin PowerShell).
# Two-pass per workload: multipass discovery, then range on hottest line(s).
# Range mode is opt-in and may exceed the ~20% PM sampling overhead budget.
#
# Output: %TEMP%\scalene-phase3-range\
#
# Usage:
#   .\test\phase3_range_torchbench_profile.ps1
#   .\test\phase3_range_torchbench_profile.ps1 -Quick -Iters 40

param(
    [switch]$Quick,
    [switch]$WaitForBound,
    [string]$OutDir = "",
    [int]$Iters = 40,
    [int]$Warmup = 5
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$env:TF_ENABLE_ONEDNN_OPTS = "0"
$env:PYTHONUNBUFFERED = "1"
Remove-Item Env:SCALENE_CUPTI_RANGE_EARLY_COMPLETE -ErrorAction SilentlyContinue
Remove-Item Env:SCALENE_CUPTI_RANGE_MAX_FLUSHES -ErrorAction SilentlyContinue
Remove-Item Env:SCALENE_CUPTI_RANGE_WAIT_FOR_BOUND -ErrorAction SilentlyContinue
if ($WaitForBound) {
    # Slow: extra kernel replays per sync for elapsed SM:DRAM bound (optional).
    $env:SCALENE_CUPTI_RANGE_WAIT_FOR_BOUND = "1"
    $env:SCALENE_CUPTI_RANGE_MAX_FLUSHES = "16"
    Write-Host "WAIT_FOR_BOUND=1 (slower range pass; elapsed SM:DRAM for bound labels)"
}
$env:CUPTI_TB_ITERS = "$Iters"
$env:CUPTI_TB_WARMUP = "$Warmup"

if (-not $OutDir) {
    $OutDir = Join-Path $env:TEMP "scalene-phase3-range"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Write-Host "=== Scalene Phase 3 range (expert roofline) ===" -ForegroundColor Cyan
Write-Host "Output: $OutDir"
Write-Host "ITERS=$Iters WARMUP=$Warmup"
Write-Host "Tier: multipass discovery -> --gpu-pm-precise=hot (higher overhead than PM sampling)."
Write-Host "Admin + GPU perf counters required."
Write-Host ""

$models = @(
    @{ Name = "gemm"; Script = "test\cupti_bench.py"; IsBench = $true },
    @{ Name = "resnet50"; Script = "test\cupti_torchbench\resnet50_infer.py" },
    @{ Name = "mobilenet"; Script = "test\cupti_torchbench\mobilenet_infer.py" },
    @{ Name = "vit"; Script = "test\cupti_torchbench\vit_infer.py" },
    @{ Name = "alexnet"; Script = "test\cupti_torchbench\alexnet_infer.py" },
    @{ Name = "resnet50_train"; Script = "test\cupti_torchbench\resnet50_train.py" },
    @{ Name = "transformer"; Script = "test\cupti_torchbench\transformer_infer.py" }
)

if ($Quick) {
    $models = $models | Where-Object { $_.Name -in @("gemm", "resnet50", "mobilenet") }
    $quickNames = ($models | ForEach-Object { $_.Name }) -join ","
    Set-Content -Path (Join-Path $OutDir "summarize_cases.txt") -Value $quickNames -Encoding ascii
} else {
    $allNames = ($models | ForEach-Object { $_.Name }) -join ","
    Set-Content -Path (Join-Path $OutDir "summarize_cases.txt") -Value $allNames -Encoding ascii
}

foreach ($model in $models) {
    $base = $model.Name
    $script = $model.Script
    $mpJson = Join-Path $OutDir "$base-mp.json"
    $rangeJson = Join-Path $OutDir "$base-range.json"

    Write-Host "--- $base ---" -ForegroundColor Yellow
    Write-Host "  pass 1/2: multipass discovery"
    python -u -m scalene run --gpu --gpu-pm-multipass --no-browser -o $mpJson $script
    if ($LASTEXITCODE -ne 0) { throw "scalene $base multipass failed" }

    Write-Host "  pass 2/2: range on hottest line (--gpu-pm-precise=hot)"
    python -u -m scalene run --gpu --gpu-pm-precise=hot `
        --gpu-pm-precise-from-profile=$mpJson --no-browser -o $rangeJson $script
    if ($LASTEXITCODE -ne 0) { throw "scalene $base range failed" }
    Write-Host ""
}

Write-Host "=== Phase 3 summary ===" -ForegroundColor Cyan
python test\summarize_phase3_range_torchbench.py --out-dir $OutDir $(if ($Quick) { "--quick" })
$summaryExit = $LASTEXITCODE

Write-Host "`n=== Done ===" -ForegroundColor Green
Write-Host "Range profiles: $OutDir"
Write-Host "GUI example: scalene view $OutDir\resnet50-range.json"

if ($summaryExit -ne 0) { exit $summaryExit }
