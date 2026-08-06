# Phase 2 — TorchBench-style integration profiling (Windows admin PowerShell).
# Profiles: %TEMP%\scalene-phase2-torchbench\
#
# Phase 2 checks attribution + PM usability on real PyTorch models — not exact bounds.
# Each model: activity-only (--gpu) then multipass (--gpu-pm-multipass).
#
# Optional: profile one model with range auto after multipass:
#   python -m scalene run --gpu --gpu-pm-precise=auto --no-browser -o `
#     $OutDir\resnet50-auto.json test\cupti_torchbench\resnet50_infer.py

param(
    [switch]$Quick,
    [switch]$MultipassOnly,
    [string]$OutDir = "",
    [int]$Iters = 80,
    [int]$Warmup = 5
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$env:TF_ENABLE_ONEDNN_OPTS = "0"
$env:PYTHONUNBUFFERED = "1"
Remove-Item Env:SCALENE_CUPTI_RANGE_EARLY_COMPLETE -ErrorAction SilentlyContinue
$env:CUPTI_TB_ITERS = "$Iters"
$env:CUPTI_TB_WARMUP = "$Warmup"

if (-not $OutDir) {
    $OutDir = Join-Path $env:TEMP "scalene-phase2-torchbench"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Write-Host "=== Scalene Phase 2 TorchBench-style workloads ===" -ForegroundColor Cyan
Write-Host "Output: $OutDir"
Write-Host "ITERS=$Iters WARMUP=$Warmup (use -Iters 40+ for complete multipass on all models)"
Write-Host "Admin + GPU perf counters recommended for multipass tiers."
Write-Host ""

$models = @(
    @{ Name = "resnet50";      Script = "test\cupti_torchbench\resnet50_infer.py" },
    @{ Name = "mobilenet";     Script = "test\cupti_torchbench\mobilenet_infer.py" },
    @{ Name = "vit";           Script = "test\cupti_torchbench\vit_infer.py" },
    @{ Name = "alexnet";       Script = "test\cupti_torchbench\alexnet_infer.py" },
    @{ Name = "resnet50_train"; Script = "test\cupti_torchbench\resnet50_train.py" },
    @{ Name = "transformer";   Script = "test\cupti_torchbench\transformer_infer.py" }
)

if ($Quick) {
    $models = $models | Where-Object { $_.Name -in @("resnet50", "mobilenet", "transformer") }
    $quickNames = ($models | ForEach-Object { $_.Name }) -join ","
    Set-Content -Path (Join-Path $OutDir "summarize_cases.txt") -Value $quickNames -Encoding ascii
} else {
    $allNames = ($models | ForEach-Object { $_.Name }) -join ","
    Set-Content -Path (Join-Path $OutDir "summarize_cases.txt") -Value $allNames -Encoding ascii
}

foreach ($model in $models) {
    $base = $model.Name
    $script = $model.Script
    Write-Host "--- $base ---" -ForegroundColor Yellow

    if (-not $MultipassOnly) {
        Write-Host "  tier: default (--gpu, kernel ms)"
        python -u -m scalene run --gpu --no-browser -o "$OutDir\$base.json" $script
        if ($LASTEXITCODE -ne 0) { throw "scalene $base default failed" }
    }

    Write-Host "  tier: multipass (--gpu-pm-multipass)"
    python -u -m scalene run --gpu --gpu-pm-multipass --no-browser -o "$OutDir\$base-mp.json" $script
    if ($LASTEXITCODE -ne 0) { throw "scalene $base multipass failed" }
    Write-Host ""
}

Write-Host "=== Phase 2 summary ===" -ForegroundColor Cyan
python test\summarize_phase2_torchbench.py --out-dir $OutDir $(if ($Quick) { "--quick" })
$summaryExit = $LASTEXITCODE

Write-Host "`n=== Done ===" -ForegroundColor Green
Write-Host "Profiles: $OutDir"
Write-Host "GUI example: scalene view $OutDir\resnet50-mp.json"
Write-Host "Optional range auto:"
Write-Host "  python -m scalene run --gpu --gpu-pm-precise=auto -o $OutDir\resnet50-auto.json test\cupti_torchbench\resnet50_infer.py"

if ($summaryExit -ne 0) { exit $summaryExit }
