# Three-tier GPU validation: PM multipass vs range vs Nsight Compute.
# Realistic workloads from test/cupti_torchbench/ plus synthetic GEMM.
#
# Requires: admin PowerShell, GPU perf counters enabled, ncu on PATH (optional).
#
# Usage:
#   .\test\compare_three_tiers.ps1              # all workloads
#   .\test\compare_three_tiers.ps1 -Quick         # gemm, resnet50, mobilenet
#   .\test\compare_three_tiers.ps1 -Quick -SkipNsight
#   .\test\compare_three_tiers.ps1 -Workload gemm -Iters 200

param(
    [switch]$Quick,
    [switch]$SkipNsight,
    [string]$Workload = "",
    [string]$OutDir = "",
    [int]$Iters = 0
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

if (-not $OutDir) {
    $OutDir = Join-Path $env:TEMP "scalene-three-tier-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$env:TF_ENABLE_ONEDNN_OPTS = "0"
$env:PYTHONUNBUFFERED = "1"
Remove-Item Env:SCALENE_CUPTI_RANGE_FAST -ErrorAction SilentlyContinue

# Resolve workload names from Python registry
$namesScript = @"
import json, sys
sys.path.insert(0, 'test')
from three_tier_workloads import workloads_for_run, workload_by_name
quick = '$($Quick.IsPresent)'.lower() == 'true'
name = '$Workload'
if name:
    specs = [workload_by_name(name)]
else:
    specs = list(workloads_for_run(quick=quick))
print(json.dumps([s.name for s in specs]))
"@
$workloadNames = python -c $namesScript | ConvertFrom-Json

Write-Host "=== Scalene three-tier comparison (PM / Range / Nsight) ===" -ForegroundColor Cyan
Write-Host "Output: $OutDir"
Write-Host "Workloads: $($workloadNames -join ', ')"
Write-Host ""

foreach ($wname in $workloadNames) {
    Remove-Item Env:SCALENE_GPU_GEMM_SIZE -ErrorAction SilentlyContinue
    Remove-Item Env:SCALENE_GPU_BENCH_ITERS -ErrorAction SilentlyContinue
    Remove-Item Env:CUPTI_TB_ITERS -ErrorAction SilentlyContinue
    Remove-Item Env:CUPTI_TB_WARMUP -ErrorAction SilentlyContinue

    $specJson = python -c @"
import json, sys
sys.path.insert(0, 'test')
from three_tier_workloads import workload_by_name
w = workload_by_name('$wname')
print(json.dumps({
    'name': w.name,
    'script': w.script.replace('/', chr(92)),
    'expected_hot_line': w.expected_hot_line,
    'default_iters': w.default_iters,
    'warmup': w.warmup,
    'ncu_kernel_regex': w.ncu_kernel_regex,
    'gemm_size': w.gemm_size,
}))
"@
    $spec = $specJson | ConvertFrom-Json
    $script = $spec.script
    $resolvedScript = (Resolve-Path $script).Path
    $iters = if ($Iters -gt 0) { $Iters } else { [int]$spec.default_iters }
    $hotLine = [int]$spec.expected_hot_line
    $mpJson = Join-Path $OutDir "$wname-mp.json"
    $rangeJson = Join-Path $OutDir "$wname-range.json"
    $ncuRep = Join-Path $OutDir "$wname.ncu-rep"

    if ($spec.gemm_size) {
        $env:SCALENE_GPU_GEMM_SIZE = [string]$spec.gemm_size
    } else {
        Remove-Item Env:SCALENE_GPU_GEMM_SIZE -ErrorAction SilentlyContinue
    }
    $env:SCALENE_GPU_BENCH_ITERS = [string]$iters
    $env:CUPTI_TB_ITERS = [string]$iters
    $env:CUPTI_TB_WARMUP = [string]$spec.warmup

    Write-Host "--- $($spec.name) ($script, line $hotLine, iters=$iters) ---" -ForegroundColor Yellow

    Write-Host "  [1/3] PM multipass..."
    python -u -m scalene run --gpu --gpu-pm-multipass --no-browser -o $mpJson $script
    if ($LASTEXITCODE -ne 0) { throw "multipass failed for $wname" }

    Write-Host "  [2/3] Range (exact counters on line $hotLine)..."
    python -u -m scalene run --gpu --gpu-pm-precise="${resolvedScript}:${hotLine}" `
        --no-browser -o $rangeJson $script
    if ($LASTEXITCODE -ne 0) { throw "range failed for $wname" }

    if (-not $SkipNsight) {
        Write-Host "  [3/3] Nsight (kernel: $($spec.ncu_kernel_regex))..."
        $env:SCALENE_CUPTI_SKIP_WARMUP = "1"
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $ncuKernelName = "regex:$($spec.ncu_kernel_regex)"
            if ($ncuKernelName -match '\|') {
                Write-Host "  WARN: kernel regex contains '|' (breaks Windows ncu/cmd); simplify ncu_kernel_regex in three_tier_workloads.py" -ForegroundColor DarkYellow
            }
            $ncuArgs = @(
                "--section", "SpeedOfLight",
                "--section", "SpeedOfLight_RooflineChart",
                "--section", "MemoryWorkloadAnalysis_Tables",
                "--section", "Occupancy",
                "--launch-count", "1",
                "--kernel-name-base", "demangled",
                "--kernel-name", $ncuKernelName,
                "--export", $ncuRep,
                "python", $script
            )
            & ncu @ncuArgs
            if ($LASTEXITCODE -ne 0) {
                Write-Host "  WARN: ncu exit $LASTEXITCODE for $wname (compare will skip Nsight column)" -ForegroundColor DarkYellow
            } elseif (-not (Test-Path $ncuRep)) {
                Write-Host "  WARN: ncu produced no report for $wname" -ForegroundColor DarkYellow
            }
        } finally {
            $ErrorActionPreference = $prevEap
            Remove-Item Env:SCALENE_CUPTI_SKIP_WARMUP -ErrorAction SilentlyContinue
        }
    } else {
        Write-Host "  [3/3] Nsight skipped (-SkipNsight)" -ForegroundColor DarkYellow
    }
    Write-Host ""
}

Write-Host "=== Per-workload comparison ===" -ForegroundColor Cyan
foreach ($wname in $workloadNames) {
    $compareArgs = @(
        "test/compare_three_tiers.py",
        "--out-dir", $OutDir,
        "--workload", $wname,
        "--iters", "$iters"
    )
    python @compareArgs
    if ($LASTEXITCODE -ne 0) { throw "compare failed for $wname" }
    Write-Host ""
}

Write-Host "=== Cross-workload matrix ===" -ForegroundColor Cyan
$matrixArgs = @("test/compare_three_tiers.py", "--out-dir", $OutDir, "--matrix")
if ($Quick) { $matrixArgs += "--quick" }
python @matrixArgs

Write-Host ""
Write-Host "=== Done ===" -ForegroundColor Green
Write-Host "Output directory: $OutDir"
Write-Host "Re-run analysis: python test/compare_three_tiers.py --out-dir $OutDir --matrix"
