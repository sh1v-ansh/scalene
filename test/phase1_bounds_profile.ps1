# Phase 1 bound-accuracy profiling (Windows admin PowerShell).
# Profiles: %TEMP%\scalene-phase1-bounds\  (never the repo root).

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$env:TF_ENABLE_ONEDNN_OPTS = "0"
$env:PYTHONUNBUFFERED = "1"

$OutDir = Join-Path $env:TEMP "scalene-phase1-bounds"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Write-Host "=== Scalene Phase 1 bound workloads ===" -ForegroundColor Cyan
Write-Host "Output: $OutDir"
Write-Host ""

$runs = @(
    @{
        Name = "memory"
        Args = @("run", "--gpu", "--gpu-pm-multipass", "--no-browser", "-o", "$OutDir\memory.json", "test\cupti_workloads\memory_bound.py")
        Check = "Line 26: bound=mem, BW% high"
    },
    @{
        Name = "compute"
        Args = @("run", "--gpu", "--gpu-pm-multipass", "--no-browser", "-o", "$OutDir\compute.json", "test\cupti_workloads\compute_bound.py")
        Check = "Line 25: FLOP% high (bound=cmp if Ada allows)"
    },
    @{
        Name = "occupancy"
        Args = @("run", "--gpu", "--gpu-pm-multipass", "--no-browser", "-o", "$OutDir\occupancy.json", "test\cupti_workloads\occupancy_bound.py")
        Check = "Line 31: bound=occ (skinny GEMM)"
    },
    @{
        Name = "launch"
        Args = @("run", "--gpu", "--no-browser", "-o", "$OutDir\launch.json", "test\cupti_workloads\launch_overhead.py")
        Check = "Line 26: bound=launch"
    },
    @{
        Name = "sync"
        Args = @("run", "--gpu", "--no-browser", "-o", "$OutDir\sync.json", "test\cupti_workloads\sync_heavy.py")
        Check = "Line 26: bound=sync"
    }
)

foreach ($run in $runs) {
    Write-Host "--- $($run.Name) ---" -ForegroundColor Yellow
    Write-Host "Expect: $($run.Check)"
    python -u -m scalene @($run.Args)
    if ($LASTEXITCODE -ne 0) {
        throw "scalene $($run.Name) failed (exit $LASTEXITCODE)"
    }
    Write-Host ""
}

Write-Host "=== Phase 1 summary (from JSON) ===" -ForegroundColor Cyan
python test\summarize_phase1_bounds.py --out-dir $OutDir
$summaryExit = $LASTEXITCODE

Write-Host "`n=== Done ===" -ForegroundColor Green
Write-Host "Profiles: $OutDir"
Write-Host "GUI: scalene view $OutDir\memory.json"
if ($summaryExit -ne 0) {
    exit $summaryExit
}
