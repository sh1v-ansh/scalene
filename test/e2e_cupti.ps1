# Scalene CUPTI end-to-end validation (Windows PowerShell)
# Run from repo root. For PM counters (BW%/FLOP%/AI), use Administrator PowerShell.

$ErrorActionPreference = "Stop"
$env:TF_ENABLE_ONEDNN_OPTS = "0"
Set-Location (Join-Path $PSScriptRoot "..")

$OutDir = Join-Path $env:TEMP "scalene-e2e-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

function Test-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $p = New-Object Security.Principal.WindowsPrincipal($id)
    return $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Invoke-ScaleneLogged {
    <#
    Run scalene and print selected stderr/stdout lines.
    PowerShell treats native stderr as ErrorRecord; do not use Stop preference here.
    #>
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$ScaleneArgs
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $lines = & python -u -m scalene @ScaleneArgs 2>&1
        $exitCode = $LASTEXITCODE
        foreach ($item in $lines) {
            $line = if ($item -is [System.Management.Automation.ErrorRecord]) {
                $item.ToString()
            } else {
                [string]$item
            }
            if ($line -match "^Scalene:|^cupti_bench:|multi-pass|PM Sampling active|Range profiling active") {
                Write-Host $line
            }
        }
        return $exitCode
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

Write-Host "=== Scalene CUPTI E2E ===" -ForegroundColor Cyan
Write-Host "Output dir: $OutDir"
Write-Host "Admin:      $(Test-Admin)"
Write-Host ""

$totalSteps = 10

Write-Host "[1/$totalSteps] pytest (CUPTI tests)..." -ForegroundColor Yellow
python -m pytest tests/test_scalene_cupti.py tests/test_scalene_cupti_metrics.py `
    tests/test_scalene_gpu_bottleneck.py tests/test_scalene_json_cupti.py `
    tests/test_library_registry_cupti.py tests/test_cupti_backend_gpu.py -q
if ($LASTEXITCODE -ne 0) { throw "pytest failed" }

$runs = @(
    @("smoke-default",   @("run","--gpu","--no-browser","-o","$OutDir\smoke-default.json","test\cupti_smoke.py")),
    @("smoke-no-pm",     @("run","--gpu","--no-gpu-pm","--no-browser","-o","$OutDir\smoke-no-pm.json","test\cupti_smoke.py")),
    @("bench-default",   @("run","--gpu","--no-browser","-o","$OutDir\bench-default.json","test\cupti_bench.py")),
    @("bench-metric-bw", @("run","--gpu","--gpu-pm-metric","dram-bw","--no-browser","-o","$OutDir\bench-metric-bw.json","test\cupti_bench.py")),
    @("bench-multipass", @("run","--gpu","--gpu-pm-multipass","--no-browser","-o","$OutDir\bench-multipass.json","test\cupti_bench.py")),
    @("bench-range",     @("run","--gpu","--gpu-pm-precise=test/cupti_bench.py:37","--no-browser","-o","$OutDir\bench-range.json","test\cupti_bench.py"))
)

$step = 2
foreach ($run in $runs) {
    $label = $run[0]
    $runArgs = $run[1]
    $json = ($runArgs | Where-Object { $_ -like "*.json" } | Select-Object -First 1)
    Write-Host "[$step/$totalSteps] scalene $label..." -ForegroundColor Yellow
    $exitCode = Invoke-ScaleneLogged -ScaleneArgs $runArgs
    if ($exitCode -ne 0) { throw "scalene $label failed (exit $exitCode)" }
    python test\e2e_validate_profile.py $json $label
    $step++
}

Write-Host "[$step/$totalSteps] validation matrix (quick)..." -ForegroundColor Yellow
python test\cupti_validation_matrix.py --run --quick --out-dir $OutDir --strict --min-grade B
if ($LASTEXITCODE -ne 0) { throw "validation matrix failed" }
$step++

Write-Host "[$step/$totalSteps] validation matrix (range tier)..." -ForegroundColor Yellow
python test\cupti_validation_matrix.py --run --range-only --out-dir $OutDir --strict --min-grade B
if ($LASTEXITCODE -ne 0) { throw "range validation failed" }
$step++

Write-Host "[$step/$totalSteps] CLI view (bench hot line)..." -ForegroundColor Yellow
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    python -m scalene view --cli "$OutDir\bench-default.json" 2>&1 |
        Select-String -Pattern "line 37|1212|sync|_GPUms"
} finally {
    $ErrorActionPreference = $prevEap
}

Write-Host ""
Write-Host "=== Done ===" -ForegroundColor Green
Write-Host "Profiles: $OutDir"
if (-not (Test-Admin)) {
    Write-Host ""
    Write-Host "Not Administrator - kernel ms OK, PM counters may be empty (* in CLI)." -ForegroundColor Yellow
    Write-Host "Re-run in Admin PowerShell for full BW/FLOP/AI validation:" -ForegroundColor Yellow
    Write-Host ('  cd ' + (Get-Location).Path)
    Write-Host '  .\test\e2e_cupti.ps1'
}
