param(
    [switch]$Full
)

# run everything for the seq2seq project
# default: fast checks. -Run: train and decode too.

$ErrorActionPreference = "Stop"
$Py = "..\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Host "venv python not found at $Py" -ForegroundColor Red
    exit 1
}

function Step([string]$name) {
    Write-Host ""
    Write-Host "=== $name ===" -ForegroundColor Cyan
}

Step "unit tests"
& $Py -m pytest tests/ -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Step "overfit single batch test"
& $Py -m train.overfit_test
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Step "training smoke test"
& $Py -m train.smoke_test
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Step "training dry run"
& $Py -m train.dry_run
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Step "training integration"
& $Py -m train.integration
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Step "inference integration"
& $Py -m infer.integration
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Step "end to end translation smoke test"
& $Py -m infer.end_to_end
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($Run) {
    Step "multi run ensemble training"
    & $Py -m experiment.runner
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host ""
Write-Host "all checks passed." -ForegroundColor Green