<#
.SYNOPSIS
  Inference-only LODO arms on the trained LODO units, then the H2 tables (PowerShell version of run_lodo_infer.sh).

.DESCRIPTION
  Baseline weights: plain (embeddings), test-time SC on the held-out device only (primary) and on every device, A2, TTA-EQ (K = 8).
  AuscultTrust weights: plain, TTA-EQ, A2 after SC, target-sample sweep.
  Resumable: finished arms are skipped.

  .\scripts\run_lodo_infer.ps1 [-Run lodo-ast] [-ScCell sc+sc_static]
#>
param(
    [string]$Run = $(if ($env:RUN) { $env:RUN } else { 'lodo-ast' }),
    [string]$ScCell = $(if ($env:SC_CELL) { $env:SC_CELL } else { 'sc+sc_static' })
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = '.'
$Py = if ($env:PY) { $env:PY } else { '.venv-train\Scripts\python.exe' }

function Run {
    $flat = @($args | ForEach-Object { $_ })   # unroll the unit lists passed as arrays
    & $Py @flat
    if ($LASTEXITCODE -ne 0) { throw "failed: $flat" }
}
function Units([string]$CellPattern) {
    # Expands outputs\train\<Run>\<CellPattern>\seed? (PowerShell does not expand wildcards for native commands).
    (Get-ChildItem "outputs\train\$Run\$CellPattern\seed?" -Directory).FullName
}

Run -m auscult_trust.pipelines.lodo_ttsc @(Units 'baseline+lodo_*') --run $Run `
    --arm baseline_plain:none --arm baseline_ttsc:target:static --arm baseline_ttsc_all:all:static `
    --arm baseline_a2:none:a2 --arm baseline_ttsc_a2:target:static:a2 --arm baseline_tta8:none:tta8
Run -m auscult_trust.pipelines.lodo_ttsc @(Units "$ScCell+lodo_*") --run $Run `
    --arm sc_plain:all --arm sc_a2:all:a2 --arm sc_tta8:all:tta8
# target-sample sweep: 50 draws on Litt3200, 10 on the other folds (tables: scripts\target_n_table.py)
Run -m auscult_trust.pipelines.lodo_ttsc @(Units "$ScCell+lodo_litt3200") --run $Run --target_n 1,2,3,5,10,all --target_rep 50
$others = 'meditron', 'littc2se', 'akgc417l' | ForEach-Object { Units "$ScCell+lodo_$_" }
Run -m auscult_trust.pipelines.lodo_ttsc @($others) --run $Run --target_n 1,2,3,5,10,all --target_rep 10
Write-Host 'LODO_INFER_DONE'
