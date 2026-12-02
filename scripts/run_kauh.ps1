<#
.SYNOPSIS
  KAUH positive controls with the frozen refit models, seeds 0-4 (PowerShell version of run_kauh.sh).

.DESCRIPTION
  Window softmax for three conditions, then the analysis:
    baseline weights, no SC            -> outputs\kauh\<Out>\p0
    baseline weights + test-time SC    -> outputs\kauh\<Out>\p0_sc   (isolation contrast)
    AuscultTrust weights + SC          -> outputs\kauh\<Out>\auscult
  Units come from -RunId (default screen-ast) when their checkpoint exists on this machine. Run it on every machine
  that holds refit checkpoints, copy the outputs\kauh\<Out> folders together, then: .\scripts\run_kauh.ps1 -Analyse

  .\scripts\run_kauh.ps1 [-RunId screen-ast] [-Out final] [-ScUnit <unit dir>] [-Analyse]
#>
param(
    [string]$RunId = $(if ($env:RUN_ID) { $env:RUN_ID } else { 'screen-ast' }),
    [string]$Out = $(if ($env:OUT) { $env:OUT } else { 'final' }),
    [string]$ScUnit = '',
    [switch]$Analyse
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = '.'
$Py = if ($env:PY) { $env:PY } else { '.venv-train\Scripts\python.exe' }
if (-not $ScUnit) { $ScUnit = "outputs\train\$RunId\sc+sc_static\cv0" }   # any unit of the SC arm: s_ref and coefficient bound

function Run { & $Py @args; if ($LASTEXITCODE -ne 0) { throw "failed: $Py $args" } }

if ($Analyse) {
    Run -m auscult_trust.evaluation.kauh --dir "outputs\kauh\$Out" --base p0 --arms p0_sc auscult
    return
}

$screen = "outputs\train\$RunId\screen.json"
$s = Get-Content $screen -Raw | ConvertFrom-Json
$epochBase = $s.arms.baseline.epoch
$scCell = $s.arms.($s.auscult_trust).cell
$epochSc = $s.arms.($s.auscult_trust).epoch

foreach ($seed in 0..4) {
    $b = "outputs\train\$RunId\baseline\seed$seed"
    $a = "outputs\train\$RunId\$scCell\seed$seed"
    $hasCkpt = { param($unit, $file) Test-Path (Join-Path ($unit -replace '^outputs', 'checkpoints') $file) }
    if (& $hasCkpt $b "report_epoch_$epochBase.pth") {
        if (-not (Test-Path "outputs\kauh\$Out\p0\seed$seed.npz")) {
            Run -m auscult_trust.pipelines.kauh_infer $b --ckpt "report_epoch_$epochBase.pth" --out "outputs\kauh\$Out\p0\seed$seed.npz"
        }
        if (-not (Test-Path "outputs\kauh\$Out\p0_sc\seed$seed.npz")) {
            Run -m auscult_trust.pipelines.kauh_infer $b --ckpt "report_epoch_$epochBase.pth" --sc `
                --sc_state "$ScUnit\sc_state.npz" --sc_args "$ScUnit\train_args.json" --out "outputs\kauh\$Out\p0_sc\seed$seed.npz"
        }
    }
    if (& $hasCkpt $a "report_epoch_$epochSc.pth") {
        if (-not (Test-Path "outputs\kauh\$Out\auscult\seed$seed.npz")) {
            Run -m auscult_trust.pipelines.kauh_infer $a --ckpt "report_epoch_$epochSc.pth" --sc --out "outputs\kauh\$Out\auscult\seed$seed.npz"
        }
    }
}
