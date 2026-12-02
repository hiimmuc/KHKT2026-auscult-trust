<#
.SYNOPSIS
  Train and compare the lung-sound classifier arms (PowerShell version of run.sh; arms: experiments\train\README.md).

.DESCRIPTION
  Every campaign is one RUN_ID: results go to outputs\train\<RUN_ID>\ and weights to checkpoints\train\<RUN_ID>\.
  Nothing is overwritten. Finished runs are skipped and interrupted ones resume (last.pth) when RUN_ID is the same.

  .\scripts\run.ps1 screen [arm ...]    3-fold CV of every arm on the training patients (test set untouched);
                                        spectrum-correction arms run with both coefficient bounds (dynamic, +sc_static)
  .\scripts\run.ps1 summary             rank the arms, pick epoch and bound per arm and the AuscultTrust arm -> screen.json
  .\scripts\run.ps1 final               retrain every arm on all training patients at its chosen epoch and test once:
                                        seeds 0-9 for baseline and AuscultTrust, 0-4 for the others
  .\scripts\run.ps1 report              final table and non-inferiority check
  .\scripts\run.ps1 resume              after a crash: run the same jobs again, skipping finished units
  .\scripts\run.ps1 lodo                leave-one-device-out, 4 devices x 3 arms x 5 seeds (env SCREEN_RUN = screening run)
  .\scripts\run.ps1 reproduce [cell ...]  published protocol (official split, 5 seeds, best test epoch; optimistic)

  Environment variables: RUN_ID (default: timestamp), PY (training python), FOLDS (3), EXTRA_ARGS (appended to every
  training call; default '--num_workers 0', which Windows needs), PARALLEL=N (N jobs at once via scripts\sweep.py; the
  sweep tool uses POSIX locks, so use WSL2 for PARALLEL), DRY=1 (only write the job list to logs\<RUN_ID>\).
#>
param(
    [Parameter(Mandatory, Position = 0)][ValidateSet('screen', 'summary', 'final', 'lodo', 'reproduce', 'resume', 'report')][string]$Mode,
    [Parameter(Position = 1, ValueFromRemainingArguments)][string[]]$Rest = @()
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)

$RunId = if ($env:RUN_ID) { $env:RUN_ID } else { Get-Date -Format 'yyyyMMdd-HHmmss' }
$env:RUN_ID = $RunId
$env:PYTHONPATH = '.'
$Py = if ($env:PY) { $env:PY } else { '.venv-train\Scripts\python.exe' }
$Conf = 'experiments\train'
$Folds = if ($env:FOLDS) { [int]$env:FOLDS } else { 3 }
$Extra = if ($null -ne $env:EXTRA_ARGS) { $env:EXTRA_ARGS } else { '--num_workers 0' }
$Parallel = $env:PARALLEL
$ScArms = 'sc', 'sc_gain'

New-Item -ItemType Directory -Force "logs\$RunId" | Out-Null
$Jobs = "logs\$RunId\jobs-$Mode.txt"   # kept on disk: resume runs every jobs-*.txt of this RUN_ID again
if ($Mode -ne 'resume') { Set-Content -Path $Jobs -Value @() }
Write-Host "run: $RunId  (continue or resume this campaign with `$env:RUN_ID='$RunId')"

function Invoke-Train([string]$Cell, [string[]]$More) {
    # Cell parts joined by '+' map to experiments\train\<part>.yaml.
    $cfg = (@('base') + $Cell.Split('+') | ForEach-Object { "$Conf\$_.yaml" }) -join ','
    $argLine = @('-m', 'auscult_trust.training.main', '--config', $cfg, '--cell', $Cell) + $Extra.Split(' ', [StringSplitOptions]::RemoveEmptyEntries) + $More
    if ($Parallel) {
        Add-Content -Path $Jobs -Value "$Py $($argLine -join ' ')"
    } else {
        & $Py @argLine
        if ($LASTEXITCODE -ne 0) { Write-Warning "FAILED: $Cell $More" }
    }
}

function Invoke-Queued {
    if ($env:DRY) { Write-Host "DRY: job list written to $Jobs, nothing started"; return }
    if ($Parallel) {
        & $Py scripts\sweep.py $Jobs --workers $Parallel --mem-gb $(if ($env:MEM_GB) { $env:MEM_GB } else { 8 }) --ram-gb $(if ($env:RAM_GB) { $env:RAM_GB } else { 6 })
    }
}

function Read-Screen([string]$Run) { Get-Content "outputs\train\$Run\screen.json" -Raw | ConvertFrom-Json }

switch ($Mode) {
    'screen' {
        $arms = if ($Rest.Count) { $Rest } else { 'baseline', 'sc', 'sc_gain', 'freq_mixstyle' }
        foreach ($arm in $arms) {
            $cells = if ($ScArms -contains $arm) { @($arm, "$arm+sc_static") } else { @($arm) }
            foreach ($cell in $cells) {
                foreach ($k in 0..($Folds - 1)) {
                    Invoke-Train $cell @('--cv_folds', $Folds, '--cv_fold', $k, '--seed', $k)
                }
            }
        }
        Invoke-Queued
    }
    'summary' { & $Py -m auscult_trust.training.summary screen --run $RunId --folds $Folds }
    'final' {
        $s = Read-Screen $RunId
        foreach ($arm in $s.arms.PSObject.Properties) {
            $r = $arm.Value
            $ten = ($arm.Name -eq 'baseline') -or ($arm.Name -eq $s.auscult_trust)
            $seeds = if ($ten) { 0..9 } else { 0..4 }
            Write-Host $r.cell $r.epoch ($seeds -join ',')
            foreach ($seed in $seeds) {
                Invoke-Train $r.cell @('--selection', 'fixed', '--report_epochs', $r.epoch, '--seed', $seed)
            }
        }
        Invoke-Queued
    }
    'lodo' {   # baseline, Freq-MixStyle and the AuscultTrust arm at their screening epochs
        $s = Read-Screen $(if ($env:SCREEN_RUN) { $env:SCREEN_RUN } else { $RunId })
        foreach ($dev in 'meditron', 'littc2se', 'litt3200', 'akgc417l') {
            foreach ($name in 'baseline', 'freq_mixstyle', $s.auscult_trust) {
                $r = $s.arms.$name
                foreach ($seed in 0..4) {
                    Invoke-Train "$($r.cell)+lodo_$dev" @('--selection', 'fixed', '--report_epochs', $r.epoch, '--seed', $seed)
                }
            }
        }
        Invoke-Queued
    }
    'reproduce' {
        $cells = if ($Rest.Count) { $Rest } else { @('baseline') }
        foreach ($cell in $cells) {
            foreach ($seed in 0..4) { Invoke-Train $cell @('--selection', 'test', '--seed', $seed) }
        }
        Invoke-Queued
    }
    'resume' {   # run the jobs of every earlier parallel invocation of this RUN_ID again; finished units are skipped
        $resume = "logs\$RunId\jobs-resume.txt"
        Get-ChildItem "logs\$RunId\jobs-*.txt" | Where-Object Name -ne 'jobs-resume.txt' | Get-Content |
            Where-Object { $_ } | Select-Object -Unique | Set-Content $resume
        $Jobs = $resume
        if (-not $Parallel) { $Parallel = 3 }
        Invoke-Queued
    }
    'report' { & $Py -m auscult_trust.training.summary final --run $RunId }
}
