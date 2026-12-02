<#
.SYNOPSIS
  H2 tables per source cell, run in parallel on the CPU (PowerShell version of lodo_h2_all.sh).
  Base = the no-SC cell; arms = test-time SC (static, dynamic), A2, TTA-EQ, and trained SC when run.
  Logs go to logs\h2_<cell>.log.   .\scripts\lodo_h2_all.ps1
#>
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$Py0 = if ($env:PY) { $env:PY } else { '.venv-train\Scripts\python.exe' }
$Py = (Resolve-Path $Py0).Path
New-Item -ItemType Directory -Force logs | Out-Null

$sc  = 'ast+ft+patchmix_cl', 'ast+ft+pafa', 'htsat+ft+patchmix_cl', 'htsat+ft+sg_scl', 'beats+ft+patchmix_cl', 'beats+ft+pafa', 'beats+ft+sg_scl'
$dyn = 'beats+ft+patchmix_cl', 'beats+ft+pafa', 'beats+ft+sg_scl'
$cells = 'ast+ft+ce', 'ast+ft+pafa', 'ast+ft+patchmix_cl', 'htsat+ft+ce', 'htsat+ft+patchmix_cl', 'htsat+ft+sg_scl',
         'beats+ft+ce', 'beats+ft+patchmix_cl', 'beats+ft+sg_scl', 'beats+ft+pafa', 'beats+ft+qlung'

$jobs = foreach ($c in $cells) {
    $arms = @("$c+ttsc_static", "$c+ttsc_dynamic", "$c+a2", "$c+tta8")
    if ($sc -contains $c)  { $arms += "$c+sc+sc_static" }
    if ($dyn -contains $c) { $arms += "$c+sc" }
    if ($c -eq 'beats+ft+pafa') { $arms += 'beats+ft+pafa_pcmcl+sc+sc_static', 'beats+ft+pafa_pcmcl+sc' }
    Start-Job -ArgumentList $PWD.Path, $Py, $c, $arms -ScriptBlock {
        param($root, $py, $cell, $arms)
        Set-Location $root
        $env:CUDA_VISIBLE_DEVICES = ''
        $env:PYTHONPATH = '.'
        & $py -m auscult_trust.evaluation.lodo --run lodo-v1 --base $cell --arms @arms --out "h2_$cell" *> "logs\h2_$cell.log"
    }
}
$jobs | Wait-Job | Receive-Job
Write-Host 'all done'
