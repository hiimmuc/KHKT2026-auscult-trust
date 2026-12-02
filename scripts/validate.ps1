<#
.SYNOPSIS
  Research units, API contracts and the web build; no datasets, weights or deployment (PowerShell version of validate.sh).
  Run from anywhere: .\scripts\validate.ps1   (env PY overrides the training python)
#>
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$Py = if ($env:PY) { $env:PY } else { '.venv-train\Scripts\python.exe' }

function Step([scriptblock]$Cmd) {
    & $Cmd
    if ($LASTEXITCODE -ne 0) { throw "failed: $Cmd" }
}

Step { uv pip check --python $Py }
Step { & $Py -m pytest -q }
Step { npm --prefix app/web ci }
Step { npm --prefix app/web audit --audit-level=high }
Step { npm --prefix app/web run build }
Step { git diff --check }
