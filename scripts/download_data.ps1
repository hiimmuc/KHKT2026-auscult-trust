<#
.SYNOPSIS
  Download the public datasets and model files into the data directory (PowerShell version of download_data.sh).

.DESCRIPTION
  Run from anywhere; the data directory is -DataDir, else $env:AT_DATA, else ..\data next to the repo.
  Complete files are skipped and interrupted downloads resume (curl.exe -C -).
  Needs Windows 10 or newer (curl.exe and Expand-Archive are built in).

  .\scripts\download_data.ps1                 ICBHI, KAUH, encoder weights
  .\scripts\download_data.ps1 -IcbhiOnly      ICBHI only (baseline and student smoke runs, about 2 GB)
  .\scripts\download_data.ps1 -HfLung         also HF_Lung_V1 (large, archived early experiments only; needs git)

  BEATs weights are a manual download: save BEATs_iter3_plus_AS2M.pt to <DataDir>\models\beats\.
  HTS-AT weights are a manual download: HTSAT_AudioSet_Saved_1.ckpt from
  https://drive.google.com/drive/folders/1f5VYMk0uos_YnuBshgmaTVioXbs7Kmz6 to <DataDir>\models\htsat\AudioSet\.
  Then run: .venv\Scripts\python.exe scripts\prepare_data.py
#>
param(
    [string]$DataDir = $(if ($env:AT_DATA) { $env:AT_DATA } else { Join-Path (Split-Path $PSScriptRoot -Parent) '..\data' }),
    [switch]$IcbhiOnly,
    [switch]$HfLung
)
$ErrorActionPreference = 'Stop'

$IcbhiUrl    = 'https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database/ICBHI_final_database.zip'
$IcbhiMirror = 'https://dataverse.harvard.edu/api/access/datafile/7127117'
$IcbhiMd5    = 'F6A5D0EA40BBCD25E17754F9D5DDAE48'
$Mendeley    = 'https://data.mendeley.com/public-files/datasets/jwyy9np4gv/files'
$AstUrl      = 'https://www.dropbox.com/s/cv4knew8mvbrnvq/audioset_0.4593.pth?dl=1'

function Fetch([string]$Url, [string]$File, [string[]]$Extra = @()) {
    # Download Url to File; resumes a partial file. Returns $true on success.
    New-Item -ItemType Directory -Force -Path (Split-Path $File) | Out-Null
    & curl.exe -fL --retry 3 -C - -o $File @Extra $Url
    return ($LASTEXITCODE -eq 0)
}

function Fetch-Required([string]$Url, [string]$File) {
    if (-not (Fetch $Url $File)) { throw "Download failed: $Url" }
}

# ICBHI
$icbhi = Join-Path $DataDir 'raw\icbhi'
$zip = Join-Path $icbhi 'ICBHI_final_database.zip'
if (-not (Test-Path (Join-Path $icbhi 'ICBHI_final_database'))) {
    # The official site has an expired certificate (-k); fall back to the Dataverse mirror.
    if (-not (Fetch $IcbhiUrl $zip @('-k'))) { Fetch-Required $IcbhiMirror $zip }
    $hash = (Get-FileHash $zip -Algorithm MD5).Hash
    if ($hash -ne $IcbhiMd5) { throw "ICBHI zip md5 mismatch ($hash): delete $zip and retry" }
    Expand-Archive -Path $zip -DestinationPath $icbhi -Force
    Remove-Item $zip
}

if ($IcbhiOnly) {
    Write-Host 'done (ICBHI only); BEATs weights are a manual download, then: python scripts\prepare_data.py'
    return
}

# KAUH
$kauh = Join-Path $DataDir 'raw\kauh'
if (-not (Test-Path (Join-Path $kauh 'Audio Files'))) {
    $kzip = Join-Path $kauh 'Audio Files.zip'
    Fetch-Required "$Mendeley/99d7bd63-eb5d-4000-9c2a-a8dd31168cbc/file_downloaded" $kzip
    Expand-Archive -Path $kzip -DestinationPath $kauh -Force
    Remove-Item $kzip
}
$annotation = Join-Path $kauh 'Data annotation.xlsx'
if (-not (Test-Path $annotation)) { Fetch-Required "$Mendeley/bd290409-a700-4c03-ac0f-528c81d8e5c4/file_downloaded" $annotation }

# AST weights
$ast = Join-Path $DataDir 'models\ast\pretrained_models\audioset_10_10_0.4593.pth'
if (-not (Test-Path $ast)) { Fetch-Required $AstUrl $ast }

# OPERA-CT weights (DASS needs a Linux CUDA kernel, so its weights are not downloaded here)
$opera = Join-Path $DataDir 'models\opera\encoder-operaCT.ckpt'
if (-not (Test-Path $opera)) {
    Fetch-Required 'https://huggingface.co/evelyn0414/OPERA/resolve/main/encoder-operaCT.ckpt?download=true' $opera
}

if (-not (Test-Path (Join-Path $DataDir 'models\htsat\AudioSet\HTSAT_AudioSet_Saved_1.ckpt'))) {
    Write-Host 'HTS-AT weights missing: download HTSAT_AudioSet_Saved_1.ckpt (link in the header) to <DataDir>\models\htsat\AudioSet\'
}
if (-not (Test-Path (Join-Path $DataDir 'models\beats\BEATs_iter3_plus_AS2M.pt'))) {
    Write-Host 'BEATs weights missing: download BEATs_iter3_plus_AS2M.pt to <DataDir>\models\beats\'
}

if ($HfLung -and -not (Test-Path (Join-Path $DataDir 'raw\hf_lung\train'))) {
    $dest = Join-Path $DataDir 'raw\hf_lung_download'
    git clone https://gitlab.com/techsupportHF/HF_Lung_V1 $dest
    if ($LASTEXITCODE -ne 0) { throw 'git clone failed' }
    Write-Host "Unzip the archives in $dest so that train\ and test\ end up in $(Join-Path $DataDir 'raw\hf_lung')"
}
Write-Host 'done; next: python scripts\prepare_data.py'
