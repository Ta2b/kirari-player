# Essaie windows/cuda-imports.ps1 sans réseau ni GPU, sur un module fabriqué (C28-12) : la règle « aucun fichier de
# NVIDIA dans nos archives » est essayée pour le module CUDA livré dans l'archive Windows. dumpbin est doublé ; chaque
# cas refusé doit l'être pour sa raison, pas parce que le script plante.
#
#   pwsh tools/release/test-windows-scripts.ps1
$ErrorActionPreference = "Stop"
$script = Join-Path $PSScriptRoot "windows/cuda-imports.ps1"
$work = Join-Path ([System.IO.Path]::GetTempPath()) "kirari-win-scripts-$([guid]::NewGuid())"
$fake = Join-Path $work "bin"
$system = Join-Path $work "system"
$stage = Join-Path $work "kirari"
New-Item -ItemType Directory -Path $fake, "$system/System32", $stage | Out-Null
$fail = $false
# Le dumpbin doublé rend les importations de FIXTURE_IMPORTS (séparées par des virgules), comme /dependents.
Set-Content (Join-Path $fake "dumpbin.ps1") @(
  '$global:LASTEXITCODE = 0',
  'foreach ($name in ($env:FIXTURE_IMPORTS -split ",")) { if ($name) { "    $name" } }')
Set-Content "$system/System32/kernel32.dll" "système"
Set-Content "$stage/spdlog.dll" "vcpkg"
$module = Join-Path $stage "kirari_backend_tensorrt.dll"
Set-Content $module "module"

# $Want : 0 attendu réussi, 1 attendu refusé avec $Message dans la sortie.
function Expect([int]$Want, [string]$What, [string]$Message, [string]$Imports) {
  $oldPath = $env:PATH
  $oldSystem = $env:SystemRoot
  try {
    $env:PATH = "$fake$([System.IO.Path]::PathSeparator)$oldPath"
    $env:SystemRoot = $system
    $env:FIXTURE_IMPORTS = $Imports
    $output = (& pwsh -NoProfile -File $script $module $stage 2>&1 | Out-String)
    $got = if ($LASTEXITCODE -eq 0) { 0 } else { 1 }
  } finally {
    $env:PATH = $oldPath
    $env:SystemRoot = $oldSystem
  }
  if ($got -ne $Want) {
    Write-Host "ÉCHEC : $What (code attendu $Want)"; Write-Host $output; $script:fail = $true
  } elseif ($Want -eq 1 -and -not $output.Contains($Message)) {
    Write-Host "ÉCHEC : $What : refusé, mais pas pour « $Message »"; Write-Host $output; $script:fail = $true
  } else { Write-Host "ok : $What" }
}

try {
  Expect 0 "module CUDA : pilote, système, runtime C++ et spdlog du lecteur" "" `
    "nvcuda.dll,kernel32.dll,VCRUNTIME140.dll,msvcp140.dll,api-ms-win-crt-runtime-l1-1-0.dll,spdlog.dll"
  Expect 1 "module CUDA : cudart dynamique refusé" "un fichier de NVIDIA" "nvcuda.dll,cudart64_13.dll"
  Expect 1 "module CUDA : TensorRT refusé" "un fichier de NVIDIA" "nvcuda.dll,nvinfer_11.dll"
  Expect 1 "module CUDA : DLL introuvable refusée" "absent du système et du lecteur" "nvcuda.dll,fmt.dll"
  Expect 1 "module CUDA : aucune importation lue" "aucune importation PE" ""
} finally {
  Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
# Le dernier cas attendu refusé laisse $LASTEXITCODE à 1 : sans « exit 0 », pwsh -command rendrait ce code
# et l'étape échouerait alors que tous les cas sont passés.
if ($fail) { exit 1 }
exit 0
