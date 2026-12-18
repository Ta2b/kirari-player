# The imports of the native CUDA module shipped in the Windows archive: from NVIDIA, only nvcuda.dll, from the
# driver (cudart is linked statically); any other nv* or cu* DLL would be an NVIDIA file to ship, refused. The
# rest comes from Windows, from the shipped C++ runtime or from the player's folder ($Stage, including
# spdlog.dll already checked by package-windows.ps1). Tried by test-windows-scripts.ps1.
#
#   pwsh tools/release/windows/cuda-imports.ps1 <module.dll> <player folder>
param([Parameter(Mandatory = $true)][string]$Module, [Parameter(Mandatory = $true)][string]$Stage)
$ErrorActionPreference = "Stop"

$dependencies = & dumpbin /dependents $Module
if ($LASTEXITCODE -ne 0) { throw "importations illisibles : $Module" }
$count = 0
foreach ($line in $dependencies) {
  if ($line -notmatch '^\s+([^\s]+\.dll)\s*$') { continue }
  $name = $Matches[1]
  $count++
  if ($name -match '^nvcuda\.dll$') { continue }
  if ($name -match '^(nv|cu)') { throw "$Module demande $name : un fichier de NVIDIA, jamais livré" }
  if ($name -match '^(api-ms-win-|ext-ms-win-)' -or $name -match '^(msvcp140|vcruntime140|concrt140)(_[a-z0-9]+)?\.dll$') { continue }
  if (Test-Path (Join-Path "$env:SystemRoot/System32" $name) -PathType Leaf) { continue }
  if (Test-Path (Join-Path $Stage $name) -PathType Leaf) { continue }
  throw "$Module demande $name absent du système et du lecteur"
}
if ($count -eq 0) { throw "aucune importation PE trouvée : $Module" }
Write-Host "$Module : importations conformes ($count)"
