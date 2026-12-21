# The imports of the engines shipped in the Windows archive, and of the player's DLLs they load: LoadLibrary of
# kirari_backend_vulkan.dll (every card, and the RTX fallback) or of kirari_backend_cuda.dll fails on the user's
# machine as soon as one import is missing, while kirari.exe --help (smoke-windows.ps1) never loads them. Each
# import comes from Windows (System32, api-ms-win-*), from the shipped C++ runtime, from the player's folder
# ($Stage, checked in turn), or from the driver: vulkan-1.dll for every module (the loader is never shipped),
# nvcuda.dll for the CUDA module alone (cudart is linked statically); any other nv* or cu* DLL would be an
# NVIDIA file to ship, refused. Tried by test-windows-scripts.ps1.
#
#   pwsh tools/release/windows/pe-imports.ps1 <player folder> <module.dll>...
param(
  [Parameter(Mandatory = $true)][string]$Stage,
  [Parameter(Mandatory = $true, ValueFromRemainingArguments = $true)][string[]]$Modules
)
$ErrorActionPreference = "Stop"

$seen = @{}
$queue = [System.Collections.Generic.Queue[string]]::new()
foreach ($module in $Modules) { $queue.Enqueue($module) }
while ($queue.Count -gt 0) {
  $module = $queue.Dequeue()
  $key = [IO.Path]::GetFileName($module).ToLowerInvariant()
  if ($seen.ContainsKey($key)) { continue }
  $seen[$key] = $true
  $cuda = $key -eq "kirari_backend_cuda.dll"
  $dependencies = & dumpbin /dependents $module
  if ($LASTEXITCODE -ne 0) { throw "imports unreadable: $module" }
  $count = 0
  foreach ($line in $dependencies) {
    if ($line -notmatch '^\s+([^\s]+\.dll)\s*$') { continue }
    $name = $Matches[1]
    $count++
    if ($name -match '^nvcuda\.dll$') {
      if ($cuda) { continue }
      throw "$module asks for ${name}: only the CUDA module may import the NVIDIA driver"
    }
    if ($name -match '^(nv|cu)') { throw "$module asks for ${name}: an NVIDIA file, never shipped" }
    if ($name -match '^vulkan-1\.dll$') { continue }
    if ($name -match '^(api-ms-win-|ext-ms-win-)' -or $name -match '^(msvcp140|vcruntime140|concrt140)(_[a-z0-9]+)?\.dll$') { continue }
    if (Test-Path (Join-Path "$env:SystemRoot/System32" $name) -PathType Leaf) { continue }
    $local = Join-Path $Stage $name
    if (Test-Path $local -PathType Leaf) {
      $queue.Enqueue($local)
      continue
    }
    throw "$module asks for $name, missing from the system and the player"
  }
  if ($count -eq 0) { throw "no PE import found: $module" }
  Write-Host "${module}: imports conform ($count)"
}
