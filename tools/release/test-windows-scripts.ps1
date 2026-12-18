# Tries windows/cuda-imports.ps1 without network or GPU, on a fabricated module: the rule "no NVIDIA file in
# our archives" is tried for the CUDA module shipped in the Windows archive. dumpbin is stubbed; each refused
# case must be refused for its reason, not because the script crashes.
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
# The stubbed dumpbin returns the imports of FIXTURE_IMPORTS (comma-separated), like /dependents.
Set-Content (Join-Path $fake "dumpbin.ps1") @(
  '$global:LASTEXITCODE = 0',
  'foreach ($name in ($env:FIXTURE_IMPORTS -split ",")) { if ($name) { "    $name" } }')
Set-Content "$system/System32/kernel32.dll" "system"
Set-Content "$stage/spdlog.dll" "vcpkg"
$module = Join-Path $stage "kirari_backend_cuda.dll"
Set-Content $module "module"

# $Want: 0 expected to pass, 1 expected to be refused with $Message in the output.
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
    Write-Host "FAIL: $What (expected code $Want)"; Write-Host $output; $script:fail = $true
  } elseif ($Want -eq 1 -and -not $output.Contains($Message)) {
    Write-Host "FAIL: ${What}: refused, but not for '$Message'"; Write-Host $output; $script:fail = $true
  } else { Write-Host "ok: $What" }
}

try {
  Expect 0 "CUDA module: driver, system, C++ runtime and the player's spdlog" "" `
    "nvcuda.dll,kernel32.dll,VCRUNTIME140.dll,msvcp140.dll,api-ms-win-crt-runtime-l1-1-0.dll,spdlog.dll"
  Expect 1 "CUDA module: dynamic cudart refused" "an NVIDIA file" "nvcuda.dll,cudart64_13.dll"
  Expect 1 "CUDA module: TensorRT refused" "an NVIDIA file" "nvcuda.dll,nvinfer_11.dll"
  Expect 1 "CUDA module: DLL not found refused" "missing from the system and the player" "nvcuda.dll,fmt.dll"
  Expect 1 "CUDA module: no import read" "no PE import" ""
} finally {
  Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
# The last case expected to be refused leaves $LASTEXITCODE at 1: without "exit 0", pwsh -command would return
# that code and the step would fail even though all cases passed.
if ($fail) { exit 1 }
exit 0
