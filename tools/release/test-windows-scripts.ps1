# Tries windows/pe-imports.ps1 without network or GPU, on fabricated modules: the engines of the Windows
# archive find every import in the system or the package, and the rule "no NVIDIA file in our archives" holds
# for the CUDA module. dumpbin is stubbed; each refused case must be refused for its reason, not because the
# script crashes.
#
#   pwsh tools/release/test-windows-scripts.ps1
$ErrorActionPreference = "Stop"
$script = Join-Path $PSScriptRoot "windows/pe-imports.ps1"
$work = Join-Path ([System.IO.Path]::GetTempPath()) "kirari-win-scripts-$([guid]::NewGuid())"
$fake = Join-Path $work "bin"
$fixtures = Join-Path $work "imports"
$system = Join-Path $work "system"
$stage = Join-Path $work "kirari"
New-Item -ItemType Directory -Path $fake, $fixtures, "$system/System32", $stage | Out-Null
$fail = $false
# The stubbed dumpbin returns, like /dependents, the imports listed for the file's name in $fixtures
# (comma-separated); a file without a fixture has no import.
Set-Content (Join-Path $fake "dumpbin.ps1") @(
  '$global:LASTEXITCODE = 0',
  "`$list = Join-Path '$fixtures' ([IO.Path]::GetFileName(`$args[1]))",
  'if (Test-Path $list) { foreach ($name in ((Get-Content -Raw $list).Trim() -split ",")) { if ($name) { "    $name" } } }')
Set-Content "$system/System32/kernel32.dll" "system"
Set-Content "$stage/spdlog.dll" "vcpkg"
Set-Content "$stage/onnx.dll" "vcpkg"
$cuda = Join-Path $stage "kirari_backend_cuda.dll"
$vulkan = Join-Path $stage "kirari_backend_vulkan.dll"
Set-Content $cuda "module"
Set-Content $vulkan "module"

# $Want: 0 expected to pass, 1 expected to be refused with $Message in the output. $Imports maps a file name to
# its imports.
function Expect([int]$Want, [string]$What, [string]$Message, [hashtable]$Imports, [string[]]$Modules) {
  Get-ChildItem $fixtures | Remove-Item
  foreach ($name in $Imports.Keys) { Set-Content (Join-Path $fixtures $name) $Imports[$name] }
  $oldPath = $env:PATH
  $oldSystem = $env:SystemRoot
  try {
    $env:PATH = "$fake$([System.IO.Path]::PathSeparator)$oldPath"
    $env:SystemRoot = $system
    $output = (& pwsh -NoProfile -File $script $stage @Modules 2>&1 | Out-String)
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

$base = "kernel32.dll,VCRUNTIME140.dll,msvcp140.dll,api-ms-win-crt-runtime-l1-1-0.dll"
$conform = @{ "spdlog.dll" = $base; "onnx.dll" = $base }
try {
  Expect 0 "CUDA module: driver, system, C++ runtime and the player's spdlog" "" `
  ($conform + @{ "kirari_backend_cuda.dll" = "nvcuda.dll,$base,spdlog.dll" }) @($cuda)
  Expect 1 "CUDA module: dynamic cudart refused" "an NVIDIA file" @{ "kirari_backend_cuda.dll" = "nvcuda.dll,cudart64_13.dll" } @($cuda)
  Expect 1 "CUDA module: TensorRT refused" "an NVIDIA file" @{ "kirari_backend_cuda.dll" = "nvcuda.dll,nvinfer_11.dll" } @($cuda)
  Expect 1 "CUDA module: DLL not found refused" "missing from the system and the player" `
    @{ "kirari_backend_cuda.dll" = "nvcuda.dll,fmt.dll" } @($cuda)
  Expect 1 "CUDA module: no import read" "no PE import" @{} @($cuda)
  Expect 0 "Vulkan module: the driver's loader, the system and the player's DLLs" "" `
  ($conform + @{ "kirari_backend_vulkan.dll" = "vulkan-1.dll,$base,spdlog.dll,onnx.dll"; "kirari_backend_cuda.dll" = "nvcuda.dll,spdlog.dll" }) `
    @($vulkan, $cuda)
  Expect 1 "Vulkan module: DLL not found refused" "missing from the system and the player" `
    ($conform + @{ "kirari_backend_vulkan.dll" = "vulkan-1.dll,$base,fmt.dll" }) @($vulkan)
  Expect 1 "Vulkan module: nvcuda.dll refused outside the CUDA module" "only the CUDA module" `
    ($conform + @{ "kirari_backend_vulkan.dll" = "nvcuda.dll,$base" }) @($vulkan)
  Expect 1 "Vulkan module: a missing import of a player DLL it loads refused" "onnx.dll asks for protobuf.dll" `
    @{ "spdlog.dll" = $base; "onnx.dll" = "$base,protobuf.dll"; "kirari_backend_vulkan.dll" = "vulkan-1.dll,onnx.dll" } @($vulkan)
} finally {
  Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
# The installer's versions: a prerelease keeps its suffix for the user, never in the version resource, which
# ISCC refuses unless it is dotted numbers.
$versionWork = Join-Path ([System.IO.Path]::GetTempPath()) "kirari-setup-version-$([guid]::NewGuid())"
New-Item -ItemType Directory -Path $versionWork | Out-Null
try {
  $lists = Join-Path $versionWork "CMakeLists.txt"
  Set-Content $lists "project(kirari`n  VERSION 1.2.3`n  LANGUAGES CXX)"
  $setupVersion = Join-Path $PSScriptRoot "windows/setup-version.ps1"
  foreach ($case in @(@("v1.2.3-rc.1", "1.2.3-rc.1"), @("v1.2.3", "1.2.3"), @("", "1.2.3"))) {
    $got = @(& pwsh -NoProfile -File $setupVersion -Tag $case[0] -CMakeLists $lists)
    $want = @("/DAppVer=$($case[1])", "/DAppVerNum=1.2.3")
    if (($got -join "|") -ne ($want -join "|")) {
      Write-Host "FAIL: setup versions for tag '$($case[0])': $($got -join ' ')"; $fail = $true
    } else { Write-Host "ok: setup versions for tag '$($case[0])'" }
  }
  $iss = Get-Content (Join-Path $PSScriptRoot "windows/kirari.iss") -Raw
  if ($iss -notmatch '(?m)^VersionInfoVersion=\{#AppVerNum\}\r?$') {
    Write-Host "FAIL: kirari.iss gives VersionInfoVersion something else than AppVerNum"; $fail = $true
  } else { Write-Host "ok: kirari.iss gives VersionInfoVersion the numeric version" }
  # Inno Setup names the program "<AppName> version <AppVersion>" by default, a version the player's own
  # updates would leave behind.
  if ($iss -notmatch '(?m)^UninstallDisplayName=Kirari Player\r?$') {
    Write-Host "FAIL: kirari.iss lists the player under a name that holds its version"; $fail = $true
  } else { Write-Host "ok: kirari.iss lists the player without its version in the name" }
  if ($iss -match '(?m)^UsePreviousAppDir=no') {
    Write-Host "FAIL: kirari.iss forgets the folder of the previous installation"; $fail = $true
  } else { Write-Host "ok: kirari.iss keeps the folder of the previous installation" }
} finally {
  Remove-Item -Recurse -Force $versionWork -ErrorAction SilentlyContinue
}
# The last case expected to be refused leaves $LASTEXITCODE at 1: without "exit 0", pwsh -command would return
# that code and the step would fail even though all cases passed.
if ($fail) { exit 1 }
exit 0
