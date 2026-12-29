# Windows package of a version: a single player for all GPUs (same form as package-linux.sh).
#
#   kirari-windows-x64.zip   the player, the Vulkan backend, the native CUDA module (KIRARI_WITH_CUDA=ON: cudart linked
#                            statically, the driver's nvcuda.dll; no NVIDIA file), their DLLs and the models
#                            (models/, unless KIRARI_WITHOUT_MODELS)
#
#   $env:VCPKG_ROOT = "C:\vcpkg"; [$env:KIRARI_WITH_CUDA = "ON"]; [$env:KIRARI_RELEASE_TAG = "v0.2.0"]
#   pwsh tools/release/package-windows.ps1 [output-folder] [-BuildOnly]
#   -BuildOnly: configures and compiles without packaging.
#
# To run from a Visual Studio "x64 Native Tools" prompt (cl.exe in PATH), with the CUDA toolkit of
# tools/deps/windows-cuda.ps1 for the module. vcpkg's DLLs are copied next to the binaries by the build
# (VCPKG_APPLOCAL_DEPS).
param([string]$Out = "", [switch]$BuildOnly)
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path "$PSScriptRoot/../..").Path
if ($Out -eq "") { $Out = Join-Path $Root "build/package" }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path
$Version = (Select-String -Path "$Root/CMakeLists.txt" -Pattern '^  VERSION ([0-9.]+)\r?$').Matches[0].Groups[1].Value
$Tag = if ($env:KIRARI_RELEASE_TAG) { $env:KIRARI_RELEASE_TAG } else { "v$Version" }
$Cuda = if ($env:KIRARI_WITH_CUDA) { $env:KIRARI_WITH_CUDA } else { "OFF" }

$Extra = @()
# vcpkg's build tree elsewhere (a short path: the sources of some ports exceed MSVC's 260 characters under
# build/).
if ($env:KIRARI_VCPKG_BUILDTREES) { $Extra += "-DVCPKG_INSTALL_OPTIONS=--x-buildtrees-root=$env:KIRARI_VCPKG_BUILDTREES" }
# sccache on CI (release-windows.yml): cl.exe's objects reused from one build to the next.
if ($env:KIRARI_COMPILER_LAUNCHER) {
  $Extra += "-DCMAKE_C_COMPILER_LAUNCHER=$env:KIRARI_COMPILER_LAUNCHER", "-DCMAKE_CXX_COMPILER_LAUNCHER=$env:KIRARI_COMPILER_LAUNCHER"
  if ($Cuda -eq "ON") { $Extra += "-DCMAKE_CUDA_COMPILER_LAUNCHER=$env:KIRARI_COMPILER_LAUNCHER" }
}
# A complete package re-enables the tests after a quick release in the same build.
$BuildTests = if ($env:KIRARI_BUILD_TESTS) { $env:KIRARI_BUILD_TESTS } else { "ON" }
$Extra += "-DKIRARI_BUILD_TESTS:BOOL=$BuildTests"
# Triplet without Debug (x64-windows-release): half as many ports to compile on CI.
if ($env:KIRARI_VCPKG_TRIPLET) {
  $Extra += "-DVCPKG_TARGET_TRIPLET=$env:KIRARI_VCPKG_TRIPLET", "-DVCPKG_HOST_TRIPLET=$env:KIRARI_VCPKG_TRIPLET"
}
# A pre-release tag (v0.11.0-rc.1) gives its suffix to the binary: it states the tag's version.
$Suffix = if ($Tag.StartsWith("v$Version-")) { $Tag.Substring("v$Version".Length) } else { "" }
$Build = Join-Path $Root "build/windows-release"
# A shipped build refuses to lose a feature to a missing optional dependency (ImGui's FreeType).
cmake --preset windows-release -S $Root -B $Build -DKIRARI_REQUIRE_OPTIONAL_DEPS=ON "-DKIRARI_WITH_CUDA=$Cuda" "-DKIRARI_VERSION_SUFFIX=$Suffix" @Extra
if ($LASTEXITCODE -ne 0) { throw "configuration" }
cmake --build $Build -- -k 0  # all of MSVC's errors in one pass
if ($LASTEXITCODE -ne 0) { throw "build" }
if ($BuildOnly) { exit 0 }
$cache = Get-Content "$Build/CMakeCache.txt" -Raw

# The player and its modules use the same dynamic spdlog from the vcpkg manifest (std format, not fmt).
function Test-PlayerSpdlog([string]$Copy) {
  $installed = [regex]::Match($cache, '(?m)^VCPKG_INSTALLED_DIR:PATH=([^\r\n]+)').Groups[1].Value
  $triplet = [regex]::Match($cache, '(?m)^VCPKG_TARGET_TRIPLET:STRING=([^\r\n]+)').Groups[1].Value
  if (-not $installed -or $triplet -notmatch '^x64-windows(-release)?$') { return $false }
  $source = Join-Path $installed "$triplet/bin/spdlog.dll"
  foreach ($path in @($source, $Copy)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return $false }
    $file = Get-Item -LiteralPath $path
    if ($file.Length -le 0 -or ($file.Attributes -band [IO.FileAttributes]::ReparsePoint)) { return $false }
  }
  return (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash -ceq (Get-FileHash -LiteralPath $Copy -Algorithm SHA256).Hash
}

# --- The player. ---
$Stage = Join-Path $Out "kirari"
Remove-Item -Recurse -Force $Stage -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $Stage | Out-Null
Copy-Item "$Build/src/app/kirari.exe" $Stage
# A reused Windows build may still contain an old engine; Vulkan and CUDA are copied below.
Copy-Item "$Build/src/app/*.dll" $Stage -Exclude "kirari_backend_*"
Copy-Item "$Root/LICENSE", "$Root/THIRD_PARTY_NOTICES.md" $Stage
Copy-Item (Join-Path $PSScriptRoot "windows/README.txt") $Stage
# The manifest section that updates this copy: the player replaces its files itself (update_install.h), for
# the zip's copy as for the setup's (unins000.exe beside it), whose listed version then follows.
[IO.File]::WriteAllText((Join-Path $Stage "kirari-package.txt"), "windows-x64`n")
Copy-Item "$Build/src/gpu/vulkan/backend/kirari_backend_vulkan.dll" $Stage
Copy-Item "$Build/src/gpu/vulkan/backend/*.dll" $Stage -Exclude "kirari_backend_*" -ErrorAction SilentlyContinue
if (-not (Test-PlayerSpdlog (Join-Path $Stage "spdlog.dll"))) { throw "the player's spdlog.dll is missing or differs from the vcpkg port" }
# Visual Studio's C++ runtime (dynamic CRT, x64-windows-release triplet) is deployed next to kirari.exe. These
# DLLs also serve the modules loaded in the same process.
if (-not $env:VCToolsRedistDir) { throw "VCToolsRedistDir missing: run from an x64 Native Tools prompt (C++ runtime to ship)" }
$crt = Get-ChildItem (Join-Path $env:VCToolsRedistDir "x64") -Directory -Filter "Microsoft.VC*.CRT" | Select-Object -First 1
if (-not $crt) { throw "C++ runtime not found in $env:VCToolsRedistDir\x64" }
Copy-Item "$($crt.FullName)/*.dll" $Stage
foreach ($name in "vcruntime140.dll", "msvcp140.dll") {
  if (-not (Test-Path (Join-Path $Stage $name))) { throw "$name missing from the copied C++ runtime" }
}
# The Vulkan loader comes from the driver (vulkan-1.dll in System32): never shipped.
Remove-Item "$Stage/vulkan-1.dll" -ErrorAction SilentlyContinue
Copy-Item "$Root/data/luts" (Join-Path $Stage "luts") -Recurse
# The licence texts of every vcpkg port of the build (LGPL for FFmpeg, libplacebo and FriBidi, the copyrights
# of the BSD, zlib and MIT libraries), which these licences require next to the binaries: vcpkg installs each
# one as share/<port>/copyright.
$installed = [regex]::Match($cache, '(?m)^VCPKG_INSTALLED_DIR:PATH=([^\r\n]+)').Groups[1].Value
$triplet = [regex]::Match($cache, '(?m)^VCPKG_TARGET_TRIPLET:STRING=([^\r\n]+)').Groups[1].Value
$licences = Join-Path $Stage "licenses"
New-Item -ItemType Directory -Force -Path $licences | Out-Null
$copyrights = @(Get-ChildItem (Join-Path $installed "$triplet/share") -Directory -ErrorAction SilentlyContinue |
  Where-Object { Test-Path (Join-Path $_.FullName "copyright") -PathType Leaf })
if (-not $copyrights) { throw "no licence under $installed/$triplet/share/*/copyright" }
foreach ($port in $copyrights) { Copy-Item (Join-Path $port.FullName "copyright") (Join-Path $licences "$($port.Name).txt") }
Copy-Item "$Root/third_party/theme-icons/LICENSES.txt" (Join-Path $licences "theme-icons.txt")

# --- The native CUDA module, next to kirari.exe (main.cpp looks for it there). Signed with the rest below. ---
$CudaCheck = @("--without-cuda")
$Engines = @(Join-Path $Stage "kirari_backend_vulkan.dll")
if ($Cuda -eq "ON") {
  $module = "$Build/src/gpu/nvidia/kirari_backend_cuda.dll"
  if (-not (Test-Path $module)) { throw "CUDA module missing ($module)" }
  Copy-Item $module $Stage
  $Engines += Join-Path $Stage "kirari_backend_cuda.dll"
  $CudaCheck = @()
}
# Each engine finds all its imports in the package (windows/pe-imports.ps1): the build tree has vcpkg's DLLs
# beside every binary, the package only has what was copied above; only the CUDA module imports nvcuda.dll.
pwsh (Join-Path $PSScriptRoot "windows/pe-imports.ps1") $Stage @Engines
if ($LASTEXITCODE -ne 0) { throw "engine imports refused" }

# --- The shipped SPAN and RIFE models (as on Linux): Git's bash, not WSL's. ---
if (-not $env:KIRARI_WITHOUT_MODELS) {
  $bash = Join-Path $env:ProgramFiles "Git/bin/bash.exe"
  if (-not (Test-Path $bash)) { $bash = "bash" }
  $script = "$Root/tools/release/fetch-models.sh".Replace('\', '/')
  $models = (Join-Path $Stage "models").Replace('\', '/')
  & $bash $script --production $models
  if ($LASTEXITCODE -ne 0) { throw "models" }
}

# Authenticode signature of the player and its DLLs before the archive (no effect without a certificate).
pwsh (Join-Path $PSScriptRoot "windows/sign.ps1") $Stage
if ($LASTEXITCODE -ne 0) { throw "signature" }
# Every file of the package, last: an update removes those a newer package no longer lists (update_swap.h), and
# the setup's uninstaller those an update added (kirari.iss).
$list = Get-ChildItem -Path $Stage -Recurse -File |
  ForEach-Object { [IO.Path]::GetRelativePath($Stage, $_.FullName).Replace('\', '/') } |
  Where-Object { $_ -ne "kirari-files.txt" } | Sort-Object -CaseSensitive
[IO.File]::WriteAllText((Join-Path $Stage "kirari-files.txt"), (($list -join "`n") + "`n"))
# The inventory last, on the files as they ship: it checks kirari-files.txt against them.
$modelCheck = @()
if ($env:KIRARI_WITHOUT_MODELS) { $modelCheck += "--without-models" }
python "$PSScriptRoot/check-production-package.py" --stage $Stage windows @modelCheck @CudaCheck
if ($LASTEXITCODE -ne 0) { throw "production inventory refused" }
Compress-Archive -Path $Stage -DestinationPath (Join-Path $Out "kirari-windows-x64.zip") -Force
Get-ChildItem $Out -File | Where-Object { $_.Name -like "kirari-*" -and $_.Extension -ne ".txt" } | ForEach-Object {
  "$((Get-FileHash $_ -Algorithm SHA256).Hash.ToLower())  $($_.Name)"
} | Set-Content -Path (Join-Path $Out "SHA256SUMS-windows.txt") -Encoding utf8NoBOM
Write-Host "Packages: $Out"
