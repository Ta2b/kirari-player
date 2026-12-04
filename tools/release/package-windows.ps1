# Paquet Windows d'une version : un seul lecteur pour tous les GPU (même forme que package-linux.sh).
#
#   kirari-windows-x64.zip   le lecteur, le backend Vulkan, le module CUDA natif (KIRARI_WITH_CUDA=ON : cudart lié
#                            en statique, nvcuda.dll du pilote ; aucun fichier de NVIDIA), leurs DLL et les modèles
#                            (models/, sauf KIRARI_WITHOUT_MODELS)
#
#   $env:VCPKG_ROOT = "C:\vcpkg"; [$env:KIRARI_WITH_CUDA = "ON"]; [$env:KIRARI_RELEASE_TAG = "v0.2.0"]
#   pwsh tools/release/package-windows.ps1 [dossier-de-sortie] [-BuildOnly]
#   -BuildOnly : configure et compile sans empaqueter.
#
# À lancer depuis une invite « x64 Native Tools » de Visual Studio (cl.exe dans le PATH), avec le kit CUDA de
# tools/deps/windows-cuda.ps1 pour le module. Les DLL de vcpkg sont copiées à côté des binaires par la construction
# (VCPKG_APPLOCAL_DEPS).
param([string]$Out = "", [switch]$BuildOnly)
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path "$PSScriptRoot/../..").Path
if ($Out -eq "") { $Out = Join-Path $Root "build/package" }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path
$Version = (Select-String -Path "$Root/CMakeLists.txt" -Pattern '^  VERSION ([0-9.]+)$').Matches[0].Groups[1].Value
$Tag = if ($env:KIRARI_RELEASE_TAG) { $env:KIRARI_RELEASE_TAG } else { "v$Version" }
$Cuda = if ($env:KIRARI_WITH_CUDA) { $env:KIRARI_WITH_CUDA } else { "OFF" }

$Extra = @()
# Arbre de construction de vcpkg ailleurs (un chemin court : les sources de certains ports
# dépassent les 260 caractères de MSVC sous build/).
if ($env:KIRARI_VCPKG_BUILDTREES) { $Extra += "-DVCPKG_INSTALL_OPTIONS=--x-buildtrees-root=$env:KIRARI_VCPKG_BUILDTREES" }
# Un build réutilisé peut avoir servi à un essai CUTLASS. Rétablir le défaut Windows à chaque appel.
if ($Cuda -eq "ON") {
  # Le SPAN FP8 (noyaux CUTLASS) est livré sous Windows comme sous Linux.
  $SpanFp8 = if ($env:KIRARI_WITH_SPAN_FP8) { $env:KIRARI_WITH_SPAN_FP8 } else { "ON" }
  # Le SPAN FP16 natif, comme sous Linux ; sa parité au chargement en est le filet sous MSVC.
  $SpanFp16 = if ($env:KIRARI_WITH_SPAN_FP16) { $env:KIRARI_WITH_SPAN_FP16 } else { "ON" }
  $Extra += "-DKIRARI_WITH_SPAN_FP8:BOOL=$SpanFp8", "-DKIRARI_WITH_SPAN_FP16:STRING=$SpanFp16"
}
# sccache sur la CI (release-windows.yml) : les objets de cl.exe repris d'une construction à l'autre.
if ($env:KIRARI_COMPILER_LAUNCHER) {
  $Extra += "-DCMAKE_C_COMPILER_LAUNCHER=$env:KIRARI_COMPILER_LAUNCHER", "-DCMAKE_CXX_COMPILER_LAUNCHER=$env:KIRARI_COMPILER_LAUNCHER"
  if ($Cuda -eq "ON") { $Extra += "-DCMAKE_CUDA_COMPILER_LAUNCHER=$env:KIRARI_COMPILER_LAUNCHER" }
}
# Un paquet complet réactive les tests après une release rapide dans le même build.
$BuildTests = if ($env:KIRARI_BUILD_TESTS) { $env:KIRARI_BUILD_TESTS } else { "ON" }
$Extra += "-DKIRARI_BUILD_TESTS:BOOL=$BuildTests"
# Triplet sans Debug (x64-windows-release) : la moitié des ports à compiler sur la CI.
if ($env:KIRARI_VCPKG_TRIPLET) {
  $Extra += "-DVCPKG_TARGET_TRIPLET=$env:KIRARI_VCPKG_TRIPLET", "-DVCPKG_HOST_TRIPLET=$env:KIRARI_VCPKG_TRIPLET"
}
# Une étiquette de préversion (v0.11.0-rc.1) donne son suffixe au binaire : il dit la version de l'étiquette (A26-04).
$Suffix = if ($Tag.StartsWith("v$Version-")) { $Tag.Substring("v$Version".Length) } else { "" }
$Build = Join-Path $Root "build/windows-release"
cmake --preset windows-release -S $Root -B $Build "-DKIRARI_WITH_CUDA=$Cuda" "-DKIRARI_VERSION_SUFFIX=$Suffix" @Extra
if ($LASTEXITCODE -ne 0) { throw "configuration" }
cmake --build $Build -- -k 0  # toutes les erreurs de MSVC en une passe
if ($LASTEXITCODE -ne 0) { throw "construction" }
if ($BuildOnly) { exit 0 }
$cache = Get-Content "$Build/CMakeCache.txt" -Raw

# Le lecteur et ses modules utilisent le même spdlog dynamique du manifeste vcpkg (format std, pas fmt).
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

# --- Le lecteur. ---
$Stage = Join-Path $Out "kirari"
Remove-Item -Recurse -Force $Stage -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $Stage | Out-Null
Copy-Item "$Build/src/app/kirari.exe" $Stage
# Un build Windows réutilisé peut encore contenir un ancien moteur ; Vulkan et CUDA sont copiés ci-dessous.
Copy-Item "$Build/src/app/*.dll" $Stage -Exclude "kirari_backend_*"
Copy-Item "$Root/LICENSE", "$Root/THIRD_PARTY_NOTICES.md" $Stage
Copy-Item (Join-Path $PSScriptRoot "windows/LISEZMOI.txt") $Stage
Copy-Item "$Build/src/gpu/vulkan/backend/kirari_backend_vulkan.dll" $Stage
Copy-Item "$Build/src/gpu/vulkan/backend/*.dll" $Stage -Exclude "kirari_backend_*" -ErrorAction SilentlyContinue
if (-not (Test-PlayerSpdlog (Join-Path $Stage "spdlog.dll"))) { throw "spdlog.dll du lecteur absent ou différent du port vcpkg" }
# Le runtime C++ de Visual Studio (CRT dynamique, triplet x64-windows-release) est déployé à côté de
# kirari.exe. Ces DLL servent aussi aux modules chargés dans le même processus (C51-05).
if (-not $env:VCToolsRedistDir) { throw "VCToolsRedistDir absent : lancer depuis une invite x64 Native Tools (runtime C++ à livrer)" }
$crt = Get-ChildItem (Join-Path $env:VCToolsRedistDir "x64") -Directory -Filter "Microsoft.VC*.CRT" | Select-Object -First 1
if (-not $crt) { throw "runtime C++ introuvable dans $env:VCToolsRedistDir\x64" }
Copy-Item "$($crt.FullName)/*.dll" $Stage
foreach ($name in "vcruntime140.dll", "msvcp140.dll") {
  if (-not (Test-Path (Join-Path $Stage $name))) { throw "$name absent du runtime C++ copié" }
}
# Le chargeur Vulkan vient du pilote (vulkan-1.dll dans System32) : jamais livré.
Remove-Item "$Stage/vulkan-1.dll" -ErrorAction SilentlyContinue
Copy-Item "$Root/data/luts" (Join-Path $Stage "luts") -Recurse

# --- Le module CUDA natif, à côté de kirari.exe (main.cpp le cherche là). ---
# Il n'importe de NVIDIA que nvcuda.dll, du pilote (windows/cuda-imports.ps1). Signé avec le reste ci-dessous.
$CudaCheck = @("--without-cuda")
if ($Cuda -eq "ON") {
  $module = "$Build/src/gpu/nvidia/kirari_backend_tensorrt.dll"
  if (-not (Test-Path $module)) { throw "module CUDA absent ($module)" }
  Copy-Item $module $Stage
  $module = Join-Path $Stage "kirari_backend_tensorrt.dll"
  pwsh (Join-Path $PSScriptRoot "windows/cuda-imports.ps1") $module $Stage
  if ($LASTEXITCODE -ne 0) { throw "importations du module CUDA refusées" }
  $CudaCheck = @()
}

# --- Les modèles SPAN et RIFE livrés (comme sous Linux) : le bash de Git, pas celui de WSL. ---
if (-not $env:KIRARI_WITHOUT_MODELS) {
  $bash = Join-Path $env:ProgramFiles "Git/bin/bash.exe"
  if (-not (Test-Path $bash)) { $bash = "bash" }
  $script = "$Root/tools/release/fetch-models.sh".Replace('\', '/')
  $models = (Join-Path $Stage "models").Replace('\', '/')
  & $bash $script --production $models
  if ($LASTEXITCODE -ne 0) { throw "modèles" }
}

$modelCheck = @()
if ($env:KIRARI_WITHOUT_MODELS) { $modelCheck += "--without-models" }
python "$PSScriptRoot/check-production-package.py" --stage $Stage windows @modelCheck @CudaCheck
if ($LASTEXITCODE -ne 0) { throw "inventaire de production refusé" }

# Signature Authenticode du lecteur et de ses DLL avant l'archive (P7.1 ; sans effet sans certificat).
pwsh (Join-Path $PSScriptRoot "windows/sign.ps1") $Stage
if ($LASTEXITCODE -ne 0) { throw "signature" }
Compress-Archive -Path $Stage -DestinationPath (Join-Path $Out "kirari-windows-x64.zip") -Force
Get-ChildItem $Out -File | Where-Object { $_.Name -like "kirari-*" -and $_.Extension -ne ".txt" } | ForEach-Object {
  "$((Get-FileHash $_ -Algorithm SHA256).Hash.ToLower())  $($_.Name)"
} | Set-Content -Path (Join-Path $Out "SHA256SUMS-windows.txt") -Encoding utf8NoBOM
Write-Host "Paquets : $Out"
