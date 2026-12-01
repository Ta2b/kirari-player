# Essaie attach-nvidia-windows.ps1 sans réseau ni GPU, sur des archives fabriquées (C28-12) : la liste blanche
# « aucun fichier de NVIDIA dans nos archives » est essayée pour Windows comme check-engine-archive.sh l'est pour
# Linux. Chaque cas refusé doit l'être pour sa raison, pas parce que le script plante.
#
#   pwsh tools/release/test-windows-scripts.ps1
$ErrorActionPreference = "Stop"
$script = Join-Path $PSScriptRoot "attach-nvidia-windows.ps1"
$work = Join-Path ([System.IO.Path]::GetTempPath()) "kirari-win-scripts-$([guid]::NewGuid())"
New-Item -ItemType Directory -Path $work | Out-Null
$fail = $false
$env:KIRARI_RELEASE_REPO = "o/r"

# Un dossier de paquet : l'archive du moteur avec les fichiers donnés, et l'engines.lock qui la décrit.
function New-Package([string]$Name, [string[]]$Files, [switch]$NoBuilder) {
  $dir = Join-Path $work $Name
  $content = Join-Path $dir "contenu"
  New-Item -ItemType Directory -Path $content -Force | Out-Null
  foreach ($file in $Files) { Set-Content -Path (Join-Path $content $file) -Value "x" }
  $archive = Join-Path $dir "kirari-engine-tensorrt-windows-x64.tar.gz"
  tar -C $content -czf $archive .
  if ($LASTEXITCODE -ne 0) { throw "tar a échoué pour $Name" }
  $sha = (Get-FileHash $archive -Algorithm SHA256).Hash.ToLower()
  $size = (Get-Item $archive).Length
  $url = "https://github.com/o/r/releases/download/v1.0.0/kirari-engine-tensorrt-windows-x64.tar.gz"
  $version = (Select-String -Path "$PSScriptRoot/versions.env" -Pattern '^TENSORRT_LIBS_VERSION=(.+)$').Matches[0].Groups[1].Value
  Set-Content -Path (Join-Path $dir "engines.lock") -Value @(
    "version = 1", "", "[[engine]]", 'id = "tensorrt"', 'platform = "windows"', "url = `"$url`"", "sha256 = `"$sha`"",
    "size = $size", "version = `"$version`"")
  if (-not $NoBuilder) {
    Add-Content -Path (Join-Path $dir "engines.lock") -Value (@("") + (Get-Content "$PSScriptRoot/nvidia-vendor/tensorrt-windows-x64.lock"))
  }
  return $dir
}

# $Want : 0 attendu réussi, 1 attendu refusé avec $Message dans la sortie.
function Expect([int]$Want, [string]$What, [string]$Message, [string]$Dir) {
  $output = (& pwsh -NoProfile -File $script $Dir "v1.0.0" 2>&1 | Out-String)
  $got = if ($LASTEXITCODE -eq 0) { 0 } else { 1 }
  if ($got -ne $Want) {
    Write-Host "ÉCHEC : $What (code attendu $Want)"; Write-Host $output; $script:fail = $true
  } elseif ($Want -eq 1 -and -not $output.Contains($Message)) {
    Write-Host "ÉCHEC : $What : refusé, mais pas pour « $Message »"; Write-Host $output; $script:fail = $true
  } else { Write-Host "ok : $What" }
}

# Le vrai script de paquet TensorRT, sur un build synthétique : les outils de construction et le
# catalogue NVIDIA sont doublés, mais le contrôle PE, les fichiers app-local et l'archive sont réels.
function Expect-PlayerDependency([string]$Name, [string]$Import, [string]$Mode, [int]$Want) {
  $fixture = Join-Path $work "dependency-$Name"
  $release = Join-Path $fixture "tools/release"
  $build = Join-Path $fixture "build/windows-release-tensorrt"
  $backend = Join-Path $build "src/gpu/cuda/backend"
  $installed = Join-Path $build "vcpkg_installed"
  $bin = Join-Path $installed "x64-windows-release/bin"
  $system = Join-Path $fixture "system"
  $out = Join-Path $fixture "out"
  New-Item -ItemType Directory -Force -Path $release, "$release/nvidia-vendor", $backend, $bin, "$system/System32" | Out-Null
  Copy-Item "$PSScriptRoot/package-windows.ps1" $release
  Set-Content "$fixture/CMakeLists.txt" '  VERSION 1.0.0'
  $trtexec = Join-Path $fixture "trtexec.exe"
  Set-Content $trtexec "constructeur fixture"
  $sha = (Get-FileHash $trtexec -Algorithm SHA256).Hash.ToLower()
  $version = (Select-String -Path "$PSScriptRoot/versions.env" -Pattern '^TENSORRT_LIBS_VERSION=(.+)$').Matches[0].Groups[1].Value
  Set-Content "$release/versions.env" @("TENSORRT_WINDOWS_BUILDER_SHA256=$sha", "TENSORRT_LIBS_VERSION=$version")
  Set-Content "$release/nvidia-vendor/tensorrt-windows-x64.lock" @('name = "trtexec.exe"', "sha256 = `"$sha`"")
  Set-Content "$backend/kirari_backend_tensorrt.dll" $sha
  Set-Content "$system/System32/kernel32.dll" "système"
  Set-Content "$build/CMakeCache.txt" @("KIRARI_TRTEXEC_PACKAGED:INTERNAL=$trtexec",
    "VCPKG_INSTALLED_DIR:PATH=$installed", 'VCPKG_TARGET_TRIPLET:STRING=x64-windows-release')
  if ($Mode -notin @("sans-source", "mauvais-triplet", "system-only")) { Set-Content (Join-Path $bin $Import) "vcpkg" }
  if ($Mode -eq "mauvais-triplet") {
    New-Item -ItemType Directory -Force -Path "$installed/x64-windows/bin" | Out-Null
    Set-Content "$installed/x64-windows/bin/$Import" "vcpkg"
  }
  if ($Mode -notin @("sans-copie", "system-only")) {
    $bytes = if ($Mode -eq "copie-differente") { "autres octets" } else { "vcpkg" }
    Set-Content (Join-Path $backend $Import) $bytes
  }
  if ($Mode -eq "system-only") { Set-Content "$system/System32/$Import" "autre DLL" }
  function cmake { $global:LASTEXITCODE = 0 }
  function python { $global:LASTEXITCODE = 0 }
  function pwsh { $global:LASTEXITCODE = 0 }
  function dumpbin {
    $global:LASTEXITCODE = 0
    if ($args[-1] -like '*kirari_backend_tensorrt.dll') { "    $Import" } else { "    kernel32.dll" }
  }
  $oldCuda = $env:KIRARI_WITH_CUDA
  $oldSystem = $env:SystemRoot
  $oldBundle = $env:KIRARI_NVIDIA_BUNDLE
  $oldPrebuilt = $env:KIRARI_PREBUILT_BUNDLE_DIR
  $output = ""
  $got = 0
  try {
    $env:KIRARI_WITH_CUDA = "ON"
    $env:SystemRoot = $system
    $env:KIRARI_NVIDIA_BUNDLE = $null
    $env:KIRARI_PREBUILT_BUNDLE_DIR = $null
    $output = (& "$release/package-windows.ps1" $out -TensorRtOnly 2>&1 | Out-String)
  } catch {
    $output += ($_ | Out-String)
    $got = 1
  } finally {
    $env:KIRARI_WITH_CUDA = $oldCuda
    $env:SystemRoot = $oldSystem
    $env:KIRARI_NVIDIA_BUNDLE = $oldBundle
    $env:KIRARI_PREBUILT_BUNDLE_DIR = $oldPrebuilt
  }
  if ($got -ne $Want -or ($Want -eq 1 -and -not $output.Contains("demande $Import absent du système"))) {
    Write-Host "ÉCHEC : import $Name (code attendu $Want)"; Write-Host $output; $script:fail = $true
  } elseif ($Want -eq 0) {
    $archive = Join-Path $out "kirari-engine-tensorrt-windows-x64.tar.gz"
    $members = @(tar -tzf $archive | Where-Object { $_ -match '\.dll$' })
    if ($LASTEXITCODE -ne 0 -or $members.Count -ne 1 -or $members[0] -notmatch '(^|/)kirari_backend_tensorrt\.dll$') {
      Write-Host "ÉCHEC : import $Name a ajouté une DLL à l'archive moteur"; $script:fail = $true
    } else { Write-Host "ok : import $Name, archive moteur module seul" }
  } else { Write-Host "ok : import $Name refusé" }
}

try {
  Expect 0 "archive du moteur : module seul, constructeur dans le lock" "" (New-Package "sain" @("kirari_backend_tensorrt.dll"))
  Expect 1 "archive du moteur : une bibliothèque de NVIDIA en plus est refusée" "autre chose que notre module" `
    (New-Package "intrus" @("kirari_backend_tensorrt.dll", "nvinfer_10.dll"))
  Expect 1 "archive du moteur : trtexec.exe livré est refusé" "autre chose que notre module" `
    (New-Package "trtexec" @("kirari_backend_tensorrt.dll", "trtexec.exe"))
  Expect 1 "archive du moteur : constructeur absent du lock" "constructeur trtexec.exe absent" `
    (New-Package "sans-trtexec" @("kirari_backend_tensorrt.dll") -NoBuilder)
  Expect 1 "archive du moteur : module absent est refusé" "module kirari_backend_tensorrt est absent" (New-Package "sans-module" @())
  Expect-PlayerDependency "spdlog-sain" "spdlog.dll" "sain" 0
  Expect-PlayerDependency "spdlog-sans-source" "spdlog.dll" "sans-source" 1
  Expect-PlayerDependency "spdlog-sans-copie" "spdlog.dll" "sans-copie" 1
  Expect-PlayerDependency "spdlog-different" "spdlog.dll" "copie-differente" 1
  Expect-PlayerDependency "spdlog-mauvais-triplet" "spdlog.dll" "mauvais-triplet" 1
  Expect-PlayerDependency "spdlog-system-only" "spdlog.dll" "system-only" 1
  Expect-PlayerDependency "fmt-non-autorise" "fmt.dll" "sain" 1
} finally {
  Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
# Le dernier cas attendu refusé laisse $LASTEXITCODE à 1 : sans « exit 0 », pwsh -command rendrait ce code
# et l'étape échouerait alors que tous les cas sont passés.
if ($fail) { exit 1 }
exit 0
