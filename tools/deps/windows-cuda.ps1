# The CUDA toolkit (nvcc, runtime, headers) to build the native CUDA module on Windows, at the version of
# tools/release/versions.env, in the given folder. Running it means accepting the CUDA toolkit licence
# (https://docs.nvidia.com/cuda/eula/index.html). Nothing from TensorRT.
#
# The toolkit comes from NVIDIA's redist archives, each checked by its manifest's hash, merged into a single
# folder (bin/, include/, lib/x64/, nvvm/). Under GitHub Actions, CUDA_PATH, CUDACXX and PATH are passed to
# the next steps.
#
#   pwsh tools/deps/windows-cuda.ps1 C:\deps\nvidia
param([Parameter(Mandatory = $true)][string]$Dir)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # Invoke-WebRequest is ten times slower with the progress bar

$Root = (Resolve-Path "$PSScriptRoot/../..").Path
$Pins = Get-Content "$Root/tools/release/versions.env"
function Pinned([string]$Name) {
  $line = $Pins | Select-String -Pattern "^$Name=(\S+)$"
  if (-not $line) { throw "$Name missing from tools/release/versions.env" }
  return $line.Matches[0].Groups[1].Value
}
# Unpacks a .zip. The PATH's "tar" is not safe: with Git for Windows or MSYS before System32, it is GNU tar,
# which does not read zips ("does not look like a tar archive"). Windows' bsdtar, by its path, reads them;
# without it, Expand-Archive.
function Expand-Zip([string]$Zip, [string]$Dest) {
  $bsdtar = Join-Path $env:SystemRoot "System32/tar.exe"
  if (Test-Path $bsdtar) {
    & $bsdtar -xf $Zip -C $Dest
    if ($LASTEXITCODE -ne 0) { throw "extracting $Zip" }
  } else {
    Expand-Archive -LiteralPath $Zip -DestinationPath $Dest -Force
  }
}
$Series = Pinned "CUDA_REDIST_SERIES"
$CudaPinned = Pinned "CUDA_REDIST_VERSION"
$ManifestExpected = Pinned "CUDA_REDIST_MANIFEST_SHA256"

New-Item -ItemType Directory -Force -Path $Dir | Out-Null
$Dir = (Resolve-Path $Dir).Path
$Downloads = Join-Path $Dir "downloads"
New-Item -ItemType Directory -Force -Path $Downloads | Out-Null

# --- The CUDA toolkit: the pinned redistrib_<version>.json manifest (versions.env), by its hash. ---
$Redist = "https://developer.download.nvidia.com/compute/cuda/redist"
if (-not $CudaPinned.StartsWith("$Series.")) { throw "CUDA $CudaPinned outside the $Series series" }
$Cuda = $CudaPinned
$ManifestFile = Join-Path $Downloads "redistrib_$Cuda.json"
Invoke-WebRequest -Uri "$Redist/redistrib_$Cuda.json" -OutFile $ManifestFile -UseBasicParsing
$ManifestSha = (Get-FileHash $ManifestFile -Algorithm SHA256).Hash.ToLower()
if ($ManifestSha -ne $ManifestExpected) { throw "CUDA $Cuda manifest: checksum $ManifestSha, expected $ManifestExpected" }
$Manifest = Get-Content $ManifestFile -Raw | ConvertFrom-Json
Write-Host "CUDA $Cuda (manifest redistrib_$Cuda.json)"

$CudaRoot = Join-Path $Dir "cuda"
Remove-Item -Recurse -Force $CudaRoot -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $CudaRoot | Out-Null
# nvcc and its front end (nvvm, crt), the runtime and the driver (cudart.lib, cuda.lib), CCCL's headers, NVTX
# (header only: the Kirari ranges nsys shows, as on Linux); components missing from a version (crt, nvvm
# separate since CUDA 13) are skipped. A renamed component keeps both its names, the old one first: cuda_cccl
# became cccl.
foreach ($names in @("cuda_nvcc"), @("cuda_crt"), @("libnvvm"), @("cuda_cudart"), @("cuda_cccl", "cccl"), @("cuda_nvtx")) {
  $component = $names | Where-Object { $Manifest.$_ -and $Manifest.$_."windows-x86_64" } | Select-Object -First 1
  if (-not $component) {
    Write-Host "  $($names -join ' or '): not in CUDA $Cuda"
    continue
  }
  $entry = $Manifest.$component
  $archive = $entry."windows-x86_64"
  $file = Join-Path $Downloads (Split-Path $archive.relative_path -Leaf)
  if (-not (Test-Path $file)) { Invoke-WebRequest -Uri "$Redist/$($archive.relative_path)" -OutFile $file -UseBasicParsing }
  $sha = (Get-FileHash $file -Algorithm SHA256).Hash.ToLower()
  if ($sha -ne $archive.sha256) { Remove-Item $file; throw "${component}: checksum $sha, expected $($archive.sha256)" }
  $unpacked = Join-Path $Downloads $component
  Remove-Item -Recurse -Force $unpacked -ErrorAction SilentlyContinue
  New-Item -ItemType Directory -Force -Path $unpacked | Out-Null
  Expand-Zip $file $unpacked
  # Each archive has a root folder <component>-windows-x86_64-<version>-archive.
  $top = Get-ChildItem $unpacked -Directory | Select-Object -First 1
  Copy-Item -Path (Join-Path $top.FullName "*") -Destination $CudaRoot -Recurse -Force
  Write-Host "  $component $($entry.version): $((Get-ChildItem $top.FullName -Name) -join ', ')"
}
$Nvcc = Join-Path $CudaRoot "bin/nvcc.exe"
if (-not (Test-Path $Nvcc)) { throw "nvcc.exe missing from $CudaRoot" }
# nvcc looks for CCCL in include/cccl since CUDA 13, and CMake refuses an imported target (CUDA::cudart) whose
# header folder is missing: CCCL must be there, or flat in include/.
$Include = Join-Path $CudaRoot "include"
$Cccl = Join-Path $Include "cccl"
if (Test-Path (Join-Path $Cccl "cuda/std")) {
  Write-Host "  CCCL: include/cccl"
} elseif (Test-Path (Join-Path $Include "cuda/std")) {
  New-Item -ItemType Directory -Force -Path $Cccl | Out-Null
  Write-Host "  CCCL: flat in include/"
} else {
  Get-ChildItem $Include -Directory -Name | ForEach-Object { Write-Host "  include/$_" }
  throw "CCCL headers (cuda/std) missing from $Include"
}

if ($env:GITHUB_ENV) {
  "CUDA_PATH=$CudaRoot", "CUDACXX=$Nvcc" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
  (Join-Path $CudaRoot "bin"), (Join-Path $CudaRoot "bin/x64") | Out-File -FilePath $env:GITHUB_PATH -Append -Encoding utf8
}
Write-Host "CUDA: $CudaRoot"
