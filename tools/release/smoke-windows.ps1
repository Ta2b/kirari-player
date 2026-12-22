# Runs the Windows package as the user will receive it, before it is attached then signed: the zip extracted
# into a clean folder, kirari.exe answers (--help: a missing DLL prevents it from starting); then the
# installer, installed silently into a new folder, the installed kirari.exe answers, and uninstalling removes
# the folder. No snapshot: the runner has no software Vulkan.
#
#   pwsh tools/release/smoke-windows.ps1 <kirari-windows-x64.zip> [kirari-windows-x64-setup.exe] [-InventoryOnly]
#
# -InventoryOnly (the quick release) runs the same trials: they take seconds, and a quick release is signed
# and becomes "latest" like any other.
param(
  [Parameter(Mandatory = $true)][string]$Zip,
  [string]$Setup,
  [switch]$InventoryOnly
)
$ErrorActionPreference = "Stop"
$work = Join-Path ([IO.Path]::GetTempPath()) "kirari-smoke-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Force -Path $work | Out-Null

function Test-Start([string]$Exe, [string]$What) {
  if (-not (Test-Path $Exe)) { throw "${What}: kirari.exe missing ($Exe)" }
  & $Exe --help | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "${What}: kirari.exe --help returned code $LASTEXITCODE (missing DLL?)" }
  Write-Host "${What}: kirari.exe --help ok"
}

try {
  python "$PSScriptRoot/check-production-package.py" --archive $Zip windows
  if ($LASTEXITCODE -ne 0) { throw "ZIP inventory refused" }
  $portable = Join-Path $work "zip"
  Expand-Archive -Path $Zip -DestinationPath $portable
  $exe = Get-ChildItem $portable -Recurse -Filter kirari.exe | Select-Object -First 1
  if (-not $exe) { throw "${Zip}: no kirari.exe" }
  Test-Start $exe.FullName "zip"

  if ($Setup) {
    $dir = Join-Path $work "installed"
    $log = Join-Path $work "setup.log"
    $p = Start-Process -FilePath $Setup -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CURRENTUSER", "/DIR=`"$dir`"", "/LOG=`"$log`"" -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "installer: code $($p.ExitCode) (log: $log)" }
    python "$PSScriptRoot/check-production-package.py" --stage $dir windows
    if ($LASTEXITCODE -ne 0) { throw "installation inventory refused" }
    Test-Start (Join-Path $dir "kirari.exe") "installer"
    # An update by the setup, without /DIR: it lands in the folder the user chose, not in the default one.
    $default = Join-Path $env:LOCALAPPDATA "Programs\Kirari Player"
    $hadDefault = Test-Path $default
    $p = Start-Process -FilePath $Setup -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CURRENTUSER", "/LOG=`"$log.update`"" -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "installer over the installation: code $($p.ExitCode) (log: $log.update)" }
    if (-not $hadDefault -and (Test-Path $default)) { throw "installer over the installation: installed in $default, not in $dir" }
    if (-not (Test-Path (Join-Path $dir "kirari.exe"))) { throw "installer over the installation: kirari.exe missing from $dir" }
    $uninstall = Get-ChildItem $dir -Filter "unins*.exe" | Select-Object -First 1
    if (-not $uninstall) { throw "installer: no uninstaller in $dir" }
    $p = Start-Process -FilePath $uninstall.FullName -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART" -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "uninstall: code $($p.ExitCode)" }
    # The uninstaller removes itself, then the folder, a moment after it exits.
    for ($i = 0; $i -lt 20 -and (Test-Path $dir); $i++) { Start-Sleep -Milliseconds 500 }
    if (Test-Path $dir) {
      $left = (Get-ChildItem $dir -Recurse -File | ForEach-Object { $_.FullName.Substring($dir.Length + 1) }) -join ", "
      throw "uninstall: $dir stayed ($left)"
    }
    Write-Host "installer: installed, launched, uninstalled"
  }
} finally {
  Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
