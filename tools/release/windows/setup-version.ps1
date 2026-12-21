# The two versions the installer receives: AppVer, shown to the user, whole (0.14.0-rc.1 for a prerelease, like
# the binary), and AppVerNum, the setup file's version resource, which Inno Setup only accepts as dotted numbers.
#
#   pwsh tools/release/windows/setup-version.ps1 [-Tag v0.14.0-rc.1] [-CMakeLists CMakeLists.txt]
#
# Prints "/DAppVer=…" and "/DAppVerNum=…", one per line, for ISCC.
param([string]$Tag = "", [string]$CMakeLists = (Join-Path $PSScriptRoot "../../../CMakeLists.txt"))
$ErrorActionPreference = "Stop"
$version = [regex]::Match((Get-Content $CMakeLists -Raw), '(?m)^  VERSION ([0-9.]+)\r?$').Groups[1].Value
if (-not $version) { throw "version not found in $CMakeLists" }
$numeric = $version
if ($Tag -and $Tag.StartsWith("v$version-")) { $version = $Tag.Substring(1) }
if ($numeric -notmatch '^[0-9]+(\.[0-9]+){0,3}$') { throw "not a numeric version: $numeric" }
"/DAppVer=$version"
"/DAppVerNum=$numeric"
