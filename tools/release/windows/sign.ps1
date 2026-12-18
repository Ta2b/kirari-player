# Authenticode signature through Azure Trusted Signing. Without AJP_TS_ENDPOINT, does nothing: the executables
# go out unsigned, as before (SmartScreen: "unknown publisher"). Variables: AJP_TS_ENDPOINT
# (https://<region>.codesigning.azure.net), AJP_TS_ACCOUNT (signing account), AJP_TS_PROFILE (certificate
# profile), and for access AZURE_TENANT_ID, AZURE_CLIENT_ID, AZURE_CLIENT_SECRET (Entra ID application with
# the "Trusted Signing Certificate Profile Signer" role). Usage: pwsh tools/release/windows/sign.ps1 <file or
# folder>... A folder: each .exe and .dll it contains, subfolders included.
param([Parameter(Mandatory = $true, ValueFromRemainingArguments = $true)][string[]]$Paths)
$ErrorActionPreference = "Stop"

if (-not $env:AJP_TS_ENDPOINT) {
  Write-Host "signature : AJP_TS_ENDPOINT absent, exécutables non signés"
  exit 0
}

$files = @(
  foreach ($p in $Paths) {
    if (Test-Path $p -PathType Container) {
      Get-ChildItem $p -Recurse -File -Include *.exe, *.dll | ForEach-Object { $_.FullName }
    } else { (Resolve-Path $p).Path }
  }
)
if (-not $files) { throw "signature : aucun fichier dans $($Paths -join ', ')" }

# The Trusted Signing client (the library signtool loads) comes from NuGet, at a pinned version.
$work = Join-Path ($env:RUNNER_TEMP ?? [IO.Path]::GetTempPath()) "kirari-trusted-signing"
$dlib = Join-Path $work "Microsoft.Trusted.Signing.Client/bin/x64/Azure.CodeSigning.Dlib.dll"
if (-not (Test-Path $dlib)) {
  New-Item -ItemType Directory -Force $work | Out-Null
  nuget install Microsoft.Trusted.Signing.Client -Version 1.0.86 -ExcludeVersion -OutputDirectory $work | Out-Null
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $dlib)) { throw "signature : client Trusted Signing introuvable" }
}
$metadata = Join-Path $work "metadata.json"
@{ Endpoint = $env:AJP_TS_ENDPOINT; CodeSigningAccountName = $env:AJP_TS_ACCOUNT; CertificateProfileName = $env:AJP_TS_PROFILE } |
  ConvertTo-Json | Set-Content -Path $metadata -Encoding utf8NoBOM

$signtool = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\signtool.exe" |
  Sort-Object FullName -Descending | Select-Object -First 1
if (-not $signtool) { throw "signature : signtool introuvable (Windows SDK)" }

# In batches: a Windows command line is limited to 32,767 characters.
for ($i = 0; $i -lt $files.Count; $i += 50) {
  $batch = $files[$i..([Math]::Min($i + 49, $files.Count - 1))]
  & $signtool.FullName sign /fd SHA256 /tr "http://timestamp.acs.microsoft.com" /td SHA256 `
    /dlib $dlib /dmdf $metadata @batch
  if ($LASTEXITCODE -ne 0) { throw "signature : signtool a échoué" }
  & $signtool.FullName verify /pa /q @batch
  if ($LASTEXITCODE -ne 0) { throw "signature : vérification échouée" }
}
Write-Host "signature : $($files.Count) fichiers signés"
