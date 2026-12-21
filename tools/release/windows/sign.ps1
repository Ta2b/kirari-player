# Authenticode signature through Azure Trusted Signing. Without AJP_TS_ENDPOINT, does nothing: the executables
# go out unsigned, as before (SmartScreen: "unknown publisher"). Variables: AJP_TS_ENDPOINT
# (https://<region>.codesigning.azure.net), AJP_TS_ACCOUNT (signing account), AJP_TS_PROFILE (certificate
# profile), and for access AZURE_TENANT_ID, AZURE_CLIENT_ID, AZURE_CLIENT_SECRET (Entra ID application with
# the "Trusted Signing Certificate Profile Signer" role). Usage: pwsh tools/release/windows/sign.ps1 <file or
# folder>... A folder: each .exe and .dll it contains, subfolders included, except those already signed (the
# Microsoft C++ runtime, vcruntime140.dll and msvcp140.dll): signtool without /as would replace their
# publisher's signature with ours.
param([Parameter(Mandatory = $true, ValueFromRemainingArguments = $true)][string[]]$Paths)
$ErrorActionPreference = "Stop"

if (-not $env:AJP_TS_ENDPOINT) {
  Write-Host "signing: AJP_TS_ENDPOINT missing, executables not signed"
  exit 0
}

$files = @(@(
  foreach ($p in $Paths) {
    if (Test-Path $p -PathType Container) {
      Get-ChildItem $p -Recurse -File -Include *.exe, *.dll | ForEach-Object { $_.FullName }
    } else { (Resolve-Path $p).Path }
  }
) | Where-Object { (Get-AuthenticodeSignature $_).Status -ne "Valid" })
if (-not $files) {
  Write-Host "signing: every file of $($Paths -join ', ') is already signed"
  exit 0
}

# The Trusted Signing client (the library signtool loads) comes from NuGet, at a pinned version and hash: it
# runs in the step that holds AZURE_CLIENT_SECRET.
$clientVersion = "1.0.86"
$clientSha256 = "fc0ce6f59f8002d53c99cb0f3de7eb28d6de572a4b2771462284862bd6425eca"
$work = Join-Path ($env:RUNNER_TEMP ?? [IO.Path]::GetTempPath()) "kirari-trusted-signing"
$dlib = Join-Path $work "client/bin/x64/Azure.CodeSigning.Dlib.dll"
if (-not (Test-Path $dlib)) {
  New-Item -ItemType Directory -Force $work | Out-Null
  $package = Join-Path $work "client.nupkg"
  Invoke-WebRequest -Uri "https://api.nuget.org/v3-flatcontainer/microsoft.trusted.signing.client/$clientVersion/microsoft.trusted.signing.client.$clientVersion.nupkg" -OutFile $package
  if ((Get-FileHash $package -Algorithm SHA256).Hash.ToLower() -ne $clientSha256) {
    throw "signing: Trusted Signing client $clientVersion does not match its pinned SHA-256"
  }
  Expand-Archive -Path $package -DestinationPath (Join-Path $work "client") -Force
  if (-not (Test-Path $dlib)) { throw "signing: Trusted Signing client not found" }
}
$metadata = Join-Path $work "metadata.json"
@{ Endpoint = $env:AJP_TS_ENDPOINT; CodeSigningAccountName = $env:AJP_TS_ACCOUNT; CertificateProfileName = $env:AJP_TS_PROFILE } |
  ConvertTo-Json | Set-Content -Path $metadata -Encoding utf8NoBOM

$signtool = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\signtool.exe" |
  Sort-Object FullName -Descending | Select-Object -First 1
if (-not $signtool) { throw "signing: signtool not found (Windows SDK)" }

# In batches: a Windows command line is limited to 32,767 characters.
for ($i = 0; $i -lt $files.Count; $i += 50) {
  $batch = $files[$i..([Math]::Min($i + 49, $files.Count - 1))]
  & $signtool.FullName sign /fd SHA256 /tr "http://timestamp.acs.microsoft.com" /td SHA256 `
    /dlib $dlib /dmdf $metadata @batch
  if ($LASTEXITCODE -ne 0) { throw "signing: signtool failed" }
  & $signtool.FullName verify /pa /q @batch
  if ($LASTEXITCODE -ne 0) { throw "signing: verification failed" }
}
Write-Host "signing: $($files.Count) files signed"
