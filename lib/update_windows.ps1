$ErrorActionPreference = "Stop"
$repo = "ydeswal/pyphotometryanalysis"
$branch = "main"
$dir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
if (Test-Path (Join-Path $dir ".git")) { Write-Host "Git checkout: not updating."; exit 0 }
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$sha = $null
try {
  $sha = (Invoke-RestMethod -UseBasicParsing -TimeoutSec 8 -Headers @{ Accept = "application/vnd.github.sha"; "User-Agent" = "pyphotometry-app" } `
    -Uri "https://api.github.com/repos/$repo/commits/$branch").ToString().Trim()
} catch {}
if (-not ($sha -match '^[0-9a-f]{40}$')) {
  try {
    $atom = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 8 -Uri "https://github.com/$repo/commits/$branch.atom").Content
    if ($atom -match 'Commit/([0-9a-f]{40})') { $sha = $Matches[1] } else { $sha = $null }
  } catch { $sha = $null }
}
if (-not $sha) { Write-Host "Could not check for updates (no internet?). Using this version."; exit 0 }
$verFile = Join-Path $dir ".app_version"
$cur = if (Test-Path $verFile) { (Get-Content $verFile -Raw).Trim() } else { "" }
if ($cur -eq $sha) { Write-Host "The app is up to date."; exit 0 }
Write-Host "Downloading the latest version of the app..."
$tmp = Join-Path $env:TEMP ("pyphot_update_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
  $zip = Join-Path $tmp "code.zip"
  Invoke-WebRequest -UseBasicParsing -TimeoutSec 300 -Uri "https://codeload.github.com/$repo/zip/$sha" -OutFile $zip
  Expand-Archive -Path $zip -DestinationPath (Join-Path $tmp "x") -Force
  $src = Get-ChildItem (Join-Path $tmp "x") -Directory | Select-Object -First 1
  if (-not (Test-Path (Join-Path $src.FullName "app.py"))) { throw "The download does not contain the app." }
  Get-ChildItem $src.FullName -Recurse -File | ForEach-Object {
    $rel = $_.FullName.Substring($src.FullName.Length + 1)
    $dest = Join-Path $dir $rel
    if ($rel -eq "run_local.bat") { $dest = Join-Path $dir "run_local.bat.new" }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dest) | Out-Null
    Copy-Item $_.FullName $dest -Force
  }
  Set-Content -Path $verFile -Value $sha -NoNewline
  Write-Host "Updated to the latest version."
} catch {
  Write-Host "Update failed ($($_.Exception.Message)); using this version."
} finally {
  Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
exit 0
