<#
.SYNOPSIS
  Set up the $0 video pipeline on a Windows server (CPU only, 8 GB RAM is enough).

.DESCRIPTION
  1. Checks Python 3.11+, creates venv\ and installs requirements.txt.
  2. Checks FFmpeg (the FULL build is needed for the invoice QR code); installs it with winget if missing.
  3. Fills the free-service keys you pass into .env (never prints them) and sets the low-memory defaults:
     VIDEO_FREE_MODE=1, one video at a time, 2 render threads.
  4. Optional: Piper offline voice (-WithPiper) as a backup to the Gemini free voice.
  5. Runs "make_free_video.py check" to test every service.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\setup_free_video.ps1 -PixabayKey "<key>"
  powershell -ExecutionPolicy Bypass -File scripts\setup_free_video.ps1 -CloudflareAccountId "<id>" -CloudflareToken "<token>"
  powershell -ExecutionPolicy Bypass -File scripts\setup_free_video.ps1 -CheckOnly
#>
param(
    [string]$PixabayKey = "",
    [string]$CloudflareAccountId = "",
    [string]$CloudflareToken = "",
    [string]$GeminiKey = "",
    [switch]$WithPiper,
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Py = Join-Path $Root "venv\Scripts\python.exe"
$EnvFile = Join-Path $Root ".env"

function Write-Step([string]$msg) { Write-Host "`n== $msg" -ForegroundColor Cyan }

function Set-EnvValue([string]$name, [string]$value) {
    # Replace "NAME=..." in .env (or append it). Values are never echoed.
    $lines = @()
    if (Test-Path $EnvFile) { $lines = [IO.File]::ReadAllLines($EnvFile) }
    $found = $false
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match "^\s*$([regex]::Escape($name))\s*=") { $lines[$i] = "$name=$value"; $found = $true }
    }
    if (-not $found) { $lines += "$name=$value" }
    [IO.File]::WriteAllLines($EnvFile, $lines, (New-Object Text.UTF8Encoding($false)))
}

function Get-EnvValue([string]$name) {
    if (-not (Test-Path $EnvFile)) { return "" }
    foreach ($l in [IO.File]::ReadAllLines($EnvFile)) {
        if ($l -match "^\s*$([regex]::Escape($name))\s*=\s*(.*)$") { return $Matches[1].Trim().Trim('"') }
    }
    return ""
}

if (-not $CheckOnly) {
    Write-Step "Python"
    $sysPy = Get-Command python -ErrorAction SilentlyContinue
    if (-not (Test-Path $Py)) {
        if (-not $sysPy) { throw "Python 3.11+ not found. Install it: winget install -e --id Python.Python.3.12" }
        $ver = & python -c "import sys; print('%d.%d' % sys.version_info[:2])"
        if ([version]$ver -lt [version]"3.11") { throw "Python $ver found; 3.11+ is required." }
        & python -m venv venv
    }
    & $Py -m pip install --upgrade pip --quiet
    & $Py -m pip install -r requirements.txt --quiet
    if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
    Write-Host "venv ready"

    Write-Step "FFmpeg"
    $ff = Get-Command ffmpeg -ErrorAction SilentlyContinue
    if (-not $ff) {
        Write-Host "FFmpeg not found - installing the full build (Gyan.FFmpeg) with winget..."
        winget install -e --id Gyan.FFmpeg --accept-source-agreements --accept-package-agreements
        $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
        $ff = Get-Command ffmpeg -ErrorAction SilentlyContinue
        if (-not $ff) { throw "FFmpeg installed but not on PATH yet: open a new PowerShell window and re-run this script." }
    }
    $filters = (& ffmpeg -hide_banner -filters) -join "`n"
    if ($filters -notmatch " qrencodesrc ") {
        Write-Warning "This FFmpeg has no QR filters (essentials build). Install the full build: winget install -e --id Gyan.FFmpeg"
    } else { Write-Host "FFmpeg full build OK" }

    Write-Step ".env"
    if (-not (Test-Path $EnvFile)) { Copy-Item (Join-Path $Root ".env.example") $EnvFile; Write-Host "created .env from .env.example" }
    if ($GeminiKey) { Set-EnvValue "GEMINI_API_KEY" $GeminiKey; Write-Host "GEMINI_API_KEY saved" }
    if ($PixabayKey) { Set-EnvValue "PIXABAY_API_KEY" $PixabayKey; Write-Host "PIXABAY_API_KEY saved" }
    if ($CloudflareAccountId) { Set-EnvValue "CLOUDFLARE_ACCOUNT_ID" $CloudflareAccountId; Write-Host "CLOUDFLARE_ACCOUNT_ID saved" }
    if ($CloudflareToken) { Set-EnvValue "CLOUDFLARE_API_TOKEN" $CloudflareToken; Write-Host "CLOUDFLARE_API_TOKEN saved" }
    # $0 + 8 GB RAM defaults (only set when not already chosen).
    $defaults = [ordered]@{
        "VIDEO_FREE_MODE"           = "1"      # refuse every paid video mode
        "PRESENTER_MOUTH"           = "still"  # no lip sync: gestures only
        "VIDEO_WORKER_CONCURRENCY"  = "1"      # one video at a time (no out-of-memory)
        "ANIMATED_RENDER_THREADS"   = "2"      # frame-render threads: fewer threads = less RAM
        "FREE_MEDIA_MAX_DAYS"       = "14"     # delete cached stock clips after 14 days
    }
    foreach ($k in $defaults.Keys) {
        if (-not (Get-EnvValue $k)) { Set-EnvValue $k $defaults[$k]; Write-Host "$k=$($defaults[$k])" }
    }
    New-Item -ItemType Directory -Force (Join-Path $Root "assets\footage") | Out-Null

    if ($WithPiper) {
        Write-Step "Piper offline voice (backup)"
        & $Py -m pip install piper-tts --quiet
        $voices = Join-Path $Root "assets\voices"
        New-Item -ItemType Directory -Force $voices | Out-Null
        $base = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
        $files = @("en/en_US/lessac/medium/en_US-lessac-medium.onnx", "ar/ar_JO/kareem/medium/ar_JO-kareem-medium.onnx")
        foreach ($f in $files) {
            foreach ($suffix in @("", ".json")) {
                $dest = Join-Path $voices ((Split-Path $f -Leaf) + $suffix)
                if (-not (Test-Path $dest)) { Invoke-WebRequest "$base/$f$suffix" -OutFile $dest -UseBasicParsing }
            }
        }
        $ok = & $Py -c "from piper import PiperVoice; print('ok')"
        if ($ok -ne "ok") { Write-Warning "Piper installed but cannot load (Windows Application Control may block its DLL). Gemini voice still works." }
        else { Write-Host "Piper ready" }
    }
}

Write-Step "Checking every free service"
& $Py scripts\make_free_video.py check
if ($LASTEXITCODE -ne 0) { Write-Warning "Some checks FAILED - see above." } else { Write-Host "`nAll set. Make a video:" -ForegroundColor Green
    Write-Host '  venv\Scripts\python.exe scripts\make_free_video.py scene --company 4 --aspect 9:16 --seconds 30 --brief "..." --out my-video.mp4 --captions --export' }
