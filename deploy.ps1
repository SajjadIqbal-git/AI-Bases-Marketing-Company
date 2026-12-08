<#
.SYNOPSIS
    Consolidated Windows Server 2022 deployment entry point for Postroom + Video Studio.
    Preserves existing .env, SQLite .data/app.db, IIS bindings (taslim.vdc.services:5000),
    and SSL certificates.
#>
[CmdletBinding()]
param(
    [switch]$InstallDeps,
    [switch]$SkipWorker,
    [int]$HealthTimeoutSeconds = 30
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$LogDir = Join-Path $Root "logs"
$RunDir = Join-Path $Root ".data\run"
New-Item -ItemType Directory -Force -Path $LogDir, $RunDir | Out-Null
$DeployLog = Join-Path $LogDir ("deploy-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".log")

function Write-Log {
    param([string]$Message, [string]$Level = "INFO")
    $Line = "{0} [{1}] {2}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Level, $Message
    $Line | Tee-Object -FilePath $DeployLog -Append
}

function Rotate-Logs {
    param([string]$Directory, [int]$KeepDays = 7)
    $Cutoff = (Get-Date).AddDays(-$KeepDays)
    Get-ChildItem -Path $Directory -Filter "*.log" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTime -lt $Cutoff } |
        ForEach-Object {
            try { Remove-Item $_.FullName -Force } catch {}
        }
}

try {
    Write-Log "Starting Postroom + Video Studio deployment check in $Root"
    Rotate-Logs -Directory $LogDir -KeepDays 7

    # 1. Pre-deployment checks
    $EnvFile = Join-Path $Root ".env"
    if (-not (Test-Path $EnvFile)) {
        throw ".env file not found. Copy .env.example to .env and configure secrets before deploying."
    }

    $Drive = Get-PSDrive -Name ((Get-Item $Root).PSDrive.Name)
    $FreeGB = [math]::Round($Drive.Free / 1GB, 2)
    Write-Log "Available disk space on $($Drive.Name): ${FreeGB} GB"
    if ($FreeGB -lt 2.0) {
        throw "Insufficient disk space (${FreeGB} GB). At least 2.0 GB free is required."
    }

    $PyExe = Join-Path $Root "venv\Scripts\python.exe"
    if (-not (Test-Path $PyExe)) {
        throw "Python virtual environment not found at $PyExe"
    }
    $PyVer = & $PyExe --version 2>&1
    Write-Log "Using Python: $PyVer"

    # 2. Optional dependency install (uses python -m pip to respect Windows App Control)
    if ($InstallDeps) {
        Write-Log "Verifying/installing Python dependencies from requirements.txt..."
        & $PyExe -m pip install -r (Join-Path $Root "requirements.txt")
        if ($LASTEXITCODE -ne 0) {
            throw "pip install -r requirements.txt failed with exit code $LASTEXITCODE"
        }
    }

    # 3. Verify critical Python imports & run idempotent DB migration
    Write-Log "Running idempotent SQLite migration (db.init_db)..."
    & $PyExe -c "import db, main, video.social.crypto; db.init_db(); print('DB_MIGRATION_OK')"
    if ($LASTEXITCODE -ne 0) {
        throw "Database migration or module import check failed."
    }

    # 4. Check FFmpeg / FFprobe availability (non-fatal warning if absent)
    $FfmpegCheck = & $PyExe -c "from video.composer import check_ffmpeg_available; print(check_ffmpeg_available())" 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Log "FFmpeg verified: $FfmpegCheck"
    } else {
        Write-Log "WARNING: FFmpeg/FFprobe not configured ($FfmpegCheck). Realistic Fal jobs work, but FFmpeg composition & Animated Video require FFMPEG_BIN/FFPROBE_BIN." "WARN"
    }

    # 5. Read APP_HOST / APP_PORT from .env (defaults 127.0.0.1:8080 behind IIS ARR for taslim.vdc.services:5000)
    $AppHost = "127.0.0.1"
    $AppPort = "8080"
    Get-Content $EnvFile | ForEach-Object {
        if ($_ -match "^\s*APP_HOST\s*=\s*(.+)$") { $AppHost = $Matches[1].Trim() }
        if ($_ -match "^\s*APP_PORT\s*=\s*(.+)$") { $AppPort = $Matches[1].Trim() }
    }

    # 6. Safely stop previous managed PIDs if running
    foreach ($PidName in @("uvicorn.pid", "worker.pid")) {
        $PidFile = Join-Path $RunDir $PidName
        if (Test-Path $PidFile) {
            $OldPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
            if ($OldPid -and ($OldPid -match "^\d+$")) {
                $Proc = Get-Process -Id ([int]$OldPid) -ErrorAction SilentlyContinue
                if ($Proc) {
                    Write-Log "Stopping previous process $PidName (PID $OldPid)..."
                    Stop-Process -Id $Proc.Id -Force -ErrorAction SilentlyContinue
                    Start-Sleep -Seconds 1
                }
            }
            Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
        }
    }

    # 7. Start Uvicorn backend
    $WebOut = Join-Path $LogDir "uvicorn-stdout.log"
    $WebErr = Join-Path $LogDir "uvicorn-stderr.log"
    Write-Log "Starting Uvicorn on ${AppHost}:${AppPort}..."
    $WebProc = Start-Process -FilePath $PyExe `
        -ArgumentList @("-m", "uvicorn", "main:app", "--host", $AppHost, "--port", $AppPort, "--proxy-headers") `
        -WorkingDirectory $Root `
        -RedirectStandardOutput $WebOut `
        -RedirectStandardError $WebErr `
        -WindowStyle Hidden `
        -PassThru
    Set-Content -Path (Join-Path $RunDir "uvicorn.pid") -Value $WebProc.Id

    # 8. Start dedicated Video Worker
    if (-not $SkipWorker) {
        $WrkOut = Join-Path $LogDir "worker-stdout.log"
        $WrkErr = Join-Path $LogDir "worker-stderr.log"
        Write-Log "Starting dedicated video worker (python -m video.worker)..."
        $WrkProc = Start-Process -FilePath $PyExe `
            -ArgumentList @("-m", "video.worker") `
            -WorkingDirectory $Root `
            -RedirectStandardOutput $WrkOut `
            -RedirectStandardError $WrkErr `
            -WindowStyle Hidden `
            -PassThru
        Set-Content -Path (Join-Path $RunDir "worker.pid") -Value $WrkProc.Id
    }

    # 9. Health check against local Uvicorn
    $HealthUrl = "http://${AppHost}:${AppPort}/health"
    $Deadline = (Get-Date).AddSeconds($HealthTimeoutSeconds)
    $Healthy = $false
    while ((Get-Date) -lt $Deadline) {
        try {
            $Resp = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 3
            if ($Resp.status -eq "ok") {
                Write-Log ("Health check PASSED: " + ($Resp | ConvertTo-Json -Compress))
                $Healthy = $true
                break
            }
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    if (-not $Healthy) {
        throw "Health check failed at $HealthUrl within ${HealthTimeoutSeconds}s. Check $WebErr"
    }

    Write-Log "Deployment completed successfully. IIS reverse proxy should forward https://taslim.vdc.services:5000 -> $HealthUrl."
} catch {
    Write-Log "DEPLOYMENT FAILED: $_" "ERROR"
    exit 1
}
