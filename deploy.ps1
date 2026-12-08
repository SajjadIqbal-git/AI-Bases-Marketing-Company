<#
.SYNOPSIS
    Consolidated Windows Server 2022 deployment entry point for Postroom + Video Studio.
    Preserves existing .env, SQLite .data/app.db, IIS bindings (taslim.vdc.services:5000),
    and SSL certificates.

.PARAMETER DryRun
    Runs all pre-deployment, environment, import, FFmpeg, and database read-only checks
    without stopping processes, modifying the database, installing packages, or starting services.

.PARAMETER InstallDeps
    Runs `python -m pip install -r requirements.txt` before migration (skipped in -DryRun).

.PARAMETER SkipWorker
    Starts only the FastAPI backend without starting `python -m video.worker`.
#>
[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$InstallDeps,
    [switch]$SkipWorker,
    [int]$HealthTimeoutSeconds = 30
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$LogDir = Join-Path $Root "logs"
$RunDir = Join-Path $Root ".data\run"
$BackupBase = Join-Path $Root ".data\backups"

if (-not $DryRun) {
    New-Item -ItemType Directory -Force -Path $LogDir, $RunDir, $BackupBase | Out-Null
    $DeployLog = Join-Path $LogDir ("deploy-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".log")
} else {
    $DeployLog = $null
}

function Write-Log {
    param([string]$Message, [string]$Level = "INFO")
    $Line = "{0} [{1}] {2}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Level, $Message
    if ($DeployLog) {
        $Line | Tee-Object -FilePath $DeployLog -Append
    } else {
        Write-Host $Line
    }
}

function Rotate-Logs {
    param([string]$Directory, [int]$KeepDays = 7)
    if (-not (Test-Path $Directory)) { return }
    $Cutoff = (Get-Date).AddDays(-$KeepDays)
    Get-ChildItem -Path $Directory -Filter "*.log" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTime -lt $Cutoff } |
        ForEach-Object {
            try { Remove-Item $_.FullName -Force } catch {}
        }
}

function Parse-DotEnvKeys {
    param([string]$Path)
    $Map = @{}
    Get-Content $Path | ForEach-Object {
        $Trimmed = $_.Trim()
        if ($Trimmed -and -not $Trimmed.StartsWith("#") -and ($Trimmed -match "^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")) {
            $Map[$Matches[1]] = $Matches[2].Trim()
        }
    }
    return $Map
}

function Test-ProjectProcess {
    param([int]$ProcessId, [string]$ExpectedPattern)
    $Cim = Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId" -ErrorAction SilentlyContinue
    if (-not $Cim) { return $false }
    $Cmd = [string]$Cim.CommandLine
    return ($Cmd -like "*$ExpectedPattern*")
}

function Stop-ManagedProcess {
    param([string]$PidFile, [string]$ExpectedPattern)
    if (-not (Test-Path $PidFile)) { return }
    $RawPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($RawPid -and ($RawPid -match "^\d+$")) {
        $PidInt = [int]$RawPid
        if (Test-ProjectProcess -ProcessId $PidInt -ExpectedPattern $ExpectedPattern) {
            Write-Log "Stopping verified project process (PID $PidInt, pattern '$ExpectedPattern')..."
            Stop-Process -Id $PidInt -Force -ErrorAction SilentlyContinue
            Start-Sleep -Seconds 1
        } else {
            Write-Log "PID $PidInt in $PidFile does not match '$ExpectedPattern'; leaving untouched." "WARN"
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

$Timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$BackupDir = Join-Path $BackupBase $Timestamp

try {
    Write-Log ("Starting Postroom + Video Studio deployment {0} in {1}" -f ($(if ($DryRun) { "DRY-RUN" } else { "EXECUTION" }), $Root))
    if (-not $DryRun) {
        Rotate-Logs -Directory $LogDir -KeepDays 7
    }

    # 1. Pre-deployment checks
    $EnvFile = Join-Path $Root ".env"
    if (-not (Test-Path $EnvFile)) {
        throw ".env file not found. Copy .env.example to .env and configure secrets before deploying."
    }

    # Validate required env keys without ever printing secret values
    $EnvMap = Parse-DotEnvKeys -Path $EnvFile
    foreach ($ReqKey in @("SESSION_SECRET", "TOKEN_ENCRYPTION_KEY")) {
        if (-not $EnvMap.ContainsKey($ReqKey) -or [string]::IsNullOrWhiteSpace($EnvMap[$ReqKey])) {
            Write-Log "WARNING: $ReqKey is unset or empty in .env. Set a strong random secret before production use." "WARN"
        } else {
            Write-Log "Verified $ReqKey is configured (value hidden)."
        }
    }
    foreach ($OptKey in @("FAL_KEY", "OPENAI_API_KEY", "LINKEDIN_CLIENT_ID")) {
        $IsSet = $EnvMap.ContainsKey($OptKey) -and -not [string]::IsNullOrWhiteSpace($EnvMap[$OptKey])
        Write-Log ("Optional key {0}: {1}" -f $OptKey, $(if ($IsSet) { "configured" } else { "not set" }))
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

    # 2. Check FFmpeg / FFprobe availability (actionable warning if absent)
    $PrevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $FfmpegCheck = (& $PyExe -c "from video.composer import check_ffmpeg_available; print(check_ffmpeg_available())" 2>&1) -join " "
    $FfmpegExit = $LASTEXITCODE
    $ErrorActionPreference = $PrevEap
    if ($FfmpegExit -eq 0) {
        Write-Log "FFmpeg/FFprobe verified: $FfmpegCheck"
    } else {
        Write-Log "WARNING: FFmpeg/FFprobe not configured. Set FFMPEG_BIN and FFPROBE_BIN in .env for composition & animated video." "WARN"
    }

    # 3. Read APP_HOST / APP_PORT (defaults 127.0.0.1:8080 behind IIS ARR for taslim.vdc.services:5000)
    $AppHost = if ($EnvMap.ContainsKey("APP_HOST") -and $EnvMap["APP_HOST"]) { $EnvMap["APP_HOST"] } else { "127.0.0.1" }
    $AppPort = if ($EnvMap.ContainsKey("APP_PORT") -and $EnvMap["APP_PORT"]) { $EnvMap["APP_PORT"] } else { "8080" }
    Write-Log "Configured local backend bind: ${AppHost}:${AppPort} (IIS reverse proxy target for https://taslim.vdc.services:5000)"

    # Check for existing project processes (prevent duplicates)
    $ExistingProjectProcs = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { ($_.CommandLine -like "*$Root*") -and (($_.CommandLine -like "*uvicorn main:app*") -or ($_.CommandLine -like "*video.worker*")) }
    if ($ExistingProjectProcs) {
        Write-Log ("Detected {0} running project process(es) in {1}." -f $ExistingProjectProcs.Count, $Root)
    }

    if ($DryRun) {
        Write-Log "Dry-run: verifying Python module imports and read-only SQLite integrity..."
        $DbPath = Join-Path $Root ".data\app.db"
        & $PyExe -c "import sqlite3, db, main, video.social.crypto; p = r'$DbPath'; conn = sqlite3.connect(f'file:{p}?mode=ro', uri=True) if __import__('os').path.exists(p) else None; print('INTEGRITY:', conn.execute('PRAGMA integrity_check').fetchone()[0] if conn else 'NO_DB_YET')"
        if ($LASTEXITCODE -ne 0) {
            throw "Dry-run module import or read-only DB integrity check failed."
        }
        Write-Log "DRY-RUN PASSED. No processes were stopped, no packages installed, and no database/files modified."
        exit 0
    }

    # 4. Timestamped backup of SQLite DB + .env before any changes
    New-Item -ItemType Directory -Force -Path $BackupDir | Out-Null
    Copy-Item $EnvFile (Join-Path $BackupDir ".env.bak") -Force
    $DbPath = Join-Path $Root ".data\app.db"
    if (Test-Path $DbPath) {
        $BackupDb = Join-Path $BackupDir "app.db"
        Write-Log "Creating atomic SQLite backup at $BackupDb..."
        & $PyExe -c "import sqlite3; src = sqlite3.connect(r'$DbPath', timeout=30); dst = sqlite3.connect(r'$BackupDb'); src.backup(dst); dst.close(); src.close()"
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create SQLite backup."
        }
    }

    # 5. Optional dependency install (uses python -m pip to respect Windows App Control)
    if ($InstallDeps) {
        Write-Log "Verifying/installing Python dependencies from requirements.txt..."
        & $PyExe -m pip install -r (Join-Path $Root "requirements.txt")
        if ($LASTEXITCODE -ne 0) {
            throw "pip install -r requirements.txt failed with exit code $LASTEXITCODE"
        }
    }

    # 6. Idempotent DB migration
    Write-Log "Running idempotent SQLite migration (db.init_db)..."
    & $PyExe -c "import db, main, video.social.crypto; db.init_db(); print('DB_MIGRATION_OK')"
    if ($LASTEXITCODE -ne 0) {
        throw "Database migration failed. Restore backup from $BackupDir if needed."
    }

    # 7. Safely stop only verified project backend & worker processes
    Stop-ManagedProcess -PidFile (Join-Path $RunDir "uvicorn.pid") -ExpectedPattern "uvicorn main:app"
    Stop-ManagedProcess -PidFile (Join-Path $RunDir "worker.pid") -ExpectedPattern "video.worker"

    # 8. Start Uvicorn backend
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

    # 9. Start dedicated Video Worker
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
        Start-Sleep -Seconds 2
        if ($WrkProc.HasExited) {
            throw "Video worker exited immediately with code $($WrkProc.ExitCode). Check $WrkErr"
        }
        Write-Log "Video worker running (PID $($WrkProc.Id))."
    }

    # 10. Local health check
    $HealthUrl = "http://${AppHost}:${AppPort}/health"
    $Deadline = (Get-Date).AddSeconds($HealthTimeoutSeconds)
    $Healthy = $false
    while ((Get-Date) -lt $Deadline) {
        if ($WebProc.HasExited) {
            throw "Uvicorn exited prematurely with code $($WebProc.ExitCode). Check $WebErr"
        }
        try {
            $Resp = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 3
            if ($Resp.status -eq "ok") {
                Write-Log ("LOCAL health check PASSED at {0}: {1}" -f $HealthUrl, ($Resp | ConvertTo-Json -Compress))
                $Healthy = $true
                break
            }
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    if (-not $Healthy) {
        throw "Local health check failed at $HealthUrl within ${HealthTimeoutSeconds}s. Check $WebErr"
    }

    Write-Log "Deployment completed. Local backend is healthy at $HealthUrl."
    Write-Log "NOTE: External access at https://taslim.vdc.services:5000 depends on IIS ARR reverse-proxy and VDC firewall rules (not tested by this local check)."
} catch {
    Write-Log "DEPLOYMENT FAILED: $_" "ERROR"
    Write-Log "Recovery: inspect logs in $LogDir; if needed, restore SQLite DB from $BackupDir\app.db" "ERROR"
    exit 1
}
