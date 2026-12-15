# Phase 4 — Reversible Release & Rollback Runbook

> **Status:** Preparation only. Production has **not** been modified, merged, pushed, or restarted.
> **Target Environment:** Windows Server 2022 · IIS (`https://taslim.vdc.services:5000`) → Uvicorn (`127.0.0.1:8090`) · CPU-only · No Docker / WSL2 · `VIDEO_FREE_MODE=1`.

---

## 1. Pre-Deployment Checklist (Requires Explicit Approval)

1. Confirm all automated tests pass on `feat/video-studio-phase4`:
   ```powershell
   C:\Sajjad\venv\Scripts\python.exe -m pytest tests\ -q
   ```
2. Confirm clean working tree on the approved commit and verify `VIDEO_FREE_MODE=1` in `.env` (never print secrets).
3. Verify current production health:
   ```powershell
   Invoke-RestMethod http://127.0.0.1:8090/health
   Invoke-RestMethod https://taslim.vdc.services:5000/health
   ```
4. Create a timestamped, integrity-verified SQLite backup using Python's online backup API (never copy an open WAL file directly):
   ```powershell
   $ts = Get-Date -Format "yyyyMMdd_HHmmss"
   C:\Sajjad\venv\Scripts\python.exe -c "import sqlite3; src=sqlite3.connect('.data/app.db'); dst=sqlite3.connect('backups/app_pre_phase4_$ts.db'); src.backup(dst); dst.close(); src.close()"
   C:\Sajjad\venv\Scripts\python.exe -c "import sqlite3; c=sqlite3.connect('backups/app_pre_phase4_$ts.db'); print(c.execute('PRAGMA integrity_check;').fetchall())"
   ```
5. Record the currently deployed `main` commit hash before merging:
   ```powershell
   git rev-parse main > backups\pre_phase4_commit.txt
   ```
6. Note: `companies.website` for BlueLedger (`id=1`) is intentionally left unchanged until separately approved; `_sanitize_website()` suppresses malformed email-like values safely in both `commercial_3d` and `glass_promo`.

---

## 2. Deployment Steps (Run in Administrator PowerShell Only)

1. Merge the approved Phase 4 branch into `main` (fast-forward or merge commit; never force-push).
2. Build the frontend production bundle into `frontend\dist` (requires Administrator privileges because `frontend\dist` is owned by `BUILTIN\Administrators`):
   ```powershell
   cd C:\Sajjad\AI-Bases-Marketing-Company\frontend
   npm run build
   ```
3. Run the single deployment script from the project root:
   ```powershell
   cd C:\Sajjad\AI-Bases-Marketing-Company
   .\deploy.bat
   ```
4. Verify health endpoints and background tasks:
   ```powershell
   Invoke-RestMethod http://127.0.0.1:8090/health
   Invoke-RestMethod https://taslim.vdc.services:5000/health
   ```
   Confirm `db: True`, `cleanup_task_running: True`, `video_cleanup_task_running: True`, `video_worker_online: True`, `ffmpeg_available: True`.
5. Run a live authenticated smoke check:
   - Open `https://taslim.vdc.services:5000`, verify **Commercial 3D** and **Glass Promo** cards appear.
   - Click **Validate Plan** on an English and an Arabic brief.
   - Submit one short 10s free-mode video job (`VIDEO_FREE_MODE=1`) and confirm completion, playback, and download.

---

## 3. Rollback Procedure & Safety Warnings

> **IMPORTANT:** Do **not** perform destructive Git resets or database restores automatically. Always understand the impact first.

### A. Code Rollback (Preferred / Reversible)
1. Identify the pre-deployment commit recorded in `backups\pre_phase4_commit.txt`.
2. **Non-destructive option (preserves history):**
   ```powershell
   git revert -m 1 HEAD
   ```
3. **Destructive option (rewrites local `main` pointer; discard any uncommitted edits ONLY if confirmed):**
   - *Consequence:* `git reset --hard <old_commit>` permanently discards uncommitted working-tree changes and moves the branch head backward.
   - Never push a reset branch with `--force` to shared remotes without explicit approval.
4. Rebuild `frontend\dist` and re-run `.\deploy.bat`.

### B. Database Restore (Last Resort Only)
- *Consequence:* Restoring `backups/app_pre_phase4_<ts>.db` **overwrites all database writes** (new users, drafts, jobs, assets, social connections) created after the backup timestamp.
- Only restore if schema or data corruption occurred:
  1. Stop the backend service so no process holds `.data/app.db`.
  2. Move the current `.data/app.db` to `.data/app.db.broken_<ts>` (never delete it).
  3. Copy the verified backup into `.data/app.db`.
  4. Verify `PRAGMA integrity_check;` returns `ok`.
  5. Restart the backend via `.\deploy.bat`.

---

## 4. Operational Guardrails

- **Bounded Concurrency:** Keep 3D / `commercial_3d` jobs bounded to `1` concurrent render on 8–12 GB RAM CPU-only servers (~1.0–1.2 GB peak RSS per Chromium/Edge instance; safe headroom for IIS + Uvicorn + FFmpeg).
- **Retention Cleanup:** `VIDEO_RETENTION_HOURS=24` and `IMAGE_RETENTION_HOURS=24`; active/running jobs are excluded from deletion.
- **No Paid Calls in Free Mode:** Keep `VIDEO_FREE_MODE=1` unless paid credentials and spending caps are explicitly enabled.
