"""Local temporary video storage, integrity checks, and 15-minute TTL cleanup."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import shutil
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

logger = logging.getLogger("postroom.video.storage")
_CLEANUP_THREAD_LOCK = threading.Lock()

ACTIVE_JOB_STATES = (
    "QUEUED",
    "CLAIMED",
    "SUBMITTING",
    "PROCESSING",
    "DOWNLOADING",
    "CANCEL_REQUESTED",
)

ASSET_READY = "READY"
ASSET_EXPIRED = "EXPIRED"
ASSET_DELETED = "DELETED"


def video_retention_hours() -> float:
    raw = os.getenv("VIDEO_RETENTION_HOURS", "24").strip()
    try:
        return max(0.001, float(raw))
    except ValueError:
        return 24.0


def video_cleanup_interval_seconds() -> float:
    raw = os.getenv("VIDEO_CLEANUP_INTERVAL_SECONDS", "900").strip()
    try:
        return max(5.0, float(raw))
    except ValueError:
        return 900.0


def max_video_file_bytes() -> int:
    raw = os.getenv("VIDEO_MAX_FILE_BYTES", str(250 * 1024 * 1024)).strip()
    try:
        return max(1024, int(raw))
    except ValueError:
        return 250 * 1024 * 1024


def max_delete_retries() -> int:
    raw = os.getenv("VIDEO_DELETE_MAX_RETRIES", "5").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 5


def compute_video_expiry_iso(hours: float | None = None, *, from_dt: datetime | None = None) -> str:
    base = from_dt or datetime.now(timezone.utc)
    ttl = video_retention_hours() if hours is None else max(0.001, hours)
    return (base + timedelta(hours=ttl)).isoformat(timespec="seconds")


def validate_video_file(path: Path, *, max_bytes: int | None = None) -> tuple[int, str]:
    """Verify file exists, is non-empty, within size limit, and has an MP4 ftyp signature."""
    if not path.is_file():
        raise ValueError("Video file does not exist.")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError("Video file is empty.")
    cap = max_bytes if max_bytes is not None else max_video_file_bytes()
    if size > cap:
        raise ValueError(f"Video file exceeds maximum size ({cap} bytes).")
    with open(path, "rb") as handle:
        header = handle.read(32)
        if b"ftyp" not in header:
            raise ValueError("Video file failed MP4 integrity check (missing ftyp box).")
        handle.seek(0)
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return size, digest.hexdigest()


class LocalTempVideoStorage:
    """Job-scoped local temporary storage outside the project and .data directories."""

    def __init__(self, base_dir: Path | None = None) -> None:
        env_dir = os.getenv("TEMP_VIDEO_DIR", "").strip()
        if base_dir is not None:
            self.base_dir = base_dir
        elif env_dir:
            self.base_dir = Path(env_dir)
        else:
            self.base_dir = Path(tempfile.gettempdir()) / "postroom_temp_videos"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._resolved_root = self.base_dir.resolve()

    def _safe_path(self, relative_key: str) -> Path:
        clean = relative_key.replace("\\", "/").lstrip("/")
        candidate = (self.base_dir / clean).resolve()
        if candidate != self._resolved_root and not candidate.is_relative_to(self._resolved_root):
            raise ValueError(f"Unsafe storage key outside temp root: {relative_key}")
        return candidate

    def job_dir(self, job_id: int) -> Path:
        path = self._safe_path(f"job-{int(job_id)}")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def asset_path(self, job_id: int, filename: str = "output.mp4") -> tuple[str, Path]:
        safe_name = Path(filename).name
        key = f"job-{int(job_id)}/{safe_name}"
        full = self._safe_path(key)
        full.parent.mkdir(parents=True, exist_ok=True)
        return key, full

    def put_bytes(self, relative_key: str, data: bytes) -> Path:
        target = self._safe_path(relative_key)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        try:
            tmp.write_bytes(data)
            tmp.replace(target)
        except Exception:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise
        return target

    def resolve_existing(self, relative_key: str) -> Path | None:
        try:
            path = self._safe_path(relative_key)
        except ValueError:
            return None
        return path if path.is_file() else None

    def delete_key(self, relative_key: str) -> bool:
        path = self._safe_path(relative_key)
        if not path.exists():
            return True
        path.unlink()
        parent = path.parent
        if parent != self._resolved_root and parent.is_dir():
            try:
                if not any(parent.iterdir()):
                    parent.rmdir()
            except OSError:
                pass
        return not path.exists()

    def delete_job_dir(self, job_id: int) -> bool:
        target = self._safe_path(f"job-{int(job_id)}")
        if not target.exists():
            return True
        shutil.rmtree(target)
        return not target.exists()

    def sweep_orphans(self, protected_job_ids: set[int], max_age_hours: float) -> int:
        if not self.base_dir.is_dir():
            return 0
        cutoff = datetime.now(timezone.utc) - timedelta(hours=max_age_hours)
        removed = 0
        for item in self.base_dir.iterdir():
            if not item.is_dir() or not item.name.startswith("job-"):
                continue
            try:
                job_id = int(item.name.split("-", 1)[1])
            except ValueError:
                continue
            if job_id in protected_job_ids:
                continue
            mtime = datetime.fromtimestamp(item.stat().st_mtime, tz=timezone.utc)
            if mtime <= cutoff:
                try:
                    shutil.rmtree(item)
                    removed += 1
                except OSError as exc:
                    logger.warning("Failed to remove orphan video dir %s: %s", item.name, exc)
        return removed


def get_video_storage() -> LocalTempVideoStorage:
    return LocalTempVideoStorage()


def run_video_cleanup_once(storage: LocalTempVideoStorage | None = None) -> dict[str, int]:
    """Delete expired video assets/jobs while protecting all active jobs, and sweep orphans."""
    from video import jobs

    if not _CLEANUP_THREAD_LOCK.acquire(blocking=False):
        return {
            "skipped_concurrent": 1,
            "expired_assets_checked": 0,
            "deleted_assets": 0,
            "failed_assets": 0,
            "expired_jobs_marked": 0,
            "orphans_removed": 0,
        }
    try:
        active_storage = storage or get_video_storage()
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        retries_limit = max_delete_retries()

        expired_assets = jobs.list_expired_assets(now_iso, max_retries=retries_limit)
        deleted_assets = 0
        failed_assets = 0
        for asset in expired_assets:
            asset_id = int(asset["id"])
            key = str(asset["storage_key"])
            try:
                ok = active_storage.delete_key(key)
                if ok:
                    jobs.mark_asset_deleted(asset_id)
                    deleted_assets += 1
                else:
                    jobs.record_asset_delete_failure(asset_id)
                    failed_assets += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("Video asset cleanup retry needed for asset %s: %s", asset_id, exc)
                jobs.record_asset_delete_failure(asset_id)
                failed_assets += 1

        expired_jobs = jobs.mark_expired_terminal_jobs(now_iso)
        protected_ids = jobs.list_protected_job_ids()
        # Intermediate files (raw clips, B-roll, avatar chunks, frames, audio) are not registered assets:
        # remove a job's whole folder as soon as its deliverables expire, instead of waiting for the
        # mtime-based orphan sweep (which the deletions above just reset, doubling retention).
        for jid in {int(a["job_id"]) for a in expired_assets if a.get("job_id") is not None} - protected_ids:
            try:
                active_storage.delete_job_dir(jid)
            except OSError as exc:
                logger.warning("Could not remove folder of expired video job %s: %s", jid, exc)
        orphans_removed = active_storage.sweep_orphans(protected_ids, video_retention_hours())
        return {
            "expired_assets_checked": len(expired_assets),
            "deleted_assets": deleted_assets,
            "failed_assets": failed_assets,
            "expired_jobs_marked": expired_jobs,
            "orphans_removed": orphans_removed,
        }
    finally:
        _CLEANUP_THREAD_LOCK.release()


async def video_cleanup_loop(stop_event: asyncio.Event) -> None:
    """Periodic 15-minute background cleanup loop for temporary video storage."""
    while not stop_event.is_set():
        try:
            await asyncio.to_thread(run_video_cleanup_once)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error in video cleanup loop: %s", exc)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=video_cleanup_interval_seconds())
        except asyncio.TimeoutError:
            continue
