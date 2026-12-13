"""Temporary image storage abstraction, lifecycle states, and async TTL cleanup."""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

logger = logging.getLogger("postroom.temp_storage")

# Image lifecycle states
STATUS_GENERATED = "GENERATED"
STATUS_UPLOADED = "UPLOADED"
STATUS_PUBLISHING = "PUBLISHING"
STATUS_PUBLISHED = "PUBLISHED"
STATUS_EXPIRED = "EXPIRED"
STATUS_DELETED = "DELETED"


def retention_hours() -> float:
    raw = os.getenv("IMAGE_RETENTION_HOURS", "24").strip()
    try:
        val = float(raw)
        return max(0.001, val)
    except ValueError:
        return 24.0


def cleanup_interval_seconds() -> float:
    raw = os.getenv("IMAGE_CLEANUP_INTERVAL_SECONDS", "300").strip()
    try:
        return max(5.0, float(raw))
    except ValueError:
        return 300.0


def max_delete_retries() -> int:
    raw = os.getenv("IMAGE_DELETE_MAX_RETRIES", "5").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 5


def compute_expiry_iso(hours: float | None = None, *, from_dt: datetime | None = None) -> str:
    base = from_dt or datetime.now(timezone.utc)
    ttl = retention_hours() if hours is None else max(0.001, hours)
    return (base + timedelta(hours=ttl)).isoformat(timespec="seconds")


def is_expired_iso(expires_at: str | None, *, now: datetime | None = None) -> bool:
    if not expires_at:
        return False
    ref = now or datetime.now(timezone.utc)
    try:
        dt = datetime.fromisoformat(expires_at)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt <= ref
    except ValueError:
        return False


class TempImageStorage(Protocol):
    backend_name: str

    def put_bytes(self, key: str, data: bytes, *, expires_at: str | None = None) -> str: ...
    def get_bytes(self, key: str) -> bytes | None: ...
    def exists(self, key: str) -> bool: ...
    def local_path(self, key: str) -> Path | None: ...
    def delete(self, key: str) -> bool: ...
    def sweep_orphans(self, active_keys: set[str], max_age_hours: float) -> int: ...


class LocalTempImageStorage:
    """Stores temporary images in the OS temp directory (outside the project & .data dirs)."""

    backend_name = "local_temp"

    def __init__(self, base_dir: Path | None = None) -> None:
        env_dir = os.getenv("TEMP_IMAGE_DIR", "").strip()
        if base_dir is not None:
            self.base_dir = base_dir
        elif env_dir:
            self.base_dir = Path(env_dir)
        else:
            self.base_dir = Path(tempfile.gettempdir()) / "postroom_temp_images"
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, key: str) -> Path:
        clean = Path(key).name
        return self.base_dir / clean

    def put_bytes(self, key: str, data: bytes, *, expires_at: str | None = None) -> str:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        path = self._safe_path(key)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        return path.name

    def get_bytes(self, key: str) -> bytes | None:
        path = self._safe_path(key)
        if not path.is_file():
            return None
        return path.read_bytes()

    def exists(self, key: str) -> bool:
        return self._safe_path(key).is_file()

    def local_path(self, key: str) -> Path | None:
        path = self._safe_path(key)
        return path if path.is_file() else None

    def delete(self, key: str) -> bool:
        path = self._safe_path(key)
        if not path.exists():
            return True
        path.unlink()
        return not path.exists()

    def sweep_orphans(self, active_keys: set[str], max_age_hours: float) -> int:
        if not self.base_dir.is_dir():
            return 0
        cutoff = datetime.now(timezone.utc) - timedelta(hours=max_age_hours)
        removed = 0
        for item in self.base_dir.iterdir():
            if not item.is_file() or item.name in active_keys:
                continue
            mtime = datetime.fromtimestamp(item.stat().st_mtime, tz=timezone.utc)
            if mtime <= cutoff:
                try:
                    item.unlink()
                    removed += 1
                except OSError as exc:
                    logger.warning("Failed to remove orphan temp file %s: %s", item.name, exc)
        return removed


class S3TempImageStorage:
    """Optional S3 / R2 object storage backend with object-level expiration metadata."""

    backend_name = "s3"

    def __init__(self) -> None:
        try:
            import boto3  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "IMAGE_STORAGE_BACKEND=s3 requires 'boto3' to be installed."
            ) from exc
        self.bucket = os.getenv("S3_BUCKET", "").strip()
        if not self.bucket:
            raise RuntimeError("S3_BUCKET must be set when IMAGE_STORAGE_BACKEND=s3")
        self.prefix = os.getenv("S3_PREFIX", "postroom-temp/").strip().lstrip("/")
        endpoint = os.getenv("S3_ENDPOINT_URL", "").strip() or None
        self.client = boto3.client("s3", endpoint_url=endpoint)

    def _object_key(self, key: str) -> str:
        clean = Path(key).name
        return f"{self.prefix}{clean}" if self.prefix else clean

    def put_bytes(self, key: str, data: bytes, *, expires_at: str | None = None) -> str:
        obj_key = self._object_key(key)
        extra: dict[str, object] = {"ContentType": "image/png"}
        if expires_at:
            extra["Metadata"] = {"expires-at": expires_at}
        self.client.put_object(Bucket=self.bucket, Key=obj_key, Body=data, **extra)
        return Path(key).name

    def get_bytes(self, key: str) -> bytes | None:
        try:
            resp = self.client.get_object(Bucket=self.bucket, Key=self._object_key(key))
            return resp["Body"].read()
        except Exception:  # noqa: BLE001
            return None

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=self._object_key(key))
            return True
        except Exception:  # noqa: BLE001
            return False

    def local_path(self, key: str) -> Path | None:
        return None

    def delete(self, key: str) -> bool:
        self.client.delete_object(Bucket=self.bucket, Key=self._object_key(key))
        return True

    def sweep_orphans(self, active_keys: set[str], max_age_hours: float) -> int:
        # S3/R2 buckets should use native object-lifecycle expiration rules on S3_PREFIX.
        return 0


def get_storage() -> TempImageStorage:
    backend = os.getenv("IMAGE_STORAGE_BACKEND", "local_temp").strip().lower()
    if backend == "s3":
        return S3TempImageStorage()
    return LocalTempImageStorage()


async def run_cleanup_once(storage: TempImageStorage | None = None) -> dict[str, int]:
    """Delete expired images (never touching PUBLISHING) and sweep orphaned temp files."""
    import db

    active_storage = storage or get_storage()
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    retries_limit = max_delete_retries()
    # All DB work runs in a thread: this loop lives on the web server's event loop and SQLite calls
    # (busy_timeout up to 30s) would otherwise freeze every request.
    expired_rows = await asyncio.to_thread(db.list_expired_image_drafts, now_iso, max_retries=retries_limit)

    deleted_count = 0
    failed_count = 0
    for row in expired_rows:
        draft_id = int(row["id"])
        company_id = int(row["company_id"])
        raw_key = row.get("image_key") or ""
        raw_path = row.get("image_path") or ""
        key = raw_key.strip()
        legacy_path = raw_path.strip()

        # Atomic re-check: skip if a publish claimed it, or the user regenerated the image, after the query.
        if row.get("image_status") != STATUS_EXPIRED:
            claimed = await asyncio.to_thread(
                db.claim_image_for_expiry, draft_id, company_id, raw_key, raw_path, now_iso
            )
            if not claimed:
                continue

        try:
            if key:
                ok = await asyncio.to_thread(active_storage.delete, key)
            elif legacy_path:
                p = Path(legacy_path)
                if p.is_file():
                    await asyncio.to_thread(p.unlink)
                ok = True
            else:
                ok = True

            if ok:
                await asyncio.to_thread(db.mark_image_deleted, draft_id, company_id)
                deleted_count += 1
            else:
                await asyncio.to_thread(db.record_image_delete_failure, draft_id, company_id)
                failed_count += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("Image cleanup retry needed for draft %s: %s", draft_id, exc)
            await asyncio.to_thread(db.record_image_delete_failure, draft_id, company_id)
            failed_count += 1

    active_keys = await asyncio.to_thread(db.list_active_image_keys)
    orphans_removed = await asyncio.to_thread(
        active_storage.sweep_orphans,
        active_keys,
        retention_hours(),
    )
    return {
        "expired_checked": len(expired_rows),
        "deleted": deleted_count,
        "failed": failed_count,
        "orphans_removed": orphans_removed,
    }


async def cleanup_loop(stop_event: asyncio.Event) -> None:
    """Periodic background cleanup loop that runs independently of API requests."""
    while not stop_event.is_set():
        try:
            await run_cleanup_once()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error in image cleanup loop: %s", exc)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=cleanup_interval_seconds())
        except asyncio.TimeoutError:
            continue
