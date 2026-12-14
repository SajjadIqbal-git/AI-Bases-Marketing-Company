"""Persistent SQLite-backed video job management with atomic claiming and recovery."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any

import db
from video.pricing import CostEstimate, estimate_cost, validate_spend_limit
from video.storage import ACTIVE_JOB_STATES, ASSET_DELETED, ASSET_READY, compute_video_expiry_iso

logger = logging.getLogger("postroom.video.jobs")

STATUS_QUEUED = "QUEUED"
STATUS_CLAIMED = "CLAIMED"
STATUS_SUBMITTING = "SUBMITTING"
STATUS_PROCESSING = "PROCESSING"
STATUS_DOWNLOADING = "DOWNLOADING"
STATUS_COMPLETED = "COMPLETED"
STATUS_FAILED = "FAILED"
STATUS_CANCEL_REQUESTED = "CANCEL_REQUESTED"
STATUS_CANCELLED = "CANCELLED"
STATUS_EXPIRED = "EXPIRED"

TERMINAL_STATES = (STATUS_COMPLETED, STATUS_FAILED, STATUS_CANCELLED, STATUS_EXPIRED)


def _now_dt() -> datetime:
    return datetime.now(timezone.utc)


def _now_iso() -> str:
    return _now_dt().isoformat(timespec="seconds")


def _row_to_job(row: Any) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    try:
        data["settings"] = json.loads(data.get("settings_json") or "{}")
    except json.JSONDecodeError:
        data["settings"] = {}
    try:
        data["uploaded_urls"] = json.loads(data.get("uploaded_urls_json") or "[]")
    except json.JSONDecodeError:
        data["uploaded_urls"] = []
    return data


def _company_spend_last_24h(conn: Any, company_id: int) -> float:
    since = (_now_dt() - timedelta(hours=24)).isoformat(timespec="seconds")
    spent = conn.execute(
        """
        SELECT COALESCE(SUM(COALESCE(actual_cost_usd, estimated_cost_usd)), 0)
        FROM video_jobs
        WHERE company_id = ? AND created_at >= ?
          AND NOT (status IN ('FAILED', 'CANCELLED') AND COALESCE(provider_request_id, '') = ''
                   AND actual_cost_usd IS NULL)
        """,
        (company_id, since),
    ).fetchone()[0]
    return float(spent or 0.0)


def company_daily_budget(company_id: int) -> dict[str, float] | None:
    """The per-company 24 h video budget the next job is checked against (None when unlimited)."""
    from video.pricing import company_daily_spend_limit_usd

    cap = company_daily_spend_limit_usd()
    if cap <= 0:
        return None
    with db.session() as conn:
        spent = _company_spend_last_24h(conn, company_id)
    return {"limit_usd": round(cap, 4), "spent_usd": round(spent, 4), "remaining_usd": round(max(0.0, cap - spent), 4)}


def create_video_job(
    *,
    company_id: int,
    provider: str,
    model: str,
    generation_mode: str,
    prompt: str,
    settings: dict[str, Any],
    duration_seconds: int,
    resolution: str,
    cost_approved: bool,
    max_spend_usd: float | None = None,
    idempotency_key: str | None = None,
    max_attempts: int = 3,
    scene_count: int = 1,
    enforce_job_cap: bool = True,
    enforce_company_quota: bool = False,
    extra_cost_usd: float = 0.0,
    extra_cost_note: str | None = None,
) -> tuple[dict[str, Any], CostEstimate, bool]:
    """
    Validate cost approval & spend limit, enforce idempotency and per-company quotas, and persist a
    QUEUED job. Returns (job_dict, cost_estimate, created_new).
    """
    from video.pricing import CompanyQuotaError, company_daily_spend_limit_usd, company_max_active_jobs

    estimate = estimate_cost(
        model,
        resolution=resolution,
        duration_seconds=float(duration_seconds),
        scene_count=max(1, int(scene_count)),
        max_spend_usd=max_spend_usd,
        extra_usd=extra_cost_usd,
        extra_note=extra_cost_note,
    )
    if enforce_job_cap:
        validate_spend_limit(estimate, approved=cost_approved)

    clean_idem = (idempotency_key or "").strip() or None
    now = _now_iso()
    expires = compute_video_expiry_iso()
    settings_json = json.dumps(settings, sort_keys=True)

    with db.session() as conn:
        # BEGIN IMMEDIATE: the quota checks + insert are atomic, so parallel requests can't both slip
        # under the limit.
        if enforce_company_quota and not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        if clean_idem is not None:
            existing = conn.execute(
                "SELECT * FROM video_jobs WHERE company_id = ? AND idempotency_key = ?",
                (company_id, clean_idem),
            ).fetchone()
            if existing is not None:
                job = _row_to_job(existing)
                assert job is not None
                return job, estimate, False

        paid = estimate.estimated_total_usd > 0
        max_active = company_max_active_jobs() if (enforce_company_quota and paid) else 0
        if max_active > 0:
            # Only paid jobs count: free local renders are already serialized by the worker.
            active = conn.execute(
                f"SELECT COUNT(*) FROM video_jobs WHERE company_id = ? AND estimated_cost_usd > 0 "
                f"AND status IN ({','.join('?' * len(ACTIVE_JOB_STATES))})",
                (company_id, *ACTIVE_JOB_STATES),
            ).fetchone()[0]
            if int(active) >= max_active:
                raise CompanyQuotaError(
                    f"You already have {int(active)} videos in progress (limit {max_active}). "
                    "Wait for one to finish or cancel it, then try again."
                )
        daily_cap = company_daily_spend_limit_usd() if enforce_company_quota else 0.0
        if daily_cap > 0 and paid:
            spent = _company_spend_last_24h(conn, company_id)
            if float(spent) + estimate.estimated_total_usd > daily_cap:
                raise CompanyQuotaError(
                    f"Daily video budget reached: ${float(spent):.2f} used of ${daily_cap:.2f} in the last 24 hours "
                    f"(this video ~${estimate.estimated_total_usd:.2f}). Raise VIDEO_DAILY_SPEND_LIMIT_USD to allow more."
                )

        cur = conn.execute(
            """
            INSERT INTO video_jobs (
                company_id, idempotency_key, provider, model, generation_mode,
                prompt, settings_json, estimated_cost_usd, actual_cost_usd,
                cost_approved, status, attempt_count, max_attempts,
                created_at, updated_at, expires_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, 0, ?, ?, ?, ?)
            """,
            (
                company_id,
                clean_idem,
                provider,
                model,
                generation_mode,
                prompt.strip(),
                settings_json,
                estimate.estimated_total_usd,
                1 if cost_approved else 0,
                STATUS_QUEUED,
                max(1, int(max_attempts)),
                now,
                now,
                expires,
            ),
        )
        job_id = int(cur.lastrowid)
        row = conn.execute("SELECT * FROM video_jobs WHERE id = ?", (job_id,)).fetchone()
    job = _row_to_job(row)
    if job is None:
        raise RuntimeError("Video job was not saved")
    return job, estimate, True


def get_job(job_id: int) -> dict[str, Any] | None:
    with db.session() as conn:
        row = conn.execute("SELECT * FROM video_jobs WHERE id = ?", (job_id,)).fetchone()
    return _row_to_job(row)


def get_job_for_company(job_id: int, company_id: int) -> dict[str, Any] | None:
    with db.session() as conn:
        row = conn.execute(
            "SELECT * FROM video_jobs WHERE id = ? AND company_id = ?",
            (job_id, company_id),
        ).fetchone()
    return _row_to_job(row)


def list_company_jobs(company_id: int, *, limit: int = 25) -> list[dict[str, Any]]:
    with db.session() as conn:
        rows = conn.execute(
            """
            SELECT * FROM video_jobs
            WHERE company_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (company_id, max(1, min(100, int(limit)))),
        ).fetchall()
    return [job for r in rows if (job := _row_to_job(r)) is not None]


def list_source_image_drafts(company_id: int, *, limit: int = 12) -> list[dict[str, Any]]:
    with db.session() as conn:
        rows = conn.execute(
            """
            SELECT id, angle, caption, alt_text, image_format, visual_style, image_status, created_at
            FROM drafts
            WHERE company_id = ?
              AND COALESCE(image_status, '') != 'DELETED'
              AND (image_key IS NOT NULL OR image_path IS NOT NULL)
            ORDER BY id DESC
            LIMIT ?
            """,
            (company_id, max(1, min(50, int(limit)))),
        ).fetchall()
    return [dict(r) for r in rows]


def claim_next_job(worker_id: str) -> dict[str, Any] | None:
    """
    Atomically claim the oldest eligible QUEUED job (or unowned CANCEL_REQUESTED job
    needing status reconciliation) using BEGIN IMMEDIATE.
    Prevents two workers from claiming the same job.
    """
    now = _now_iso()
    conn = db.connect()
    try:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            """
            SELECT id, status FROM video_jobs
            WHERE (
                (status = ? AND (next_retry_at IS NULL OR next_retry_at <= ?))
                OR (status = ? AND worker_id IS NULL)
            )
            ORDER BY id ASC
            LIMIT 1
            """,
            (STATUS_QUEUED, now, STATUS_CANCEL_REQUESTED),
        ).fetchone()
        if row is None:
            conn.execute("COMMIT")
            return None
        job_id = int(row["id"])
        row_status = str(row["status"])
        new_status = STATUS_CANCEL_REQUESTED if row_status == STATUS_CANCEL_REQUESTED else STATUS_CLAIMED
        cur = conn.execute(
            """
            UPDATE video_jobs
            SET status = ?, worker_id = ?, claimed_at = ?, updated_at = ?
            WHERE id = ? AND status = ?
            """,
            (new_status, worker_id, now, now, job_id, row_status),
        )
        if cur.rowcount != 1:
            conn.execute("ROLLBACK")
            return None
        claimed = conn.execute("SELECT * FROM video_jobs WHERE id = ?", (job_id,)).fetchone()
        conn.execute("COMMIT")
        return _row_to_job(claimed)
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except Exception:  # noqa: BLE001
            pass
        raise
    finally:
        conn.close()


def mark_submitting(job_id: int) -> bool:
    now = _now_iso()
    with db.session() as conn:
        cur = conn.execute(
            """
            UPDATE video_jobs
            SET status = ?, attempt_count = attempt_count + 1, updated_at = ?
            WHERE id = ? AND status = ?
            """,
            (STATUS_SUBMITTING, now, job_id, STATUS_CLAIMED),
        )
    return cur.rowcount == 1


def save_provider_submission(
    job_id: int,
    *,
    provider_request_id: str,
    uploaded_urls: list[str] | tuple[str, ...] = (),
) -> None:
    now = _now_iso()
    with db.session() as conn:
        # Preserve a user cancellation that arrived while we were submitting; the worker's poll loop
        # will then send the provider cancel instead of silently running a paid job to completion.
        conn.execute(
            """
            UPDATE video_jobs
            SET provider_request_id = ?,
                uploaded_urls_json = ?,
                status = CASE WHEN status = 'CANCEL_REQUESTED' THEN status ELSE ? END,
                updated_at = ?
            WHERE id = ? AND status NOT IN ('CANCELLED', 'COMPLETED', 'FAILED')
            """,
            (
                provider_request_id,
                json.dumps(list(uploaded_urls)),
                STATUS_PROCESSING,
                now,
                job_id,
            ),
        )


def mark_processing(job_id: int) -> None:
    """Provider renders are running (used by multi-request pipelines that keep no single request id)."""
    with db.session() as conn:
        conn.execute(
            """
            UPDATE video_jobs SET status = ?, updated_at = ?
            WHERE id = ? AND status NOT IN ('CANCEL_REQUESTED', 'CANCELLED', 'COMPLETED', 'FAILED')
            """,
            (STATUS_PROCESSING, _now_iso(), job_id),
        )


def mark_downloading(job_id: int) -> None:
    with db.session() as conn:
        conn.execute(
            """
            UPDATE video_jobs SET status = ?, updated_at = ?
            WHERE id = ? AND status NOT IN ('CANCEL_REQUESTED', 'CANCELLED', 'COMPLETED', 'FAILED')
            """,
            (STATUS_DOWNLOADING, _now_iso(), job_id),
        )


def touch_job(job_id: int) -> None:
    """Heartbeat: refresh updated_at while a worker actively owns the job (prevents false recovery)."""
    with db.session() as conn:
        conn.execute(
            """
            UPDATE video_jobs SET updated_at = ?
            WHERE id = ? AND status IN ('CLAIMED', 'SUBMITTING', 'PROCESSING', 'DOWNLOADING', 'CANCEL_REQUESTED')
            """,
            (_now_iso(), job_id),
        )


def finalize_lost_claim(job_id: int) -> str:
    """Called when a worker could not start a claimed job. Completes a pending cancel instead of
    leaving the job stuck in CANCEL_REQUESTED with a worker_id that no one will ever reclaim."""
    job = get_job(job_id)
    if job is None:
        return STATUS_FAILED
    if job["status"] == STATUS_CANCEL_REQUESTED and not (job.get("provider_request_id") or "").strip():
        mark_cancelled(job_id, "Cancelled by user before submission.")
        return STATUS_CANCELLED
    return str(job["status"])


def record_spend(job_id: int, usd: float) -> None:
    """Add provider spend as it happens (multi-render pipelines), so failed/retried attempts still count
    toward the daily budget and a retry that reuses finished clips is not billed twice."""
    if not usd or usd <= 0:
        return
    with db.session() as conn:
        conn.execute(
            "UPDATE video_jobs SET actual_cost_usd = COALESCE(actual_cost_usd, 0) + ?, updated_at = ? WHERE id = ?",
            (round(float(usd), 4), _now_iso(), job_id),
        )


def mark_completed(
    job_id: int,
    *,
    actual_cost_usd: float | None = None,
) -> str:
    """Complete the job unless the user cancelled it meanwhile. Returns the resulting status."""
    now = _now_iso()
    expires = compute_video_expiry_iso()
    with db.session() as conn:
        cur = conn.execute(
            """
            UPDATE video_jobs
            SET status = ?,
                actual_cost_usd = COALESCE(?, actual_cost_usd),
                completed_at = ?,
                updated_at = ?,
                expires_at = ?,
                error_code = NULL,
                error_message = NULL
            WHERE id = ? AND status NOT IN (?, ?)
            """,
            (STATUS_COMPLETED, actual_cost_usd, now, now, expires, job_id, STATUS_CANCELLED, STATUS_CANCEL_REQUESTED),
        )
        if cur.rowcount == 1:
            return STATUS_COMPLETED
        row = conn.execute("SELECT status FROM video_jobs WHERE id = ?", (job_id,)).fetchone()
    status = str(row["status"]) if row is not None else STATUS_FAILED
    if status == STATUS_CANCEL_REQUESTED:
        mark_cancelled(job_id, "Cancelled by user.")
        return STATUS_CANCELLED
    return status


def mark_failed_or_retry(
    job_id: int,
    *,
    error_code: str,
    error_message: str,
    retryable: bool,
    base_backoff_seconds: float = 5.0,
) -> str:
    """Transition job to QUEUED with exponential backoff if retryable and attempts remain, else FAILED."""
    job = get_job(job_id)
    if job is None:
        return STATUS_FAILED
    if job["status"] in (STATUS_CANCELLED, STATUS_COMPLETED):
        return str(job["status"])
    if job["status"] == STATUS_CANCEL_REQUESTED:
        # Never re-queue (and re-bill) a job the user asked to cancel.
        mark_cancelled(job_id, f"Cancelled by user ({error_code}).")
        return STATUS_CANCELLED
    attempts = int(job["attempt_count"])
    max_attempts = int(job["max_attempts"])
    # Polling-phase retries (provider_request_id already saved) skip mark_submitting, so they are
    # counted here; otherwise a timed-out poll would be re-queued forever.
    has_request = bool((job.get("provider_request_id") or "").strip())
    now_dt = _now_dt()
    now_iso = now_dt.isoformat(timespec="seconds")

    if retryable and attempts < max_attempts:
        delay = base_backoff_seconds * (2 ** max(0, attempts - 1))
        next_retry = (now_dt + timedelta(seconds=delay)).isoformat(timespec="seconds")
        with db.session() as conn:
            conn.execute(
                """
                UPDATE video_jobs
                SET status = ?,
                    worker_id = NULL,
                    claimed_at = NULL,
                    next_retry_at = ?,
                    attempt_count = attempt_count + ?,
                    error_code = ?,
                    error_message = ?,
                    updated_at = ?
                WHERE id = ? AND status NOT IN ('CANCELLED', 'COMPLETED', 'CANCEL_REQUESTED')
                """,
                (
                    STATUS_QUEUED,
                    next_retry,
                    1 if has_request else 0,
                    error_code,
                    error_message[:500],
                    now_iso,
                    job_id,
                ),
            )
        return STATUS_QUEUED

    with db.session() as conn:
        conn.execute(
            """
            UPDATE video_jobs
            SET status = ?,
                worker_id = NULL,
                error_code = ?,
                error_message = ?,
                updated_at = ?
            WHERE id = ? AND status NOT IN ('CANCELLED', 'COMPLETED')
            """,
            (STATUS_FAILED, error_code, error_message[:500], now_iso, job_id),
        )
    return STATUS_FAILED


def request_cancel(job_id: int, company_id: int) -> dict[str, Any] | None:
    """Cancel a QUEUED job immediately, or mark active jobs CANCEL_REQUESTED."""
    now = _now_iso()
    with db.session() as conn:
        row = conn.execute(
            "SELECT * FROM video_jobs WHERE id = ? AND company_id = ?",
            (job_id, company_id),
        ).fetchone()
        if row is None:
            return None
        status = str(row["status"])
        if status == STATUS_QUEUED and (row["provider_request_id"] or "").strip():
            # A re-queued polling job already has a live (billing) remote request: let a worker
            # reconcile it so the provider cancel is actually sent and CDN uploads are cleaned.
            conn.execute(
                """
                UPDATE video_jobs SET status = ?, worker_id = NULL, claimed_at = NULL, updated_at = ?
                WHERE id = ? AND status = ?
                """,
                (STATUS_CANCEL_REQUESTED, now, job_id, STATUS_QUEUED),
            )
        elif status == STATUS_QUEUED:
            conn.execute(
                "UPDATE video_jobs SET status = ?, updated_at = ? WHERE id = ? AND status = ?",
                (STATUS_CANCELLED, now, job_id, STATUS_QUEUED),
            )
        elif status in (STATUS_CLAIMED, STATUS_SUBMITTING, STATUS_PROCESSING, STATUS_DOWNLOADING):
            conn.execute(
                "UPDATE video_jobs SET status = ?, updated_at = ? WHERE id = ?",
                (STATUS_CANCEL_REQUESTED, now, job_id),
            )
        updated = conn.execute("SELECT * FROM video_jobs WHERE id = ?", (job_id,)).fetchone()
    return _row_to_job(updated)


def record_cancel_attempt(job_id: int, *, error_code: str, error_message: str) -> None:
    """Record cancellation status/error while preserving CANCEL_REQUESTED."""
    now = _now_iso()
    with db.session() as conn:
        conn.execute(
            """
            UPDATE video_jobs
            SET error_code = ?, error_message = ?, updated_at = ?
            WHERE id = ? AND status = ?
            """,
            (error_code, error_message[:500], now, job_id, STATUS_CANCEL_REQUESTED),
        )


def mark_cancelled(job_id: int, reason: str = "Cancelled by user.") -> bool:
    now = _now_iso()
    with db.session() as conn:
        cur = conn.execute(
            """
            UPDATE video_jobs
            SET status = ?, error_code = 'cancelled', error_message = ?, updated_at = ?
            WHERE id = ? AND status != ?
            """,
            (STATUS_CANCELLED, reason[:500], now, job_id, STATUS_COMPLETED),
        )
    return cur.rowcount == 1


def recover_interrupted_jobs(stale_after_seconds: int = 300) -> dict[str, int]:
    """
    Recover jobs left in CLAIMED/SUBMITTING/PROCESSING/DOWNLOADING/CANCEL_REQUESTED after a crash.
    - If status is CANCEL_REQUESTED with provider_request_id: keep CANCEL_REQUESTED and clear
      worker_id so a worker reconciles cancellation without resubmitting.
    - If provider_request_id is already saved: re-queue for status polling (no duplicate submit).
    - If status is CLAIMED and provider_request_id is NULL: safe to re-queue (not submitted yet).
    - If status is SUBMITTING/PROCESSING/DOWNLOADING/CANCEL_REQUESTED and provider_request_id is NULL:
      remote submission outcome is uncertain; DO NOT automatically resubmit. Mark FAILED with
      error_code='submission_uncertain_manual_review' for manual reconciliation.
    """
    cutoff = (_now_dt() - timedelta(seconds=stale_after_seconds)).isoformat(timespec="seconds")
    with db.session() as conn:
        rows = conn.execute(
            """
            SELECT * FROM video_jobs
            WHERE status IN ('CLAIMED', 'SUBMITTING', 'PROCESSING', 'DOWNLOADING', 'CANCEL_REQUESTED')
              AND updated_at <= ?
            """,
            (cutoff,),
        ).fetchall()
        return _recover_rows(conn, rows)


def _pid_alive(pid: int) -> bool:
    try:
        import psutil  # type: ignore[import-not-found]
    except ImportError:
        return True  # cannot tell: leave it to the stale-time recovery
    try:
        return psutil.pid_exists(pid)
    except Exception:  # noqa: BLE001
        return True


def recover_jobs_of_dead_workers(hostname: str) -> dict[str, int]:
    """Recover active jobs whose owning worker process on this host has exited (reload/crash).

    Worker ids are "<host>-<pid>-<slot>". Jobs owned by a live process (e.g. a separate
    `python -m video.worker`) are left alone.
    """
    prefix = f"{hostname}-"
    my_pid = os.getpid()
    with db.session() as conn:
        rows = conn.execute(
            """
            SELECT * FROM video_jobs
            WHERE status IN ('CLAIMED', 'SUBMITTING', 'PROCESSING', 'DOWNLOADING', 'CANCEL_REQUESTED')
              AND worker_id IS NOT NULL
            """
        ).fetchall()
        dead = []
        for row in rows:
            wid = str(row["worker_id"] or "")
            if not wid.startswith(prefix):
                continue
            try:
                pid = int(wid[len(prefix):].split("-", 1)[0])
            except ValueError:
                continue
            if pid != my_pid and not _pid_alive(pid):
                dead.append(row)
        return _recover_rows(conn, dead)


def _recover_rows(conn: Any, rows: list[Any]) -> dict[str, int]:
    now = _now_iso()
    resumed_polling = 0
    requeued = 0
    manual_review = 0
    cancel_reconcile = 0
    for row in rows:
        job_id = int(row["id"])
        status = str(row["status"])
        req_id = (row["provider_request_id"] or "").strip()
        attempts = int(row["attempt_count"])
        max_attempts = int(row["max_attempts"])
        if status == STATUS_CANCEL_REQUESTED and req_id:
            conn.execute(
                """
                UPDATE video_jobs
                SET worker_id = NULL, claimed_at = NULL, updated_at = ?
                WHERE id = ?
                """,
                (now, job_id),
            )
            cancel_reconcile += 1
        elif req_id:
            conn.execute(
                """
                UPDATE video_jobs
                SET status = ?, worker_id = NULL, claimed_at = NULL, updated_at = ?
                WHERE id = ?
                """,
                (STATUS_QUEUED, now, job_id),
            )
            resumed_polling += 1
        elif status == STATUS_CANCEL_REQUESTED:
            conn.execute(
                """
                UPDATE video_jobs
                SET status = ?, worker_id = NULL, claimed_at = NULL, error_code = 'cancelled',
                    error_message = 'Cancelled by user (worker restarted before submission completed).',
                    updated_at = ?
                WHERE id = ?
                """,
                (STATUS_CANCELLED, now, job_id),
            )
            cancel_reconcile += 1
        elif attempts < max_attempts and (
            status == STATUS_CLAIMED
            or str(row["provider"] or "") in ("local_animated", "stock", "openai_video", "free_engine")
            # Multi-request pipelines (presenter reel, multi-scene) keep no single request id; once
            # PROCESSING they re-run safely and reuse every clip already downloaded to the job folder.
            or status in (STATUS_PROCESSING, STATUS_DOWNLOADING)
        ):
            # Not yet submitted externally, or a local render that is safe to simply redo.
            conn.execute(
                """
                UPDATE video_jobs
                SET status = ?, worker_id = NULL, claimed_at = NULL,
                    error_code = 'worker_restarted',
                    error_message = 'Recovered claimed job before external submission.',
                    updated_at = ?
                WHERE id = ?
                """,
                (STATUS_QUEUED, now, job_id),
            )
            requeued += 1
        else:
            conn.execute(
                """
                UPDATE video_jobs
                SET status = ?,
                    worker_id = NULL,
                    claimed_at = NULL,
                    error_code = 'submission_uncertain_manual_review',
                    error_message = 'Worker restarted during external submission; remote outcome uncertain. Manual review required to prevent duplicate charges.',
                    updated_at = ?
                WHERE id = ?
                """,
                (STATUS_FAILED, now, job_id),
            )
            manual_review += 1

    return {
        "resumed_polling": resumed_polling,
        "requeued": requeued,
        "manual_review": manual_review,
        "cancel_reconcile": cancel_reconcile,
    }


def create_video_asset(
    *,
    job_id: int,
    company_id: int,
    asset_type: str,
    storage_key: str,
    content_type: str,
    size_bytes: int,
    sha256: str,
    expires_at: str | None = None,
) -> dict[str, Any]:
    now = _now_iso()
    exp = expires_at or compute_video_expiry_iso()
    with db.session() as conn:
        # A retried job rewrites the same file (same storage_key). Drop the stale row first: otherwise the
        # older row expires sooner and the cleanup task deletes the file the new row still points to.
        conn.execute(
            "DELETE FROM video_assets WHERE job_id = ? AND storage_key = ? AND status = ?",
            (job_id, storage_key, ASSET_READY),
        )
        cur = conn.execute(
            """
            INSERT INTO video_assets (
                job_id, company_id, asset_type, storage_key, content_type,
                size_bytes, sha256, status, expires_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                company_id,
                asset_type,
                storage_key,
                content_type,
                size_bytes,
                sha256,
                ASSET_READY,
                exp,
                now,
            ),
        )
        asset_id = int(cur.lastrowid)
        row = conn.execute("SELECT * FROM video_assets WHERE id = ?", (asset_id,)).fetchone()
    return dict(row)


def list_job_assets(job_id: int, company_id: int) -> list[dict[str, Any]]:
    with db.session() as conn:
        rows = conn.execute(
            """
            SELECT * FROM video_assets
            WHERE job_id = ? AND company_id = ?
            ORDER BY id DESC
            """,
            (job_id, company_id),
        ).fetchall()
    return [dict(r) for r in rows]


def list_expired_assets(now_iso: str, *, max_retries: int = 5) -> list[dict[str, Any]]:
    placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
    with db.session() as conn:
        rows = conn.execute(
            f"""
            SELECT a.* FROM video_assets a
            JOIN video_jobs j ON j.id = a.job_id
            WHERE a.status != ?
              AND a.expires_at IS NOT NULL
              AND a.expires_at <= ?
              AND COALESCE(a.delete_attempts, 0) < ?
              AND j.status NOT IN ({placeholders})
            """,
            (ASSET_DELETED, now_iso, max_retries, *ACTIVE_JOB_STATES),
        ).fetchall()
    return [dict(r) for r in rows]


def mark_asset_deleted(asset_id: int) -> None:
    with db.session() as conn:
        conn.execute(
            "UPDATE video_assets SET status = ?, deleted_at = ? WHERE id = ?",
            (ASSET_DELETED, _now_iso(), asset_id),
        )


def record_asset_delete_failure(asset_id: int) -> None:
    with db.session() as conn:
        conn.execute(
            "UPDATE video_assets SET delete_attempts = COALESCE(delete_attempts, 0) + 1 WHERE id = ?",
            (asset_id,),
        )


def mark_expired_terminal_jobs(now_iso: str) -> int:
    with db.session() as conn:
        cur = conn.execute(
            """
            UPDATE video_jobs
            SET status = ?, updated_at = ?
            WHERE status IN ('COMPLETED', 'FAILED', 'CANCELLED')
              AND expires_at IS NOT NULL
              AND expires_at <= ?
            """,
            (STATUS_EXPIRED, now_iso, now_iso),
        )
    return cur.rowcount


def list_protected_job_ids() -> set[int]:
    placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
    with db.session() as conn:
        rows = conn.execute(
            f"SELECT id FROM video_jobs WHERE status IN ({placeholders})",
            ACTIVE_JOB_STATES,
        ).fetchall()
    return {int(r["id"]) for r in rows}


def delete_video_job(job_id: int, company_id: int) -> bool:
    """Permanently delete a video job and its child assets/publications for the given company."""
    with db.session() as conn:
        conn.execute(
            "DELETE FROM video_assets WHERE job_id = ? AND company_id = ?",
            (job_id, company_id),
        )
        conn.execute(
            "DELETE FROM video_publications WHERE job_id = ? AND company_id = ?",
            (job_id, company_id),
        )
        cur = conn.execute(
            "DELETE FROM video_jobs WHERE id = ? AND company_id = ?",
            (job_id, company_id),
        )
    return cur.rowcount == 1
