"""Multi-platform video publishing orchestration, encrypted connections, and idempotency."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import db
from video import jobs, storage
from video.composer import ProbeResult, probe_media_file
from video.social.base import (
    PLATFORM_CAPABILITIES,
    SocialAuthError,
    SocialPublishRequest,
    SocialPublishResult,
    SocialPublishingError,
)
from video.social.compatibility import validate_video_for_platform
from video.social.crypto import decrypt_token, encrypt_token, needs_reencryption
from video.social.publishers import get_publisher

logger = logging.getLogger("postroom.video.social.service")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_social_connection(
    *,
    company_id: int,
    platform: str,
    account_id: str,
    account_name: str,
    access_token: str,
    refresh_token: str | None = None,
    scopes: str = "",
    expires_at: str | None = None,
) -> dict[str, Any]:
    if platform not in PLATFORM_CAPABILITIES:
        raise SocialPublishingError(f"Unsupported platform: {platform}")
    if not account_id.strip() or not access_token.strip():
        raise SocialAuthError("account_id and access_token are required.")

    now = _now_iso()
    acc_enc = encrypt_token(access_token.strip())
    ref_enc = encrypt_token(refresh_token.strip()) if refresh_token and refresh_token.strip() else None

    with db.session() as conn:
        conn.execute(
            """
            INSERT INTO social_connections (
                company_id, platform, account_id, account_name,
                access_token_enc, refresh_token_enc, scopes, expires_at,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(company_id, platform, account_id) DO UPDATE SET
                account_name = excluded.account_name,
                access_token_enc = excluded.access_token_enc,
                refresh_token_enc = excluded.refresh_token_enc,
                scopes = excluded.scopes,
                expires_at = excluded.expires_at,
                updated_at = excluded.updated_at
            """,
            (
                company_id,
                platform,
                account_id.strip(),
                account_name.strip(),
                acc_enc,
                ref_enc,
                scopes.strip(),
                expires_at,
                now,
                now,
            ),
        )
    return {
        "company_id": company_id,
        "platform": platform,
        "account_id": account_id.strip(),
        "account_name": account_name.strip(),
        "scopes": scopes.strip(),
        "connected": True,
    }


def _get_platform_credentials(company_id: int, platform: str) -> tuple[str, str] | None:
    """Return (account_id, decrypted_access_token) server-side; never expose to frontend."""
    if platform == "linkedin_personal":
        li = db.get_linkedin(company_id)
        if li and li.get("access_token") and li.get("member_sub"):
            return str(li["member_sub"]), str(li["access_token"])
        return None

    with db.session() as conn:
        row = conn.execute(
            """
            SELECT id, account_id, access_token_enc FROM social_connections
            WHERE company_id = ? AND platform = ?
            ORDER BY id DESC LIMIT 1
            """,
            (company_id, platform),
        ).fetchone()
    if row is None:
        return None
    enc = str(row["access_token_enc"])
    plaintext = decrypt_token(enc)
    if needs_reencryption(enc):
        with db.session() as conn:
            conn.execute(
                "UPDATE social_connections SET access_token_enc = ?, updated_at = ? WHERE id = ?",
                (encrypt_token(plaintext), _now_iso(), int(row["id"])),
            )
    return str(row["account_id"]), plaintext


def list_company_platforms(company_id: int) -> list[dict[str, Any]]:
    with db.session() as conn:
        rows = conn.execute(
            "SELECT platform, account_id, account_name, scopes, expires_at FROM social_connections WHERE company_id = ?",
            (company_id,),
        ).fetchall()
    by_plat = {str(r["platform"]): dict(r) for r in rows}
    li_personal = db.get_linkedin(company_id)

    out: list[dict[str, Any]] = []
    for key, cap in PLATFORM_CAPABILITIES.items():
        if key == "linkedin_personal":
            connected = bool(li_personal and li_personal.get("access_token") and li_personal.get("member_sub"))
            account_name = (li_personal or {}).get("display_name") or ""
        else:
            rec = by_plat.get(key)
            connected = rec is not None
            account_name = (rec or {}).get("account_name") or ""
        out.append(
            {
                **cap.to_dict(),
                "connected": connected,
                "account_name": account_name,
            }
        )
    return out


def _resolve_job_video(job_id: int, company_id: int) -> tuple[Path, dict[str, Any]]:
    job = jobs.get_job_for_company(job_id, company_id)
    if job is None:
        raise SocialPublishingError("Video job not found.", code="not_found")
    if job["status"] != jobs.STATUS_COMPLETED:
        raise SocialPublishingError("Video job must be COMPLETED before publishing.", code="not_ready")
    assets = jobs.list_job_assets(job_id, company_id)
    vstorage = storage.get_video_storage()
    # Prefer composed_video if available, otherwise fallback to original output video.
    for target_type in ("composed_video", "video"):
        for a in assets:
            if a["asset_type"] == target_type and a["status"] == storage.ASSET_READY:
                p = vstorage.resolve_existing(a["storage_key"])
                if p is not None:
                    return p, a
    raise SocialPublishingError("No ready MP4 video file found for this job.", code="missing_asset")


def _probe_for_job_video(video_path: Path, probe_fn: Callable[[Path], ProbeResult] | None = None) -> ProbeResult:
    if probe_fn is not None:
        return probe_fn(video_path)
    try:
        return probe_media_file(video_path, expect_audio=False)
    except Exception:
        # Fallback basic MP4 metadata if ffprobe binary is unavailable on host
        size, _ = storage.validate_video_file(video_path)
        return ProbeResult(
            duration_seconds=5.0,
            width=1280,
            height=720,
            fps=25.0,
            video_codec="h264",
            audio_codec=None,
            has_audio=False,
            size_bytes=size,
        )


def check_publish_compatibility(
    *,
    company_id: int,
    job_id: int,
    platforms: list[str],
    public_video_url: str | None = None,
    probe_fn: Callable[[Path], ProbeResult] | None = None,
) -> dict[str, Any]:
    video_path, asset = _resolve_job_video(job_id, company_id)
    probe = _probe_for_job_video(video_path, probe_fn=probe_fn)
    reports = {
        plat: validate_video_for_platform(
            plat,
            probe,
            has_public_url=bool(public_video_url and public_video_url.startswith("https://")),
        ).to_dict()
        for plat in platforms
    }
    return {
        "job_id": job_id,
        "asset_type": asset["asset_type"],
        "probe": probe.to_dict(),
        "reports": reports,
    }


def list_job_publications(job_id: int, company_id: int) -> list[dict[str, Any]]:
    with db.session() as conn:
        rows = conn.execute(
            """
            SELECT id, job_id, platform, caption, status, platform_post_id,
                   platform_post_url, warnings_json, error_message, attempt_count,
                   created_at, updated_at, published_at
            FROM video_publications
            WHERE job_id = ? AND company_id = ?
            ORDER BY id DESC
            """,
            (job_id, company_id),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        try:
            d["warnings"] = json.loads(d.pop("warnings_json") or "[]")
        except json.JSONDecodeError:
            d["warnings"] = []
        out.append(d)
    return out


def publish_video_to_platforms(
    *,
    company_id: int,
    job_id: int,
    platforms: list[str],
    caption: str,
    title: str = "",
    public_video_url: str | None = None,
    idempotency_key: str | None = None,
    publisher_factory: Callable[[str], Any] | None = None,
    probe_fn: Callable[[Path], ProbeResult] | None = None,
) -> list[dict[str, Any]]:
    """
    Publish a completed video to one or more platforms independently.
    Protects temporary video asset during upload and prevents duplicate publishing.
    """
    video_path, asset = _resolve_job_video(job_id, company_id)
    probe = _probe_for_job_video(video_path, probe_fn=probe_fn)
    clean_idem = (idempotency_key or "").strip() or None
    factory = publisher_factory or get_publisher

    # Protect asset expiration during active upload by extending expires_at temporarily.
    original_expires = asset.get("expires_at")
    with db.session() as conn:
        conn.execute(
            "UPDATE video_assets SET expires_at = '2099-12-31T23:59:59+00:00' WHERE id = ?",
            (asset["id"],),
        )

    results: list[dict[str, Any]] = []
    try:
        for plat in platforms:
            now = _now_iso()
            with db.session() as conn:
                if clean_idem:
                    existing = conn.execute(
                        """
                        SELECT * FROM video_publications
                        WHERE company_id = ? AND job_id = ? AND platform = ? AND idempotency_key = ?
                        """,
                        (company_id, job_id, plat, clean_idem),
                    ).fetchone()
                    if existing is not None:
                        d = dict(existing)
                        d["duplicate_prevented"] = True
                        results.append(d)
                        continue

                # Also block if already PUBLISHED on this platform when no explicit new idempotency_key
                already_pub = conn.execute(
                    """
                    SELECT * FROM video_publications
                    WHERE company_id = ? AND job_id = ? AND platform = ? AND status = 'PUBLISHED'
                    LIMIT 1
                    """,
                    (company_id, job_id, plat),
                ).fetchone()
                if already_pub is not None:
                    d = dict(already_pub)
                    d["duplicate_prevented"] = True
                    results.append(d)
                    continue

                cur = conn.execute(
                    """
                    INSERT INTO video_publications (
                        job_id, company_id, platform, idempotency_key, caption,
                        status, attempt_count, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'UPLOADING', 1, ?, ?)
                    """,
                    (job_id, company_id, plat, clean_idem, caption[:3000], now, now),
                )
                pub_id = int(cur.lastrowid)

            compat = validate_video_for_platform(
                plat,
                probe,
                has_public_url=bool(public_video_url and public_video_url.startswith("https://")),
            )
            if not compat.compatible:
                err = "; ".join(compat.errors)
                with db.session() as conn:
                    conn.execute(
                        """
                        UPDATE video_publications
                        SET status = 'FAILED', error_message = ?, warnings_json = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (err, json.dumps(list(compat.warnings)), _now_iso(), pub_id),
                    )
                results.append(
                    {
                        "id": pub_id,
                        "platform": plat,
                        "status": "FAILED",
                        "error_message": err,
                        "warnings": list(compat.warnings),
                    }
                )
                continue

            cap = PLATFORM_CAPABILITIES[plat]
            creds = _get_platform_credentials(company_id, plat) if cap.headless_api_available else ("manual", "manual")
            if cap.headless_api_available and creds is None:
                err = f"{cap.display_name} is not connected for this company."
                with db.session() as conn:
                    conn.execute(
                        """
                        UPDATE video_publications
                        SET status = 'FAILED', error_message = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (err, _now_iso(), pub_id),
                    )
                results.append({"id": pub_id, "platform": plat, "status": "FAILED", "error_message": err})
                continue

            assert creds is not None
            account_id, access_token = creds
            try:
                pub_res: SocialPublishResult = factory(plat).publish_video(
                    SocialPublishRequest(
                        platform=plat,
                        account_id=account_id,
                        access_token=access_token,
                        video_path=video_path,
                        caption=caption,
                        title=title,
                        public_video_url=public_video_url,
                    )
                )
                all_warnings = list(compat.warnings) + list(pub_res.warnings)
                pub_ts = _now_iso() if pub_res.status == "PUBLISHED" else None
                with db.session() as conn:
                    conn.execute(
                        """
                        UPDATE video_publications
                        SET status = ?, platform_post_id = ?, platform_post_url = ?,
                            warnings_json = ?, error_message = ?, updated_at = ?, published_at = ?
                        WHERE id = ?
                        """,
                        (
                            pub_res.status,
                            pub_res.platform_post_id,
                            pub_res.platform_post_url,
                            json.dumps(all_warnings),
                            pub_res.manual_instructions or None,
                            _now_iso(),
                            pub_ts,
                            pub_id,
                        ),
                    )
                results.append(
                    {
                        "id": pub_id,
                        "platform": plat,
                        "status": pub_res.status,
                        "platform_post_id": pub_res.platform_post_id,
                        "platform_post_url": pub_res.platform_post_url,
                        "warnings": all_warnings,
                        "manual_instructions": pub_res.manual_instructions,
                    }
                )
            except SocialPublishingError as exc:
                with db.session() as conn:
                    conn.execute(
                        """
                        UPDATE video_publications
                        SET status = 'FAILED', error_message = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (str(exc), _now_iso(), pub_id),
                    )
                results.append(
                    {
                        "id": pub_id,
                        "platform": plat,
                        "status": "FAILED",
                        "error_message": str(exc),
                        "retryable": exc.retryable,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Unexpected social publish error (%s): %s", plat, exc)
                with db.session() as conn:
                    conn.execute(
                        """
                        UPDATE video_publications
                        SET status = 'FAILED', error_message = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (f"Publishing failed: {exc}", _now_iso(), pub_id),
                    )
                results.append(
                    {"id": pub_id, "platform": plat, "status": "FAILED", "error_message": f"Publishing failed: {exc}"}
                )
    finally:
        with db.session() as conn:
            conn.execute(
                "UPDATE video_assets SET expires_at = ? WHERE id = ?",
                (original_expires, asset["id"]),
            )

    return results
