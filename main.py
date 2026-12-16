from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import bcrypt
from dotenv import load_dotenv
from fastapi import FastAPI, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.middleware.sessions import SessionMiddleware

import db
import generate
import linkedin
import temp_storage
import theme
from guidelines.brand_guidelines import resolve_brand_guidelines
from guidelines.visual_styles import LINKEDIN_FORMATS, VISUAL_STYLES
from video.router import page_router as video_page_router, router as video_router
from video.social import apps as social_apps, oauth as social_oauth
from video.storage import video_cleanup_loop

load_dotenv()

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
FRONTEND_DIST = FRONTEND / "dist"
logger = logging.getLogger("postroom")
_cleanup_task: asyncio.Task[None] | None = None
_video_cleanup_task: asyncio.Task[None] | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _cleanup_task, _video_cleanup_task
    db.init_db()
    try:
        stuck = db.recover_stuck_publishing()
        if stuck:
            logger.warning("%d LinkedIn publish(es) were interrupted by a restart; flagged for user check.", stuck)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Publish recovery check failed: %s", exc)
    stop_event = asyncio.Event()
    _cleanup_task = asyncio.create_task(temp_storage.cleanup_loop(stop_event))
    _video_cleanup_task = asyncio.create_task(video_cleanup_loop(stop_event))
    import threading

    worker_stop = threading.Event()
    worker_thread: threading.Thread | None = None
    if _env_bool("VIDEO_WORKER_EMBEDDED", False):
        from video.worker import start_embedded_worker

        worker_thread = start_embedded_worker(worker_stop)
        logger.info("Embedded video worker started (VIDEO_WORKER_EMBEDDED=true).")
    try:
        yield
    finally:
        worker_stop.set()
        stop_event.set()
        for task in (_cleanup_task, _video_cleanup_task):
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        _cleanup_task = None
        _video_cleanup_task = None
        if worker_thread is not None:
            # Let the worker release its DB connection before reload/exit; it is a daemon thread,
            # so a long in-flight job cannot block shutdown beyond this bound (its claim is recovered later).
            await asyncio.to_thread(worker_thread.join, 5.0)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "").strip()
    if not raw:
        return []
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


if not os.getenv("SESSION_SECRET", "").strip():
    logger.warning(
        "SESSION_SECRET is not set: using a random per-process key. Every restart (and every extra "
        "uvicorn worker) will log users out. Set SESSION_SECRET in .env before any demo or deployment."
    )

def _is_production() -> bool:
    return _env_bool("APP_PRODUCTION", os.getenv("APP_ENV", "").strip().lower() == "production")


app = FastAPI(title="Postroom", lifespan=lifespan)
app.include_router(video_page_router)
app.include_router(video_router)
app.add_middleware(
    SessionMiddleware,
    secret_key=os.getenv("SESSION_SECRET", "").strip() or secrets.token_urlsafe(32),
    same_site="lax",
    https_only=_env_bool("SESSION_HTTPS_ONLY", False),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    # Any localhost port is only trusted outside production (set APP_ENV=production on the server).
    allow_origin_regex=None if _is_production() else r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Accept", "Content-Type"],
)

_UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def _origin_allowed(request: Request, origin: str) -> bool:
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(origin)
    except ValueError:
        return False
    if not parts.scheme or not parts.netloc:
        return False
    host_header = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").strip().lower()
    if parts.netloc.lower() == host_header:
        return True
    if not _is_production() and parts.scheme in ("http", "https") and parts.hostname in ("localhost", "127.0.0.1"):
        return True
    normalized = f"{parts.scheme}://{parts.netloc}".lower()
    return normalized in {o.lower() for o in _allowed_origins()}


@app.middleware("http")
async def csrf_origin_guard(request: Request, call_next):
    """CSRF defence for cookie-authenticated form/JSON posts: browsers always send Origin (or at least
    Referer) on cross-site POSTs, so a POST whose Origin is another site is rejected. Requests without
    either header (curl, server-to-server, tests) are not browser CSRF and are allowed."""
    if request.method in _UNSAFE_METHODS:
        origin = (request.headers.get("origin") or "").strip()
        if not origin or origin == "null":
            origin = (request.headers.get("referer") or "").strip() or origin
        if origin and (origin == "null" or not _origin_allowed(request, origin)):
            return JSONResponse({"ok": False, "message": "Cross-site request blocked."}, status_code=403)
    return await call_next(request)


# Simple in-process login throttle (per IP + email): stops password brute forcing on a demo server.
_LOGIN_FAILS: dict[str, list[float]] = {}
_LOGIN_WINDOW_S = 15 * 60
_LOGIN_MAX_FAILS = 8


def _login_key(request: Request, email: str) -> str:
    ip = request.client.host if request.client else "?"
    return f"{ip}|{email}"


def _login_blocked(key: str) -> bool:
    import time as _time

    now = _time.time()
    fails = [t for t in _LOGIN_FAILS.get(key, []) if now - t < _LOGIN_WINDOW_S]
    if fails:
        _LOGIN_FAILS[key] = fails
    else:
        _LOGIN_FAILS.pop(key, None)
    return len(fails) >= _LOGIN_MAX_FAILS


def _record_login_fail(key: str) -> None:
    import time as _time

    if len(_LOGIN_FAILS) > 10000:
        _LOGIN_FAILS.clear()
    _LOGIN_FAILS.setdefault(key, []).append(_time.time())


CREATE_LINKEDIN_URL = "/create?platform=linkedin"

# Client-facing wording for internal status codes (the history page must never show "Cancel_requested").
_JOB_STATUS_LABELS = {
    "QUEUED": "Queued",
    "CLAIMED": "Starting",
    "SUBMITTING": "Starting",
    "PROCESSING": "Generating",
    "DOWNLOADING": "Editing",
    "COMPOSING": "Finishing",
    "COMPLETED": "Ready",
    "FAILED": "Failed",
    "CANCEL_REQUESTED": "Cancelling…",
    "CANCELLED": "Cancelled",
    "EXPIRED": "Expired",
}
_PUBLICATION_STATUS_LABELS = {
    "PENDING": "Waiting",
    "UPLOADING": "Uploading",
    "PUBLISHING": "Publishing",
    "PUBLISHED": "Published",
    "UNCONFIRMED": "Not confirmed (check the platform)",
    "FAILED": "Failed",
}
_IMAGE_STATUS_LABELS = {
    "GENERATED": "Ready",
    "UPLOADED": "Ready",
    "PUBLISHING": "Publishing",
    "PUBLISHED": "Published",
    "PUBLISH_UNCONFIRMED": "Not confirmed (check LinkedIn)",
    "EXPIRED": "Expired",
    "DELETED": "Expired",
}


def _friendly_time(value: str | None) -> str:
    """'2026-12-11T10:22:33+00:00' -> '11 Dec 2026, 10:22 UTC' (falls back to the raw value)."""
    from datetime import datetime, timezone

    raw = str(value or "").strip()
    if not raw:
        return ""
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return raw
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    return f"{dt.day} {dt.strftime('%b %Y, %H:%M')} UTC"


def _job_status_label(status: str | None) -> str:
    raw = str(status or "").upper()
    return _JOB_STATUS_LABELS.get(raw, raw.replace("_", " ").capitalize())


def _back_to(request: Request) -> str:
    """Every LinkedIn image action happens in the unified /create workspace."""
    return CREATE_LINKEDIN_URL


def _worker_online() -> bool:
    try:
        from video.worker import worker_online

        return worker_online()
    except Exception:  # noqa: BLE001
        return False


def _draft_has_image(draft: dict | None) -> bool:
    if not draft:
        return False
    if draft.get("image_status") == temp_storage.STATUS_DELETED:
        return False
    key = (draft.get("image_key") or "").strip()
    if key:
        return temp_storage.get_storage().exists(key)
    path = (draft.get("image_path") or "").strip()
    return bool(path and Path(path).is_file())


def _load_draft_image_bytes(draft: dict | None) -> bytes | None:
    if not draft or draft.get("image_status") == temp_storage.STATUS_DELETED:
        return None
    key = (draft.get("image_key") or "").strip()
    if key:
        return temp_storage.get_storage().get_bytes(key)
    path = (draft.get("image_path") or "").strip()
    if path and Path(path).is_file():
        return Path(path).read_bytes()
    return None


def _store_draft_image(
    draft_id: int,
    company_id: int,
    png_bytes: bytes,
    report_json: str,
    *,
    image_prompt: str | None = None,
    image_format: str | None = None,
    visual_style: str | None = None,
    caption: str | None = None,
    alt_text: str | None = None,
    approved: int | None = None,
) -> None:
    db.update_draft(draft_id, company_id, image_status=temp_storage.STATUS_GENERATED)
    storage = temp_storage.get_storage()
    key = f"draft-{draft_id}-{secrets.token_hex(4)}.png"
    expires_at = temp_storage.compute_expiry_iso()
    stored_key = storage.put_bytes(key, png_bytes, expires_at=expires_at)
    local_p = storage.local_path(stored_key)
    db.update_draft(
        draft_id,
        company_id,
        caption=caption,
        alt_text=alt_text,
        approved=approved,
        image_prompt=image_prompt,
        image_format=image_format,
        visual_style=visual_style,
        image_key=stored_key,
        image_storage=storage.backend_name,
        image_status=temp_storage.STATUS_UPLOADED,
        image_expires_at=expires_at,
        image_path=str(local_p) if local_p else "",
        quality_report_json=report_json,
    )


def _flash(request: Request, message: str, kind: str = "error") -> None:
    request.session["flash"] = {"message": message, "kind": kind}


def _wants_json(request: Request) -> bool:
    return "application/json" in request.headers.get("accept", "")


def _page_result(
    request: Request,
    message: str,
    *,
    ok: bool,
    error_to: str,
    success_to: str,
    status_code: int = 400,
):
    if _wants_json(request):
        return JSONResponse({"ok": ok, "message": message}, status_code=200 if ok else status_code)
    if not ok and message:
        _flash(request, message)
    return RedirectResponse(success_to if ok else error_to, status_code=303)


def _publish_result(
    request: Request,
    message: str,
    *,
    ok: bool,
    status_code: int = 400,
    post_id: str = "",
):
    if _wants_json(request):
        body: dict[str, str | bool] = {"ok": ok, "message": message}
        if post_id:
            body["post_id"] = post_id
        if not ok and status_code == 401:
            body["login_url"] = "/login"
        return JSONResponse(body, status_code=200 if ok else status_code)
    _flash(request, message, "ok" if ok else "error")
    return RedirectResponse(_back_to(request), status_code=303)


def _pop_flash(request: Request) -> dict[str, str] | None:
    flash = request.session.pop("flash", None)
    return flash if isinstance(flash, dict) else None


def _company_id(request: Request) -> int | None:
    value = request.session.get("company_id")
    return int(value) if value else None


def _require_company(request: Request) -> dict | RedirectResponse:
    company_id = _company_id(request)
    if not company_id:
        return RedirectResponse("/login", status_code=303)
    company = db.get_company(company_id)
    if company is None:
        request.session.clear()
        return RedirectResponse("/login", status_code=303)
    return company


def _require_company_api(request: Request) -> dict | JSONResponse:
    company_id = _company_id(request)
    if not company_id:
        return JSONResponse({"ok": False, "message": "Your session has expired. Sign in again."}, status_code=401)
    company = db.get_company(company_id)
    if company is None:
        request.session.clear()
        return JSONResponse({"ok": False, "message": "Your session has expired. Sign in again."}, status_code=401)
    return company


def _require_admin_api(request: Request) -> dict | JSONResponse:
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    if not company.get("is_admin"):
        return JSONResponse({"ok": False, "message": "Only your workspace admin can open Platform setup."}, status_code=403)
    return company


def _public_company(company: dict | None) -> dict | None:
    if company is None:
        return None
    return {k: v for k, v in company.items() if k != "password_hash"}


def _spa_index_path() -> Path | None:
    candidate = FRONTEND_DIST / "index.html"
    return candidate if candidate.is_file() else None


def _spa_response() -> Response:
    index = _spa_index_path()
    if index is not None:
        return FileResponse(index, media_type="text/html")
    return HTMLResponse(
        "<h1>Frontend not built yet</h1><p>Run <code>npm install && npm run build</code> in <code>frontend/</code>.</p>",
        status_code=503,
    )


def _public_linkedin(conn: dict | None) -> dict | None:
    if not conn:
        return None
    return {
        "display_name": conn.get("display_name") or "",
        "member_sub": conn.get("member_sub") or "",
        "connected": bool(conn.get("access_token") and conn.get("member_sub")),
    }


class LoginPayload(BaseModel):
    email: str
    password: str


class RegisterPayload(BaseModel):
    email: str
    password: str
    company_name: str
    what_they_do: str
    audience: str
    offer: str
    proof: str
    voice: str
    brand_colors: str
    website: str = ""


class ForgotPasswordPayload(BaseModel):
    email: str


class ResetPasswordPayload(BaseModel):
    token: str
    password: str
    confirm_password: str


class ProfilePayload(BaseModel):
    company_name: str
    what_they_do: str
    audience: str
    offer: str
    proof: str
    voice: str
    brand_colors: str
    website: str = ""


class ChangePasswordPayload(BaseModel):
    current_password: str
    new_password: str
    confirm_password: str


class StudioGeneratePayload(BaseModel):
    provider: str = generate.DEFAULT_PROVIDER
    model_openai: str = ""
    model_gemini: str = ""
    brief: str = ""
    content_language: str = "en"
    image_format: str = "square"
    visual_style: str = "auto"


class StudioApprovePayload(BaseModel):
    draft_id: int
    caption: str


class StudioDraftIdPayload(BaseModel):
    draft_id: int


class StudioRegeneratePayload(BaseModel):
    draft_id: int
    image_prompt: str = ""
    image_format: str = ""
    visual_style: str = ""


class AccountChoosePayload(BaseModel):
    choice_id: str
    include_instagram: bool = True


class AccountDisconnectPayload(BaseModel):
    platform: str


class IntegrationSavePayload(BaseModel):
    client_id: str
    client_secret: str = ""
    redirect_uri: str = ""
    extra: dict[str, str | bool | None] = {}


def _profile_values(
    company_name: str,
    what_they_do: str,
    audience: str,
    offer: str,
    proof: str,
    voice: str,
    brand_colors: str,
    website: str,
) -> dict[str, str] | str:
    fields = {
        "company_name": company_name.strip(),
        "what_they_do": what_they_do.strip(),
        "audience": audience.strip(),
        "offer": offer.strip(),
        "proof": proof.strip(),
        "voice": voice.strip(),
        "brand_colors": brand_colors.strip(),
        "website": website.strip(),
    }
    missing = [name for name, value in fields.items() if name != "website" and not value]
    if missing:
        return "Fill in every brand field except the website."
    return fields


def _hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def _check_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), hashed.encode())
    except ValueError:
        return False


@app.get("/health")
def health():
    db_ok = False
    try:
        db.count_companies()
        db_ok = True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Health check DB error: %s", exc)
    storage = temp_storage.get_storage()
    cleanup_running = bool(_cleanup_task and not _cleanup_task.done())
    video_cleanup_running = bool(_video_cleanup_task and not _video_cleanup_task.done())
    from video.composer import ComposerMissingDependencyError, check_ffmpeg_available
    from video.storage import video_retention_hours

    try:
        check_ffmpeg_available()
        ffmpeg_ok = True
    except ComposerMissingDependencyError:
        ffmpeg_ok = False
    from versions import CURRENT_SCHEMA_VERSION, CURRENT_VERSION

    ok = db_ok and cleanup_running and video_cleanup_running
    return JSONResponse(
        {
            "status": "ok" if ok else "degraded",
            "version": CURRENT_VERSION,
            "schema_version": CURRENT_SCHEMA_VERSION,
            "db": db_ok,
            "temp_storage_backend": storage.backend_name,
            "image_retention_hours": temp_storage.retention_hours(),
            "cleanup_task_running": cleanup_running,
            "video_cleanup_task_running": video_cleanup_running,
            "video_retention_hours": video_retention_hours(),
            "ffmpeg_available": ffmpeg_ok,
            "video_worker_online": _worker_online(),
        },
        status_code=200 if ok else 503,
    )


@app.get("/assets/{asset_path:path}", include_in_schema=False)
def spa_assets(asset_path: str) -> Response:
    assets_root = (FRONTEND_DIST / "assets").resolve()
    candidate = (assets_root / asset_path).resolve()
    if not candidate.is_relative_to(assets_root) or not candidate.is_file():
        return Response(status_code=404)
    return FileResponse(candidate)


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Pages declare an inline icon; this stops stray /favicon.ico requests logging 404 console errors."""
    return Response(status_code=204)


@app.get("/demo")
def demo_page() -> RedirectResponse:
    """Legacy static demo page was removed; send visitors to the real workspace."""
    return RedirectResponse("/create", status_code=303)


def _month_key_utc(value: str | None) -> str | None:
    """Return 'YYYY-MM' in UTC for an ISO timestamp, or None when unparseable."""
    from datetime import datetime, timezone

    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    return f"{dt.year:04d}-{dt.month:02d}"


def _build_dashboard_data(company: dict) -> dict:
    from datetime import datetime, timezone
    from video import jobs as vjobs
    from video import platforms as content_platforms
    from video.platforms import VIDEO_PUBLISH_TARGETS, all_platforms
    from video.social import list_company_platforms

    drafts = db.list_drafts(company["id"], limit=200)
    video_jobs = vjobs.list_company_jobs(company["id"], limit=200)
    image_count = len(drafts)
    video_count = len(video_jobs)
    vplats = [p for p in list_company_platforms(company["id"]) if p.get("platform") in VIDEO_PUBLISH_TARGETS]
    connected_video_count = sum(1 for p in vplats if p.get("connected"))
    platforms_list = list(all_platforms())
    platform_labels = {p.key: p.display_name for p in platforms_list}

    with db.session() as conn:
        pub_rows = conn.execute(
            "SELECT job_id, platform, status, platform_post_url, published_at, created_at "
            "FROM video_publications WHERE company_id = ? ORDER BY id DESC",
            (company["id"],),
        ).fetchall()
        asset_rows = conn.execute(
            "SELECT job_id, asset_type FROM video_assets "
            "WHERE company_id = ? AND status = 'READY' ORDER BY id DESC",
            (company["id"],),
        ).fetchall()

    pubs_by_job: dict[int, list[dict]] = {}
    for row in pub_rows:
        pubs_by_job.setdefault(int(row["job_id"]), []).append(dict(row))

    assets_by_job: dict[int, set[str]] = {}
    for row in asset_rows:
        assets_by_job.setdefault(int(row["job_id"]), set()).add(str(row["asset_type"]))

    stats_map: dict[str, dict] = {
        p.key: {
            "key": p.key,
            "display_name": p.display_name,
            "created_count": 0,
            "uploaded_count": 0,
            "ready_count": 0,
        }
        for p in platforms_list
    }

    now_utc = datetime.now(timezone.utc)
    month_order: list[str] = []
    month_map: dict[str, dict] = {}
    for offset in range(11, -1, -1):
        total_months = now_utc.year * 12 + (now_utc.month - 1) - offset
        y, m0 = divmod(total_months, 12)
        m = m0 + 1
        mk = f"{y:04d}-{m:02d}"
        dt_first = datetime(y, m, 1, tzinfo=timezone.utc)
        month_order.append(mk)
        month_map[mk] = {
            "month_key": mk,
            "label": dt_first.strftime("%b"),
            "full_label": dt_first.strftime("%b %Y"),
            "created_count": 0,
            "uploaded_count": 0,
            "by_platform": {
                p.key: {"created_count": 0, "uploaded_count": 0} for p in platforms_list
            },
        }

    upload_records = []
    for d in drafts:
        raw = str(d.get("image_status") or "").upper()
        published = bool(d.get("linkedin_post_id"))
        has_img = _draft_has_image(d)
        stats_map["linkedin"]["created_count"] += 1
        if published:
            stats_map["linkedin"]["uploaded_count"] += 1
        elif has_img:
            stats_map["linkedin"]["ready_count"] += 1

        mk = _month_key_utc(d.get("created_at"))
        if mk in month_map:
            month_map[mk]["created_count"] += 1
            month_map[mk]["by_platform"]["linkedin"]["created_count"] += 1
            if published:
                month_map[mk]["uploaded_count"] += 1
                month_map[mk]["by_platform"]["linkedin"]["uploaded_count"] += 1
        upload_records.append({
            "uid": f"img-{d['id']}",
            "id": d["id"],
            "kind": "image",
            "platform": "linkedin",
            "platform_label": platform_labels.get("linkedin", "LinkedIn"),
            "title": f"LinkedIn image post #{d['id']}",
            "summary": (d.get("caption") or d.get("angle") or "")[:140],
            "uploaded": published,
            "status_label": "Published" if published else _IMAGE_STATUS_LABELS.get(raw, raw.replace("_", " ").capitalize() or "Ready"),
            "tone": "ok" if published else "",
            "created_at": str(d.get("created_at") or ""),
            "created_label": _friendly_time(d.get("created_at")),
            "media_url": f"/media/{d['id']}" if has_img else None,
            "post_url": None,
        })

    for j in video_jobs:
        raw_tp = str((j.get("settings") or {}).get("target_platform") or "facebook_page")
        resolved_p = content_platforms.get(raw_tp)
        tp = resolved_p.key if resolved_p else "facebook_page"
        status = str(j.get("status") or "").upper()
        kind_label = {"animated": "animated video", "talking_avatar": "presenter video"}.get(j.get("generation_mode"), "video")

        pubs = pubs_by_job.get(int(j["id"]), [])
        published_pubs = [p for p in pubs if str(p.get("status") or "").upper() == "PUBLISHED"]
        is_uploaded = bool(published_pubs)
        post_url = next((p.get("platform_post_url") for p in published_pubs if p.get("platform_post_url")), None)

        if tp in stats_map:
            stats_map[tp]["created_count"] += 1
            if not is_uploaded and status == "COMPLETED":
                stats_map[tp]["ready_count"] += 1
            vid_mk = _month_key_utc(j.get("created_at"))
            if vid_mk in month_map:
                month_map[vid_mk]["created_count"] += 1
                month_map[vid_mk]["by_platform"][tp]["created_count"] += 1

        for p in published_pubs:
            pub_p = content_platforms.get(str(p.get("platform") or ""))
            target_key = pub_p.key if pub_p else tp
            if target_key in stats_map:
                stats_map[target_key]["uploaded_count"] += 1
                pub_mk = _month_key_utc(p.get("published_at") or j.get("created_at"))
                if pub_mk in month_map:
                    month_map[pub_mk]["uploaded_count"] += 1
                    month_map[pub_mk]["by_platform"][target_key]["uploaded_count"] += 1

        job_assets = assets_by_job.get(int(j["id"]), set())
        media_url = None
        if status == "COMPLETED":
            if "composed_video" in job_assets:
                media_url = f"/api/video/jobs/{j['id']}/composed"
            elif "video" in job_assets:
                media_url = f"/api/video/jobs/{j['id']}/media"

        upload_records.append({
            "uid": f"vid-{j['id']}",
            "id": j["id"],
            "kind": "video",
            "platform": tp,
            "platform_label": platform_labels.get(tp, tp),
            "title": f"{platform_labels.get(tp, tp)} {kind_label} #{j['id']}",
            "summary": (j.get("prompt") or "")[:140],
            "uploaded": is_uploaded,
            "status_label": "Published" if is_uploaded else _job_status_label(status),
            "tone": "ok" if (is_uploaded or status == "COMPLETED") else ("err" if status in ("FAILED", "EXPIRED", "CANCELLED") else "warn"),
            "created_at": str(j.get("created_at") or ""),
            "created_label": _friendly_time(j.get("created_at")),
            "media_url": media_url,
            "post_url": post_url,
        })

    upload_records.sort(key=lambda item: item["created_at"], reverse=True)
    return {
        "company": _public_company(company),
        "linkedin": _public_linkedin(db.get_linkedin(company["id"])),
        "linkedin_ready": linkedin.configured(),
        "image_count": image_count,
        "video_count": video_count,
        "connected_video_count": connected_video_count,
        "video_channel_total": len(VIDEO_PUBLISH_TARGETS),
        "content_platforms": [p.to_dict() for p in platforms_list],
        "platform_stats": [stats_map[p.key] for p in platforms_list],
        "monthly_stats": [month_map[k] for k in month_order],
        "upload_records": upload_records[:30],
        "recent_items": upload_records[:5],
        "video_channels": vplats,
    }


def _build_history_data(company: dict) -> dict:
    from video import jobs as vjobs
    from video.platforms import all_platforms
    from video.social import list_job_publications

    platform_labels = {p.key: p.display_name for p in all_platforms()}
    raw_videos = vjobs.list_company_jobs(company["id"], limit=30)
    video_items = []
    for j in raw_videos:
        settings = j.get("settings") or {}
        tp = str(settings.get("target_platform") or "facebook_page")
        assets = vjobs.list_job_assets(int(j["id"]), int(company["id"]))
        composed = next((a for a in assets if a["asset_type"] == "composed_video"), None)
        primary = composed or next((a for a in assets if a["asset_type"] == "video"), None)
        media_url = None
        if primary:
            media_url = f"/api/video/jobs/{j['id']}/composed" if primary["asset_type"] == "composed_video" else f"/api/video/jobs/{j['id']}/media"
        pubs = list_job_publications(int(j["id"]), int(company["id"]))
        if pubs:
            pub_summary = ", ".join(
                f"{platform_labels.get(p['platform'], p['platform'])}: "
                f"{_PUBLICATION_STATUS_LABELS.get(str(p['status']).upper(), str(p['status']).replace('_', ' ').capitalize())}"
                for p in pubs
            )
        else:
            pub_summary = "Not published"
        video_items.append({
            "id": j["id"],
            "generation_mode": j["generation_mode"],
            "target_platform": tp,
            "duration": settings.get("target_duration") or settings.get("duration"),
            "prompt": j.get("prompt") or "",
            "status": j["status"],
            "status_label": _job_status_label(j["status"]),
            "platform_label": platform_labels.get(tp, tp),
            "created_at": j["created_at"],
            "created_label": _friendly_time(j["created_at"]),
            "media_url": media_url,
            "publish_summary": pub_summary,
            "error_message": j.get("error_message"),
        })
    raw_drafts = db.list_drafts(company["id"], limit=30)
    image_items = []
    for d in raw_drafts:
        has_img = _draft_has_image(d)
        img_url = f"/media/{d['id']}" if has_img else None
        if d.get("linkedin_post_id"):
            img_status = "Published"
        else:
            raw_status = str(d.get("image_status") or "").upper()
            img_status = _IMAGE_STATUS_LABELS.get(raw_status, raw_status.replace("_", " ").capitalize() or "Ready")
        image_items.append({
            **d,
            "image_url": img_url,
            "status_label": img_status,
            "created_label": _friendly_time(d.get("created_at")),
        })
    return {"video_items": video_items, "image_items": image_items}


def _build_studio_context_data(company: dict, platform: str = "linkedin", format_name: str = "image") -> dict:
    from video import platforms as content_platforms
    from video.router import list_model_options

    draft = db.latest_draft(company["id"])
    connection = db.get_linkedin(company["id"])
    linkedin_page_name = ""
    try:
        from video.social import list_company_platforms

        for p in list_company_platforms(company["id"]):
            if p.get("platform") == "linkedin_organization" and p.get("connected"):
                linkedin_page_name = p.get("account_name") or "your company Page"
    except Exception:  # noqa: BLE001
        logger.exception("Could not load LinkedIn Page connection for company %s", company["id"])
    return {
        "company": _public_company(company),
        "draft": draft,
        "has_image": _draft_has_image(draft),
        "linkedin": _public_linkedin(connection),
        "linkedin_ready": linkedin.configured(),
        "openai_models": generate.models_for("openai"),
        "gemini_models": generate.models_for("gemini"),
        "linkedin_formats": list(LINKEDIN_FORMATS.values()),
        "visual_styles": list(VISUAL_STYLES.values()),
        "models": list_model_options(),
        "initial_platform": content_platforms.page_platform(platform),
        "content_platforms": [p.to_dict() for p in content_platforms.all_platforms()],
        "initial_format": "video" if format_name == "video" else "image",
        "linkedin_page_name": linkedin_page_name,
    }


@app.get("/api/me")
def api_me(request: Request):
    company_id = _company_id(request)
    company = db.get_company(company_id) if company_id else None
    if company_id and company is None:
        request.session.clear()
    flash = _pop_flash(request)
    return {
        "ok": True,
        "authenticated": company is not None,
        "company": _public_company(company),
        "is_admin": bool(company.get("is_admin")) if company else False,
        "theme_css": theme.theme_css(company),
        "theme_color": theme.theme_color(company),
        "flash": flash,
    }


@app.get("/api/dashboard")
def api_dashboard(request: Request):
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    return {"ok": True, **_build_dashboard_data(company)}


@app.get("/api/history")
def api_history(request: Request):
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    return {"ok": True, **_build_history_data(company)}


@app.delete("/api/history/images/{draft_id}")
def api_delete_history_image(draft_id: int, request: Request):
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    draft = db.get_draft(draft_id, company["id"])
    if draft is None:
        return JSONResponse({"ok": False, "message": "Photo post not found."}, status_code=404)
    if str(draft.get("image_status") or "").upper() == temp_storage.STATUS_PUBLISHING:
        return JSONResponse(
            {"ok": False, "message": "This post is currently publishing. Try again in a moment."},
            status_code=409,
        )
    if draft.get("image_key"):
        try:
            temp_storage.get_storage().delete(draft["image_key"])
        except Exception:  # noqa: BLE001
            logger.warning("Could not delete temp image file for draft %s", draft_id)
    db.delete_draft(draft_id, company["id"])
    return {"ok": True, "deleted_id": draft_id}


@app.delete("/api/history/videos/{job_id}")
def api_delete_history_video(job_id: int, request: Request):
    from video import jobs as vjobs
    from video.storage import ACTIVE_JOB_STATES, get_video_storage

    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    job = vjobs.get_job_for_company(job_id, company["id"])
    if job is None:
        return JSONResponse({"ok": False, "message": "Video not found."}, status_code=404)
    if job.get("status") in ACTIVE_JOB_STATES:
        return JSONResponse(
            {"ok": False, "message": "Wait for this video to finish processing before deleting."},
            status_code=409,
        )
    try:
        get_video_storage().delete_job_dir(job_id)
    except Exception:  # noqa: BLE001
        logger.warning("Could not delete temp video dir for job %s", job_id)
    vjobs.delete_video_job(job_id, company["id"])
    return {"ok": True, "deleted_id": job_id}


@app.get("/api/studio/context")
def api_studio_context(request: Request, platform: str = "linkedin", format: str = "image"):  # noqa: A002
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    return {"ok": True, **_build_studio_context_data(company, platform, format), "flash": _pop_flash(request)}


@app.get("/")
def home() -> Response:
    return _spa_response()


@app.get("/create")
def create_content_page() -> Response:
    return _spa_response()


@app.get("/dashboard")
def dashboard_page() -> Response:
    return _spa_response()


@app.get("/history")
def history_page() -> Response:
    return _spa_response()


@app.get("/accounts")
def accounts_page() -> Response:
    return _spa_response()


@app.get("/login")
def login_page() -> Response:
    return _spa_response()


def _do_login(request: Request, email: str, password: str) -> tuple[bool, int, str, str]:
    email_clean = email.strip().lower()
    throttle_key = _login_key(request, email_clean)
    if _login_blocked(throttle_key):
        return False, 429, "Too many failed attempts. Wait 15 minutes and try again.", "/login"
    record = db.get_company_by_email(email_clean)
    if record is None or not _check_password(password, record["password_hash"]):
        _record_login_fail(throttle_key)
        return False, 400, "That email and password do not match.", "/login"
    _LOGIN_FAILS.pop(throttle_key, None)
    after_login = str(request.session.get("after_login") or "")
    success_to = after_login if after_login in _AFTER_LOGIN_ALLOWED else "/dashboard"
    # Fresh session on login (prevents session fixation carrying over pre-login state).
    request.session.clear()
    request.session["company_id"] = record["id"]
    return True, 200, "Logged in.", success_to


@app.post("/login")
def login(request: Request, email: str = Form(), password: str = Form()):
    ok, status_code, msg, target = _do_login(request, email, password)
    return _page_result(request, msg, ok=ok, error_to="/login", success_to=target, status_code=status_code)


@app.post("/api/auth/login")
def api_login(request: Request, payload: LoginPayload):
    ok, status_code, msg, target = _do_login(request, payload.email, payload.password)
    if not ok:
        return JSONResponse({"ok": False, "message": msg}, status_code=status_code)
    company = db.get_company(_company_id(request) or 0)
    return {
        "ok": True,
        "message": msg,
        "redirect_to": target,
        "company": _public_company(company),
        "is_admin": bool(company.get("is_admin")) if company else False,
        "theme_css": theme.theme_css(company),
        "theme_color": theme.theme_color(company),
    }


@app.get("/forgot-password")
def forgot_password_page() -> Response:
    return _spa_response()


def _send_reset_email(to_email: str, reset_url: str) -> bool:
    import smtplib
    from email.message import EmailMessage

    host = os.getenv("SMTP_HOST", "").strip()
    if not host:
        return False
    port = int(os.getenv("SMTP_PORT", "587").strip() or "587")
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASSWORD", "").strip()
    sender = os.getenv("SMTP_FROM", "").strip() or user or "noreply@postroom.local"
    msg = EmailMessage()
    msg["Subject"] = "Reset your Postroom password"
    msg["From"] = sender
    msg["To"] = to_email
    msg.set_content(f"Use this link within 30 minutes to reset your Postroom password:\n\n{reset_url}\n")
    with smtplib.SMTP(host, port, timeout=15) as server:
        server.starttls()
        if user and password:
            server.login(user, password)
        server.send_message(msg)
    return True


def _do_forgot_password(request: Request, email: str) -> str:
    from datetime import datetime, timedelta, timezone

    email_clean = email.strip().lower()
    record = db.get_company_by_email(email_clean)
    if record is not None:
        token = secrets.token_urlsafe(32)
        expires_at = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat(timespec="seconds")
        db.create_password_reset_token(token, record["id"], expires_at)
        base = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/") or str(request.base_url).rstrip("/")
        reset_url = f"{base}/reset-password?token={token}"
        sent = False
        try:
            sent = _send_reset_email(email_clean, reset_url)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to send password reset email: %s", exc)
        if not sent:
            logger.warning("SMTP not configured; password reset link for %s: %s", email_clean, reset_url)
    return "If that email is registered, a password reset link has been generated (check your email, or server logs if SMTP is not configured)."


@app.post("/forgot-password")
def forgot_password(request: Request, email: str = Form()):
    msg = _do_forgot_password(request, email)
    _flash(request, msg, "ok")
    return RedirectResponse("/forgot-password", status_code=303)


@app.post("/api/auth/forgot-password")
def api_forgot_password(request: Request, payload: ForgotPasswordPayload):
    msg = _do_forgot_password(request, payload.email)
    return {"ok": True, "message": msg}


def _is_reset_token_valid(row: dict | None) -> bool:
    from datetime import datetime, timezone

    if not row or row.get("used"):
        return False
    try:
        exp = datetime.fromisoformat(row["expires_at"])
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        return exp > datetime.now(timezone.utc)
    except Exception:  # noqa: BLE001
        return False


@app.get("/reset-password")
def reset_password_page() -> Response:
    return _spa_response()


@app.get("/api/auth/reset-password/validate")
def api_validate_reset_token(token: str = ""):
    tok = token.strip()
    row = db.get_password_reset_token(tok) if tok else None
    valid = _is_reset_token_valid(row)
    return {
        "ok": True,
        "valid": valid,
        "message": "" if valid else "This reset link is invalid or has expired.",
    }


def _do_reset_password(token: str, password: str, confirm_password: str) -> tuple[bool, int, str, str]:
    tok = token.strip()
    row = db.get_password_reset_token(tok)
    if not _is_reset_token_valid(row):
        return False, 400, "This reset link is invalid or has expired.", "/forgot-password"
    if len(password) < 8:
        return False, 400, "Use a password of at least 8 characters.", f"/reset-password?token={tok}"
    if len(password.encode()) > 72:
        return False, 400, "Password must be 72 bytes or fewer.", f"/reset-password?token={tok}"
    if password != confirm_password:
        return False, 400, "Passwords do not match.", f"/reset-password?token={tok}"
    db.update_company_password(int(row["company_id"]), _hash_password(password))
    db.mark_password_reset_used(tok)
    _LOGIN_FAILS.clear()
    return True, 200, "Password updated. You can now log in.", "/login"


@app.post("/reset-password")
def reset_password(
    request: Request,
    token: str = Form(),
    password: str = Form(),
    confirm_password: str = Form(),
):
    ok, _status, msg, dest = _do_reset_password(token, password, confirm_password)
    _flash(request, msg, "ok" if ok else "error")
    return RedirectResponse(dest, status_code=303)


@app.post("/api/auth/reset-password")
def api_reset_password(payload: ResetPasswordPayload):
    ok, status_code, msg, _dest = _do_reset_password(payload.token, payload.password, payload.confirm_password)
    if not ok:
        return JSONResponse({"ok": False, "message": msg}, status_code=status_code)
    return {"ok": True, "message": msg}


def _do_change_password(company: dict, current_password: str, new_password: str, confirm_password: str) -> tuple[bool, str]:
    full = db.get_company_by_email(company["email"])
    if full is None or not _check_password(current_password, full["password_hash"]):
        return False, "Current password is incorrect."
    if len(new_password) < 8:
        return False, "New password must be at least 8 characters."
    if len(new_password.encode()) > 72:
        return False, "New password must be 72 bytes or fewer."
    if new_password != confirm_password:
        return False, "New passwords do not match."
    db.update_company_password(company["id"], _hash_password(new_password))
    return True, "Password changed successfully."


@app.post("/profile/password")
def profile_change_password(
    request: Request,
    current_password: str = Form(),
    new_password: str = Form(),
    confirm_password: str = Form(),
):
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    ok, msg = _do_change_password(company, current_password, new_password, confirm_password)
    _flash(request, msg, "ok" if ok else "error")
    return RedirectResponse("/profile", status_code=303)


@app.post("/api/profile/password")
def api_profile_change_password(request: Request, payload: ChangePasswordPayload):
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    ok, msg = _do_change_password(company, payload.current_password, payload.new_password, payload.confirm_password)
    if not ok:
        return JSONResponse({"ok": False, "message": msg}, status_code=400)
    return {"ok": True, "message": msg}


@app.get("/register")
def register_page() -> Response:
    return _spa_response()


def _do_register(
    request: Request,
    *,
    email: str,
    password: str,
    company_name: str,
    what_they_do: str,
    audience: str,
    offer: str,
    proof: str,
    voice: str,
    brand_colors: str,
    website: str,
) -> tuple[bool, str, dict | None]:
    email_clean = email.strip().lower()
    profile = _profile_values(
        company_name, what_they_do, audience, offer, proof, voice, brand_colors, website
    )
    if not email_clean or "@" not in email_clean:
        return False, "Enter a valid work email.", None
    if len(password) < 8:
        return False, "Use a password of at least 8 characters.", None
    if len(password.encode("utf-8")) > 72:
        return False, "Use a password of at most 72 bytes (about 72 characters).", None
    if isinstance(profile, str):
        return False, profile, None
    if db.get_company_by_email(email_clean):
        return False, "That email is already registered. Log in instead.", None
    company = db.create_company(email=email_clean, password_hash=_hash_password(password), **profile)
    request.session["company_id"] = company["id"]
    return True, "Company registered.", company


@app.post("/register")
def register(
    request: Request,
    email: str = Form(),
    password: str = Form(),
    company_name: str = Form(),
    what_they_do: str = Form(),
    audience: str = Form(),
    offer: str = Form(),
    proof: str = Form(),
    voice: str = Form(),
    brand_colors: str = Form(),
    website: str = Form(""),
):
    ok, msg, _company = _do_register(
        request,
        email=email,
        password=password,
        company_name=company_name,
        what_they_do=what_they_do,
        audience=audience,
        offer=offer,
        proof=proof,
        voice=voice,
        brand_colors=brand_colors,
        website=website,
    )
    return _page_result(request, msg, ok=ok, error_to="/register", success_to="/dashboard")


@app.post("/api/auth/register")
def api_register(request: Request, payload: RegisterPayload):
    ok, msg, company = _do_register(
        request,
        email=payload.email,
        password=payload.password,
        company_name=payload.company_name,
        what_they_do=payload.what_they_do,
        audience=payload.audience,
        offer=payload.offer,
        proof=payload.proof,
        voice=payload.voice,
        brand_colors=payload.brand_colors,
        website=payload.website,
    )
    if not ok or company is None:
        return JSONResponse({"ok": False, "message": msg}, status_code=400)
    return {
        "ok": True,
        "message": msg,
        "company": _public_company(company),
        "is_admin": bool(company.get("is_admin")),
        "theme_css": theme.theme_css(company),
        "theme_color": theme.theme_color(company),
    }


@app.post("/logout")
def logout(request: Request):
    request.session.clear()
    if _wants_json(request):
        return {"ok": True, "message": "Logged out."}
    return RedirectResponse("/login", status_code=303)


@app.post("/api/auth/logout")
def api_logout(request: Request):
    request.session.clear()
    return {"ok": True, "message": "Logged out."}


@app.get("/studio")
def studio(request: Request):
    """Legacy URL: the LinkedIn studio now lives inside the unified /create workspace."""
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    return RedirectResponse(CREATE_LINKEDIN_URL, status_code=303)


def _do_studio_generate(
    company: dict,
    *,
    provider: str,
    model_openai: str,
    model_gemini: str,
    brief: str,
    content_language: str,
    image_format: str,
    visual_style: str,
) -> tuple[bool, int, str, dict | None]:
    from video_engine.caption_extractor import extract_explicit_caption
    from video_engine.logo_system import composite_logo_on_image_bytes, resolve_company_transparent_logo

    extracted = extract_explicit_caption(main_description=brief)
    visual_brief = extracted.stripped_description if extracted.is_explicit else brief
    caption_source = extracted.source

    if content_language == "ar":
        visual_brief = f"{visual_brief.strip()} (Write caption and hashtags in Arabic)".strip()
    elif content_language == "both":
        visual_brief = f"{visual_brief.strip()} (Include bilingual English and Arabic caption)".strip()
    provider = generate.normalize_provider(provider)
    selected_model = {"openai": model_openai, "gemini": model_gemini}[provider]
    model = generate.resolve_model(provider, selected_model)
    previous = db.latest_draft(company["id"])
    avoid = previous["angle"] if previous else ""
    previous_style = previous.get("visual_style") if previous else None
    try:
        plan = generate.strategize(company, provider, model, avoid, visual_brief)
        chosen = plan["captions"][plan["recommended"]]
        edited = generate.edit_caption(company, provider, model, chosen, plan["art_direction"])
        final_caption = extracted.text if extracted.is_explicit else edited["caption"]
        img_plan = generate.build_image_plan(
            company,
            edited["image_brief"],
            caption=final_caption,
            brief=visual_brief,
            image_format=image_format,
            visual_style=visual_style,
            previous_style=previous_style,
        )
        draft = db.create_draft(
            company_id=company["id"],
            angle=plan["angle"],
            provider=provider,
            model=model,
            captions=[final_caption] if extracted.is_explicit else plan["captions"],
            caption=final_caption,
            alt_text=edited["alt_text"],
            image_prompt=img_plan.prompt,
            image_format=img_plan.linkedin_format.key,
            visual_style=img_plan.visual_style.key,
        )
        brand = resolve_brand_guidelines(company)
        png_bytes, report = generate.render_image_bytes(
            img_plan.prompt,
            provider=provider,
            image_format=img_plan.linkedin_format.key,
            brand=brand,
            plan=img_plan,
        )
        trans_logo = resolve_company_transparent_logo(company["id"])
        if trans_logo:
            png_bytes = composite_logo_on_image_bytes(png_bytes, trans_logo, corner="top_right")
        _store_draft_image(
            draft["id"],
            company["id"],
            png_bytes,
            json.dumps({**report.to_dict(), "caption_source": caption_source, "transparent_logo_applied": bool(trans_logo)}),
        )
        fresh = db.get_draft(draft["id"], company["id"])
        if fresh is not None:
            fresh = {**fresh, "caption_source": caption_source}
        return True, 200, "A new post is ready. Review the caption and image, then approve it.", fresh
    except generate.GenerationError as exc:
        return False, 400, str(exc), None
    except Exception as exc:  # noqa: BLE001
        logger.exception("LinkedIn post generation failed for company %s", company["id"])
        return False, 400, f"Could not generate the post: {exc}", None


@app.post("/studio/generate")
def studio_generate(
    request: Request,
    provider: str = Form(generate.DEFAULT_PROVIDER),
    model_openai: str = Form(""),
    model_gemini: str = Form(""),
    brief: str = Form(""),
    content_language: str = Form("en"),
    image_format: str = Form("square"),
    visual_style: str = Form("auto"),
):
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        if _wants_json(request):
            return JSONResponse(
                {"ok": False, "message": "Register or log in before generating."},
                status_code=401,
            )
        return company
    ok, status_code, message, _draft = _do_studio_generate(
        company,
        provider=provider,
        model_openai=model_openai,
        model_gemini=model_gemini,
        brief=brief,
        content_language=content_language,
        image_format=image_format,
        visual_style=visual_style,
    )
    return _publish_result(request, message, ok=ok, status_code=status_code)


@app.post("/api/studio/generate")
def api_studio_generate(request: Request, payload: StudioGeneratePayload):
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    ok, status_code, message, draft = _do_studio_generate(
        company,
        provider=payload.provider,
        model_openai=payload.model_openai,
        model_gemini=payload.model_gemini,
        brief=payload.brief,
        content_language=payload.content_language,
        image_format=payload.image_format,
        visual_style=payload.visual_style,
    )
    if not ok:
        return JSONResponse({"ok": False, "message": message}, status_code=status_code)
    return {"ok": True, "message": message, "draft": draft, "has_image": _draft_has_image(draft)}


def _do_studio_approve(company: dict, draft_id: int, caption: str) -> tuple[bool, str, dict | None]:
    draft = db.get_draft(draft_id, company["id"])
    clean = caption.strip()
    if draft is None or not clean:
        return False, "Generate a post before approving it.", None
    if draft.get("linkedin_post_id"):
        return False, "This post is already on LinkedIn.", draft
    db.update_draft(draft["id"], company["id"], caption=clean[:3000], approved=1)
    return True, "Approved. Post it to LinkedIn when you are ready.", db.get_draft(draft["id"], company["id"])


@app.post("/studio/approve")
def studio_approve(
    request: Request,
    draft_id: int = Form(),
    caption: str = Form(),
):
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        if _wants_json(request):
            return JSONResponse(
                {"ok": False, "message": "Register or log in before approving."},
                status_code=401,
            )
        return company
    ok, msg, _draft = _do_studio_approve(company, draft_id, caption)
    return _publish_result(request, msg, ok=ok)


@app.post("/api/studio/approve")
def api_studio_approve(request: Request, payload: StudioApprovePayload):
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    ok, msg, draft = _do_studio_approve(company, payload.draft_id, payload.caption)
    if not ok:
        return JSONResponse({"ok": False, "message": msg}, status_code=400)
    return {"ok": True, "message": msg, "draft": draft, "has_image": _draft_has_image(draft)}


def _do_studio_revise(company: dict, draft_id: int) -> tuple[bool, str, dict | None]:
    draft = db.get_draft(draft_id, company["id"])
    if draft is None:
        return False, "Generate a post before editing it.", None
    if draft.get("linkedin_post_id"):
        return False, "This post is already on LinkedIn.", draft
    db.update_draft(draft["id"], company["id"], approved=0)
    return True, "Edit the caption, then approve it again.", db.get_draft(draft["id"], company["id"])


@app.post("/studio/revise")
def studio_revise(request: Request, draft_id: int = Form()):
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    ok, msg, _draft = _do_studio_revise(company, draft_id)
    _flash(request, msg, "ok" if ok else "error")
    return RedirectResponse(_back_to(request), status_code=303)


@app.post("/api/studio/revise")
def api_studio_revise(request: Request, payload: StudioDraftIdPayload):
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    ok, msg, draft = _do_studio_revise(company, payload.draft_id)
    if not ok:
        return JSONResponse({"ok": False, "message": msg}, status_code=400)
    return {"ok": True, "message": msg, "draft": draft, "has_image": _draft_has_image(draft)}


async def _do_studio_publish(company: dict, draft_id: int) -> tuple[bool, int, str, str]:
    draft = await run_in_threadpool(db.get_draft, draft_id, company["id"])
    caption = (draft.get("caption") or "").strip() if draft else ""
    if draft is None or not caption:
        return False, 400, "Generate a post before publishing.", ""
    if not draft.get("approved"):
        return False, 400, "Approve the caption before posting.", ""
    if draft.get("image_status") == db.PUBLISH_UNCONFIRMED:
        await run_in_threadpool(db.acknowledge_unconfirmed_publish, draft["id"], company["id"])
        return (
            False,
            409,
            "The last attempt did not get a confirmation from LinkedIn, so it may already be live. "
            "Check your LinkedIn profile first. If the post is not there, click Post again.",
            "",
        )
    connection = await run_in_threadpool(db.get_linkedin, company["id"])
    if not connection or not connection.get("access_token") or not connection.get("member_sub"):
        return False, 400, "Connect LinkedIn (or reconnect it) before posting.", ""
    from video.social.base import SocialAuthError
    from video.social.oauth import fresh_linkedin_token

    try:
        access_token = await run_in_threadpool(fresh_linkedin_token, company["id"], connection)
    except SocialAuthError as exc:
        return False, 401, str(exc), ""
    if not await run_in_threadpool(db.claim_draft_for_publish, draft["id"], company["id"]):
        return (
            False,
            409,
            "This post is already published, being published, or its image expired. Refresh the page.",
            "",
        )

    def _release(status: str) -> None:
        db.update_draft(
            draft["id"],
            company["id"],
            image_status=status,
            image_expires_at=temp_storage.compute_expiry_iso(),
        )

    image_bytes = await run_in_threadpool(_load_draft_image_bytes, draft)
    if not image_bytes:
        await run_in_threadpool(_release, temp_storage.STATUS_UPLOADED)
        return False, 400, "This draft image is missing or expired. Regenerate the image first.", ""
    try:
        post_id = await linkedin.publish_image_post(
            access_token=access_token,
            member_sub=connection["member_sub"],
            caption=caption[:3000],
            image_bytes=image_bytes,
            alt_text=draft.get("alt_text") or "",
        )
    except linkedin.LinkedInUnconfirmedError as exc:
        logger.warning("LinkedIn publish unconfirmed for draft %s: %s", draft["id"], exc)
        await run_in_threadpool(_release, db.PUBLISH_UNCONFIRMED)
        return (
            False,
            504,
            "LinkedIn did not confirm the post in time. It may already be live: check your profile before "
            "posting again.",
            "",
        )
    except linkedin.LinkedInError as exc:
        await run_in_threadpool(_release, temp_storage.STATUS_UPLOADED)
        return False, 502, str(exc), ""
    except Exception as exc:  # noqa: BLE001
        logger.exception("LinkedIn publish failed for draft %s", draft["id"])
        await run_in_threadpool(_release, temp_storage.STATUS_UPLOADED)
        return False, 502, f"Could not publish post: {exc}", ""
    await run_in_threadpool(
        lambda: db.update_draft(
            draft["id"],
            company["id"],
            caption=caption[:3000],
            linkedin_post_id=post_id or "published",
            image_status=temp_storage.STATUS_PUBLISHED,
            image_expires_at=temp_storage.compute_expiry_iso(),
        )
    )
    return True, 200, "Posted to your LinkedIn profile.", post_id or ""


@app.post("/studio/publish")
async def studio_publish(
    request: Request,
    draft_id: int = Form(),
):
    company = await run_in_threadpool(_require_company, request)
    if isinstance(company, RedirectResponse):
        if _wants_json(request):
            return JSONResponse(
                {"ok": False, "message": "Log in before posting.", "login_url": "/login"},
                status_code=401,
            )
        return company
    ok, status_code, message, post_id = await _do_studio_publish(company, draft_id)
    return _publish_result(request, message, ok=ok, status_code=status_code, post_id=post_id)


@app.post("/api/studio/publish")
async def api_studio_publish(request: Request, payload: StudioDraftIdPayload):
    company = await run_in_threadpool(_require_company_api, request)
    if isinstance(company, JSONResponse):
        return company
    ok, status_code, message, post_id = await _do_studio_publish(company, payload.draft_id)
    draft = await run_in_threadpool(db.get_draft, payload.draft_id, company["id"])
    if not ok:
        return JSONResponse({"ok": False, "message": message, "draft": draft}, status_code=status_code)
    return {"ok": True, "message": message, "post_id": post_id, "draft": draft, "has_image": _draft_has_image(draft)}


def _do_studio_regenerate_image(
    company: dict,
    *,
    draft_id: int,
    image_prompt: str,
    image_format: str,
    visual_style: str,
) -> tuple[bool, str, dict | None]:
    draft = db.get_draft(draft_id, company["id"])
    if draft is None:
        return False, "Generate a post before regenerating its image.", None
    if draft.get("linkedin_post_id"):
        return False, "This post is already on LinkedIn.", draft

    provider = generate.normalize_provider(draft["provider"])
    fmt_key = image_format.strip() or draft.get("image_format") or "square"
    style_key = visual_style.strip() or draft.get("visual_style") or "auto"
    edited_prompt = image_prompt.strip()
    img_plan = None
    try:
        brand = resolve_brand_guidelines(company)
        if not edited_prompt:
            img_plan = generate.build_image_plan(
                company,
                draft.get("alt_text") or draft.get("caption") or "",
                caption=draft.get("caption") or "",
                image_format=fmt_key,
                visual_style=style_key,
            )
            edited_prompt = img_plan.prompt
        png_bytes, report = generate.render_image_bytes(
            edited_prompt,
            provider=provider,
            image_format=fmt_key,
            brand=brand,
            plan=img_plan,
        )
        _store_draft_image(
            draft["id"],
            company["id"],
            png_bytes,
            json.dumps(report.to_dict()),
            image_prompt=edited_prompt,
            image_format=fmt_key,
            visual_style=img_plan.visual_style.key if img_plan else style_key,
            approved=0,
        )
        return True, "Image regenerated. Review and approve before posting.", db.get_draft(draft["id"], company["id"])
    except generate.GenerationError as exc:
        return False, f"Could not regenerate the image: {exc}", draft
    except Exception as exc:  # noqa: BLE001
        logger.exception("Image regeneration failed for draft %s", draft["id"])
        return False, f"Could not regenerate the image: {exc}", draft


@app.post("/studio/regenerate-image")
def studio_regenerate_image(
    request: Request,
    draft_id: int = Form(),
    image_prompt: str = Form(""),
    image_format: str = Form(""),
    visual_style: str = Form(""),
):
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        if _wants_json(request):
            return JSONResponse(
                {"ok": False, "message": "Register or log in before regenerating."},
                status_code=401,
            )
        return company
    ok, msg, _draft = _do_studio_regenerate_image(
        company,
        draft_id=draft_id,
        image_prompt=image_prompt,
        image_format=image_format,
        visual_style=visual_style,
    )
    return _publish_result(request, msg, ok=ok)


@app.post("/api/studio/regenerate-image")
def api_studio_regenerate_image(request: Request, payload: StudioRegeneratePayload):
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    ok, msg, draft = _do_studio_regenerate_image(
        company,
        draft_id=payload.draft_id,
        image_prompt=payload.image_prompt,
        image_format=payload.image_format,
        visual_style=payload.visual_style,
    )
    if not ok:
        return JSONResponse({"ok": False, "message": msg}, status_code=400)
    return {"ok": True, "message": msg, "draft": draft, "has_image": _draft_has_image(draft)}


@app.get("/media/{draft_id}")
def media(request: Request, draft_id: int, download: bool = False):
    company_id = _company_id(request)
    if not company_id:
        return RedirectResponse("/login", status_code=303)
    draft = db.get_draft(draft_id, company_id)
    if draft is None or draft.get("image_status") == temp_storage.STATUS_DELETED:
        return RedirectResponse(_back_to(request), status_code=303)
    key = (draft.get("image_key") or "").strip()
    if key:
        storage = temp_storage.get_storage()
        local_p = storage.local_path(key)
        if local_p is not None:
            if download:
                return FileResponse(local_p, media_type="image/png", filename=f"postroom-draft-{draft_id}.png")
            return FileResponse(local_p, media_type="image/png")
        blob = storage.get_bytes(key)
        if blob is not None:
            headers = (
                {"Content-Disposition": f'attachment; filename="postroom-draft-{draft_id}.png"'}
                if download
                else {}
            )
            return Response(content=blob, media_type="image/png", headers=headers)
        return RedirectResponse(_back_to(request), status_code=303)
    path = Path(draft["image_path"]) if draft.get("image_path") else None
    if not path or not path.is_file():
        return RedirectResponse(_back_to(request), status_code=303)
    if download:
        return FileResponse(path, media_type="image/png", filename=f"postroom-draft-{draft_id}.png")
    return FileResponse(path, media_type="image/png")


@app.get("/profile")
def profile() -> Response:
    return _spa_response()


@app.get("/api/profile")
def api_profile_get(request: Request):
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    return {
        "ok": True,
        "company": _public_company(company),
        "linkedin": _public_linkedin(db.get_linkedin(company["id"])),
        "linkedin_ready": linkedin.configured(),
        "theme_css": theme.theme_css(company),
        "theme_color": theme.theme_color(company),
    }


@app.post("/profile")
def profile_save(
    request: Request,
    company_name: str = Form(),
    what_they_do: str = Form(),
    audience: str = Form(),
    offer: str = Form(),
    proof: str = Form(),
    voice: str = Form(),
    brand_colors: str = Form(),
    website: str = Form(""),
):
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    profile_data = _profile_values(
        company_name, what_they_do, audience, offer, proof, voice, brand_colors, website
    )
    if isinstance(profile_data, str):
        _flash(request, profile_data)
        return RedirectResponse("/profile", status_code=303)
    db.update_company(company["id"], **profile_data)
    _flash(request, "Profile saved.", "ok")
    return RedirectResponse("/profile", status_code=303)


@app.post("/api/profile")
def api_profile_save(request: Request, payload: ProfilePayload):
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    profile_data = _profile_values(
        payload.company_name,
        payload.what_they_do,
        payload.audience,
        payload.offer,
        payload.proof,
        payload.voice,
        payload.brand_colors,
        payload.website,
    )
    if isinstance(profile_data, str):
        return JSONResponse({"ok": False, "message": profile_data}, status_code=400)
    db.update_company(company["id"], **profile_data)
    updated = db.get_company(company["id"])
    return {
        "ok": True,
        "message": "Profile saved.",
        "company": _public_company(updated),
        "theme_css": theme.theme_css(updated),
        "theme_color": theme.theme_color(updated),
    }


# ---------- Social account connections (OAuth "Connect" buttons) and admin Platform setup ----------
#
# Every client company connects its own accounts through the shared developer apps that the workspace admin
# registers on /integrations. Tokens are stored per company (encrypted); a company only ever sees, uses or
# disconnects its own connections. The flow logic lives in video/social/oauth.py.

_RETURN_TARGETS = {"/accounts", "/create?platform=linkedin"}


_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}


def _canonical_public_url() -> str:
    return (os.getenv("PUBLIC_BASE_URL") or os.getenv("PRODUCTION_URL") or "").strip().rstrip("/")


def _is_trusted_proxy_client(request: Request) -> bool:
    """Trust forwarded headers only from the local IIS ARR reverse proxy."""
    client = getattr(request, "client", None)
    host = (getattr(client, "host", "") or "").strip().lower()
    return host in _LOOPBACK_HOSTS


def _host_only(netloc: str) -> str:
    s = (netloc or "").strip().lower()
    if s.startswith("["):
        return s.split("]", 1)[0].lstrip("[")
    return s.split(":", 1)[0]


def _request_base(request: Request) -> str:
    from urllib.parse import urlsplit

    if _is_trusted_proxy_client(request):
        xfh = (request.headers.get("x-forwarded-host") or "").split(",", 1)[0].strip()
        if xfh:
            xfp = (request.headers.get("x-forwarded-proto") or "").split(",", 1)[0].strip().lower()
            proto = xfp if xfp in ("http", "https") else (request.url.scheme or "https")
            return f"{proto}://{xfh}".rstrip("/")
        raw_host = (request.headers.get("host") or request.url.netloc or "").strip()
        if _host_only(raw_host) in _LOOPBACK_HOSTS:
            canonical = _canonical_public_url()
            if canonical:
                parsed = urlsplit(canonical)
                if parsed.scheme in ("http", "https") and parsed.netloc:
                    return f"{parsed.scheme}://{parsed.netloc}"
    return str(request.base_url).rstrip("/")


def _oauth_default_return(app: str) -> str:
    return "/create?platform=linkedin" if app == "linkedin" else "/accounts"


def _safe_return(value: str | None, app: str) -> str:
    return value if value in _RETURN_TARGETS else _oauth_default_return(app)


def _callback_host_url(request: Request, redirect: str, extra_query: str = "") -> str | None:
    """The platform returns the browser to the redirect URL's host, and the session cookie is per host.

    Trusts ``X-Forwarded-Host`` only from the local IIS reverse proxy. When IIS ARR rewrites ``Host`` to a
    loopback backend address (e.g. ``127.0.0.1:8090``) without setting ``X-Forwarded-Host``, honors the
    configured canonical ``PUBLIC_BASE_URL`` / ``PRODUCTION_URL`` so valid requests do not hit a false-positive
    ``hostfix=1`` loop while genuine foreign origins remain rejected.
    """
    from urllib.parse import urlsplit

    try:
        target = urlsplit(redirect)
    except ValueError:
        return None
    if not target.scheme or not target.netloc:
        return None
    target_netloc = target.netloc.lower()
    raw_host = (request.headers.get("host") or request.url.netloc or "").strip()
    if _is_trusted_proxy_client(request):
        xfh = (request.headers.get("x-forwarded-host") or "").split(",", 1)[0].strip()
        current = xfh or raw_host
    else:
        current = raw_host
    if current.lower() == target_netloc:
        return None
    # Loopback backend behind IIS ARR with matching canonical PUBLIC_BASE_URL / PRODUCTION_URL
    if _is_trusted_proxy_client(request) and _host_only(current) in _LOOPBACK_HOSTS:
        canonical = _canonical_public_url()
        if canonical:
            can = urlsplit(canonical)
            if can.scheme.lower() == target.scheme.lower() and can.netloc.lower() == target_netloc:
                return None
    return f"{target.scheme}://{target.netloc}{request.url.path}?hostfix=1{extra_query}"


def _linkedin_callback_host_url(request: Request) -> str | None:
    """Kept for compatibility: host check against the LinkedIn redirect URL."""
    return _callback_host_url(request, linkedin.redirect_uri())


def _connect_path(app: str) -> str:
    return "/auth/linkedin" if app == "linkedin" else f"/auth/{app}/connect"


_AFTER_LOGIN_ALLOWED = {_connect_path(a) for a in social_apps.APP_KEYS}


def _start_connect(request: Request, app: str, hostfix: int, next_url: str | None):
    name = social_apps.SPECS[app].display_name
    return_to = _safe_return(next_url, app)
    creds = social_apps.get_credentials(app, request_base=_request_base(request))
    if creds is not None:
        extra = f"&next={return_to}" if next_url and return_to != _oauth_default_return(app) else ""
        other_host = _callback_host_url(request, creds.redirect_uri, extra)
        if other_host and not hostfix:
            return RedirectResponse(other_host, status_code=303)
        if other_host:
            # Already redirected once and the host still differs (e.g. a proxy rewrites Host): explain
            # instead of looping.
            _flash(
                request,
                f"{name} sends you back to {creds.redirect_uri}, which is a different address from the one this "
                "page is open on, so the connection can't be completed here. Open the app at that address (or "
                "ask your admin to update the redirect URL under Platform setup) and try Connect again.",
            )
            return RedirectResponse(return_to, status_code=303)
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        if hostfix:
            # We just moved the user to the callback host, where they aren't signed in yet.
            request.session["after_login"] = _connect_path(app)
            _flash(
                request,
                f"To connect {name}, log in on this address. {name} returns you here after you approve access.",
                "ok",
            )
        return company
    if creds is None:
        if company.get("is_admin"):
            _flash(request, f"{name} isn't set up yet. Add its app details under Platform setup first.")
        else:
            _flash(request, f"{name} isn't set up yet. Ask your workspace admin to set it up.")
        return RedirectResponse(return_to, status_code=303)
    try:
        state, url = social_oauth.start(app, company["id"], return_to=return_to, request_base=_request_base(request))
    except social_oauth.OAuthFlowError as exc:
        _flash(request, str(exc))
        return RedirectResponse(return_to, status_code=303)
    # Bind the state to THIS browser session: a forwarded authorize URL can't attach someone else's
    # account to this company (OAuth login-CSRF / account linking attack).
    request.session[f"oauth_state_{app}"] = state
    return RedirectResponse(url, status_code=302)


def _finish_connect(
    request: Request,
    app: str,
    code: str | None,
    state: str | None,
    error: str | None,
    error_description: str | None,
):
    name = social_apps.SPECS[app].display_name
    expected_state = str(request.session.pop(f"oauth_state_{app}", "") or "")
    record = db.pop_oauth_state_record(state) if state else None
    return_to = _safe_return((record or {}).get("return_to"), app)
    if error:
        reason = (error_description or error or "").replace("+", " ")[:200]
        if error in ("access_denied", "user_denied", "user_cancelled") or "denied" in error.lower():
            _flash(request, f"{name} connection was cancelled. Nothing was changed.")
        else:
            _flash(request, f"{name} connection failed: {reason}")
        return RedirectResponse(return_to, status_code=303)
    session_company = _company_id(request)
    if (
        not code
        or record is None
        or record["platform"] != app
        or not expected_state
        or not secrets.compare_digest(expected_state, str(state))
        or session_company is None
        or int(session_company) != int(record["company_id"])
    ):
        _flash(request, f"That {name} login expired or was started from another session. Try Connect again.")
        return RedirectResponse(return_to, status_code=303)
    try:
        message = social_oauth.finish(
            app, int(record["company_id"]), code, record.get("code_verifier") or "", request_base=_request_base(request)
        )
    except social_oauth.OAuthFlowError as exc:
        _flash(request, str(exc))
        return RedirectResponse(return_to, status_code=303)
    except Exception:  # noqa: BLE001 — network timeouts must not become a 500 page
        logger.exception("%s OAuth exchange failed", name)
        _flash(request, f"{name} could not be reached. Please try Connect again.")
        return RedirectResponse(return_to, status_code=303)
    _flash(request, message, "ok")
    return RedirectResponse(return_to, status_code=303)


def _known_app(app: str) -> str | None:
    app = (app or "").strip().lower()
    return app if app in social_apps.SPECS else None


@app.get("/auth/linkedin")
def auth_linkedin(request: Request, hostfix: int = 0, next: str | None = None):  # noqa: A002
    return _start_connect(request, "linkedin", hostfix, next)


@app.get("/auth/callback")
def auth_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    error_description: str | None = None,
):
    """Legacy LinkedIn redirect URL (LINKEDIN_REDIRECT_URI=.../auth/callback keeps working)."""
    return _finish_connect(request, "linkedin", code, state, error, error_description)


@app.get("/auth/{app_key}/connect")
def auth_connect(request: Request, app_key: str, hostfix: int = 0, next: str | None = None):  # noqa: A002
    known = _known_app(app_key)
    if known is None:
        return RedirectResponse("/accounts", status_code=303)
    return _start_connect(request, known, hostfix, next)


@app.get("/auth/{app_key}/callback")
def auth_platform_callback(
    request: Request,
    app_key: str,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    error_description: str | None = None,
):
    known = _known_app(app_key)
    if known is None:
        return RedirectResponse("/accounts", status_code=303)
    return _finish_connect(request, known, code, state, error, error_description)


@app.post("/auth/{app_key}/choose")
def auth_choose_account(
    request: Request,
    app_key: str,
    choice_id: str = Form(),
    include_instagram: str = Form(""),
):
    """Second step for Meta (which Facebook Page) and LinkedIn (which LinkedIn Page)."""
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    known = _known_app(app_key)
    if known not in ("meta", "linkedin"):
        return RedirectResponse("/accounts", status_code=303)
    try:
        message = social_oauth.choose_pending(
            company["id"], known, choice_id, include_instagram=include_instagram in ("1", "on", "true")
        )
    except social_oauth.OAuthFlowError as exc:
        _flash(request, str(exc))
        return RedirectResponse("/accounts", status_code=303)
    _flash(request, message, "ok")
    return RedirectResponse("/accounts", status_code=303)


@app.post("/auth/{app_key}/choose/cancel")
def auth_choose_cancel(request: Request, app_key: str):
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    known = _known_app(app_key)
    if known:
        social_oauth.clear_pending(company["id"], known)
    return RedirectResponse("/accounts", status_code=303)


@app.post("/auth/disconnect")
def auth_disconnect(request: Request, next: str = Form("")) -> RedirectResponse:  # noqa: A002
    company_id = _company_id(request)
    if company_id:
        db.clear_linkedin(company_id)
        _flash(request, "LinkedIn disconnected.", "ok")
    return RedirectResponse(_safe_return(next, "linkedin"), status_code=303)


@app.get("/api/accounts")
def api_accounts_get(request: Request):
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    return {
        "ok": True,
        "company": _public_company(company),
        "linkedin": _public_linkedin(db.get_linkedin(company["id"])),
        "linkedin_ready": linkedin.configured(),
        "cards": social_oauth.account_cards(company["id"]),
        "pending": social_oauth.pending_choices(company["id"]),
        "is_admin": bool(company.get("is_admin")),
        "flash": _pop_flash(request),
    }


@app.post("/api/accounts/choose/{app_key}")
def api_accounts_choose(request: Request, app_key: str, payload: AccountChoosePayload):
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    known = _known_app(app_key)
    if known not in ("meta", "linkedin"):
        return JSONResponse({"ok": False, "message": "Unsupported account selection."}, status_code=400)
    try:
        message = social_oauth.choose_pending(
            company["id"], known, payload.choice_id, include_instagram=payload.include_instagram
        )
    except social_oauth.OAuthFlowError as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
    return {"ok": True, "message": message}


@app.post("/api/accounts/choose/{app_key}/cancel")
def api_accounts_choose_cancel(request: Request, app_key: str):
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    known = _known_app(app_key)
    if known:
        social_oauth.clear_pending(company["id"], known)
    return {"ok": True, "message": "Cancelled."}


def _do_accounts_disconnect(company: dict, platform: str) -> tuple[bool, str]:
    cards = {c["platform"]: c for c in social_oauth.account_cards(company["id"])}
    if platform == "linkedin_personal":
        db.clear_linkedin(company["id"])
    elif platform in social_apps.PLATFORM_APP:
        with db.session() as conn:
            # company_id in the WHERE clause: a company can only ever remove its own connection.
            conn.execute(
                "DELETE FROM social_connections WHERE company_id = ? AND platform = ?", (company["id"], platform)
            )
    else:
        return False, "Unknown platform."
    label = cards.get(platform, {}).get("label") or platform
    return True, f"{label} disconnected."


@app.post("/accounts/disconnect")
def accounts_disconnect(request: Request, platform: str = Form()):
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    ok, msg = _do_accounts_disconnect(company, platform)
    _flash(request, msg, "ok" if ok else "error")
    return RedirectResponse("/accounts", status_code=303)


@app.post("/api/accounts/disconnect")
def api_accounts_disconnect(request: Request, payload: AccountDisconnectPayload):
    company = _require_company_api(request)
    if isinstance(company, JSONResponse):
        return company
    ok, msg = _do_accounts_disconnect(company, payload.platform)
    if not ok:
        return JSONResponse({"ok": False, "message": msg}, status_code=400)
    return {"ok": True, "message": msg}


def _require_admin(request: Request) -> dict | RedirectResponse:
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    if not company.get("is_admin"):
        _flash(request, "Only your workspace admin can open Platform setup.")
        return RedirectResponse("/accounts", status_code=303)
    return company


def _serialize_admin_apps(request: Request) -> list[dict]:
    from dataclasses import asdict

    apps = social_apps.admin_summary(_request_base(request))
    return [{**a, "spec": asdict(a["spec"])} for a in apps]


@app.get("/integrations")
def integrations_page() -> Response:
    return _spa_response()


@app.get("/api/integrations")
def api_integrations_get(request: Request):
    company = _require_admin_api(request)
    if isinstance(company, JSONResponse):
        return company
    return {
        "ok": True,
        "company": _public_company(company),
        "apps": _serialize_admin_apps(request),
        "flash": _pop_flash(request),
    }


@app.post("/integrations/{app_key}")
async def integrations_save(request: Request, app_key: str):
    company = await run_in_threadpool(_require_admin, request)
    if isinstance(company, RedirectResponse):
        return company
    known = _known_app(app_key)
    if known is None:
        return RedirectResponse("/integrations", status_code=303)
    form = await request.form()
    extra = {f.name: form.get(f.name) for f in social_apps.SPECS[known].extra_fields}
    try:
        await run_in_threadpool(
            social_apps.save_credentials,
            known,
            client_id=str(form.get("client_id") or ""),
            client_secret=str(form.get("client_secret") or ""),
            redirect_uri=str(form.get("redirect_uri") or ""),
            extra=extra,
            updated_by=int(company["id"]),
        )
    except ValueError as exc:
        _flash(request, f"{social_apps.SPECS[known].display_name}: {exc}")
        return RedirectResponse(f"/integrations#app-{known}", status_code=303)
    _flash(request, f"{social_apps.SPECS[known].display_name} saved. Client companies can now connect.", "ok")
    return RedirectResponse(f"/integrations#app-{known}", status_code=303)


@app.post("/api/integrations/{app_key}")
async def api_integrations_save(request: Request, app_key: str, payload: IntegrationSavePayload):
    company = await run_in_threadpool(_require_admin_api, request)
    if isinstance(company, JSONResponse):
        return company
    known = _known_app(app_key)
    if known is None:
        return JSONResponse({"ok": False, "message": "Unknown integration."}, status_code=404)
    extra = {
        f.name: ("1" if payload.extra.get(f.name) is True else payload.extra.get(f.name))
        for f in social_apps.SPECS[known].extra_fields
    }
    try:
        await run_in_threadpool(
            social_apps.save_credentials,
            known,
            client_id=payload.client_id,
            client_secret=payload.client_secret,
            redirect_uri=payload.redirect_uri,
            extra=extra,
            updated_by=int(company["id"]),
        )
    except ValueError as exc:
        return JSONResponse({"ok": False, "message": f"{social_apps.SPECS[known].display_name}: {exc}"}, status_code=400)
    return {
        "ok": True,
        "message": f"{social_apps.SPECS[known].display_name} saved. Client companies can now connect.",
    }


@app.post("/integrations/{app_key}/remove")
def integrations_remove(request: Request, app_key: str):
    company = _require_admin(request)
    if isinstance(company, RedirectResponse):
        return company
    known = _known_app(app_key)
    if known:
        social_apps.clear_credentials(known)
        _flash(request, f"{social_apps.SPECS[known].display_name} app details removed.", "ok")
    return RedirectResponse("/integrations", status_code=303)


@app.post("/api/integrations/{app_key}/remove")
def api_integrations_remove(request: Request, app_key: str):
    company = _require_admin_api(request)
    if isinstance(company, JSONResponse):
        return company
    known = _known_app(app_key)
    if known is None:
        return JSONResponse({"ok": False, "message": "Unknown integration."}, status_code=404)
    social_apps.clear_credentials(known)
    return {"ok": True, "message": f"{social_apps.SPECS[known].display_name} app details removed."}
