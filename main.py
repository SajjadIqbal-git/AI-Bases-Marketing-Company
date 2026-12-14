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
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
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
templates = Jinja2Templates(directory=str(FRONTEND))
# Per-workspace colours: base.html inlines theme.theme_css(company) as CSS custom properties,
# computed from the company's brand_colors (product default when logged out).
templates.env.globals["brand_theme_css"] = theme.theme_css
templates.env.globals["brand_theme_color"] = theme.theme_color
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
    allow_origin_regex=None if _env_bool("APP_PRODUCTION", os.getenv("APP_ENV", "").strip().lower() == "production")
    else r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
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


def _studio_context(request: Request, company: dict) -> dict:
    draft = db.latest_draft(company["id"])
    connection = db.get_linkedin(company["id"])
    return {
        "request": request,
        "title": "Studio",
        "company": company,
        "draft": draft,
        "has_image": _draft_has_image(draft),
        "linkedin": connection,
        "linkedin_ready": linkedin.configured(),
        "openai_models": generate.models_for("openai"),
        "gemini_models": generate.models_for("gemini"),
        "linkedin_formats": list(LINKEDIN_FORMATS.values()),
        "visual_styles": list(VISUAL_STYLES.values()),
        "flash": _pop_flash(request),
    }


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
    ok = db_ok and cleanup_running and video_cleanup_running
    return JSONResponse(
        {
            "status": "ok" if ok else "degraded",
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


@app.get("/styles.css")
def styles() -> FileResponse:
    return FileResponse(FRONTEND / "styles.css", media_type="text/css")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Pages declare an inline icon; this stops stray /favicon.ico requests logging 404 console errors."""
    return Response(status_code=204)


@app.get("/demo")
def demo_page() -> RedirectResponse:
    """Legacy static demo page was removed; send visitors to the real workspace."""
    return RedirectResponse("/create", status_code=303)


@app.get("/")
def home(request: Request) -> RedirectResponse:
    if _company_id(request):
        return RedirectResponse("/dashboard", status_code=303)
    return RedirectResponse("/login", status_code=303)


@app.get("/create")
def create_content_page(request: Request, platform: str = "linkedin", format: str = "image"):  # noqa: A002
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    from video import platforms as content_platforms
    from video.router import list_model_options

    ctx = _studio_context(request, company)
    ctx["title"] = "Create Content"
    ctx["models"] = list_model_options()
    ctx["initial_platform"] = content_platforms.page_platform(platform)
    ctx["content_platforms"] = [p.to_dict() for p in content_platforms.all_platforms()]
    ctx["initial_format"] = "video" if format == "video" else "image"
    ctx["linkedin_page_name"] = ""
    try:
        from video.social import list_company_platforms

        for p in list_company_platforms(company["id"]):
            if p.get("platform") == "linkedin_organization" and p.get("connected"):
                ctx["linkedin_page_name"] = p.get("account_name") or "your company Page"
    except Exception:  # noqa: BLE001 - the publish choice is optional; never break the page
        logger.exception("Could not load LinkedIn Page connection for company %s", company["id"])
    return templates.TemplateResponse(request, "create.html", ctx)


@app.get("/dashboard")
def dashboard_page(request: Request):
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    from video import jobs as vjobs
    from video.social import list_company_platforms
    from video.platforms import VIDEO_PUBLISH_TARGETS, all_platforms

    drafts = db.list_drafts(company["id"], limit=50)
    video_jobs = vjobs.list_company_jobs(company["id"], limit=50)
    image_count = len(drafts)
    video_count = len(video_jobs)
    vplats = [p for p in list_company_platforms(company["id"]) if p.get("platform") in VIDEO_PUBLISH_TARGETS]
    connected_video_count = sum(1 for p in vplats if p.get("connected"))
    # The dashboard's "Recent content" list: newest images and videos, merged.
    platform_labels = {p.key: p.display_name for p in all_platforms()}
    recent_items = []
    for d in drafts[:5]:
        raw = str(d.get("image_status") or "").upper()
        published = bool(d.get("linkedin_post_id"))
        recent_items.append({
            "kind": "image",
            "title": f"LinkedIn image post #{d['id']}",
            "summary": (d.get("caption") or "")[:120],
            "status_label": "Published" if published else _IMAGE_STATUS_LABELS.get(raw, raw.replace("_", " ").capitalize() or "Ready"),
            "tone": "ok" if published else "",
            "created_at": str(d.get("created_at") or ""),
            "created_label": _friendly_time(d.get("created_at")),
        })
    for j in video_jobs[:5]:
        tp = str((j.get("settings") or {}).get("target_platform") or "facebook_page")
        status = str(j.get("status") or "")
        kind_label = {"animated": "animated video", "talking_avatar": "presenter video"}.get(j.get("generation_mode"), "video")
        recent_items.append({
            "kind": "video",
            "title": f"{platform_labels.get(tp, tp)} {kind_label} #{j['id']}",
            "summary": (j.get("prompt") or "")[:120],
            "status_label": _job_status_label(status),
            "tone": "ok" if status == "COMPLETED" else ("err" if status in ("FAILED", "EXPIRED", "CANCELLED") else "warn"),
            "created_at": str(j.get("created_at") or ""),
            "created_label": _friendly_time(j.get("created_at")),
        })
    recent_items.sort(key=lambda item: item["created_at"], reverse=True)
    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "title": "Dashboard",
            "company": company,
            "linkedin": db.get_linkedin(company["id"]),
            "linkedin_ready": linkedin.configured(),
            "image_count": image_count,
            "video_count": video_count,
            "connected_video_count": connected_video_count,
            "video_channel_total": len(VIDEO_PUBLISH_TARGETS),
            "content_platforms": [p.to_dict() for p in all_platforms()],
            "recent_items": recent_items[:5],
            "video_channels": vplats,
        },
    )


@app.get("/history")
def history_page(request: Request):
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    from video import jobs as vjobs
    from video.social import list_job_publications

    from video.platforms import all_platforms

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
        video_items.append(
            {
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
            }
        )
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
        image_items.append(
            {**d, "image_url": img_url, "status_label": img_status, "created_label": _friendly_time(d.get("created_at"))}
        )
    return templates.TemplateResponse(
        request,
        "history.html",
        {
            "title": "Content History",
            "company": company,
            "video_items": video_items,
            "image_items": image_items,
        },
    )


@app.get("/accounts")
def accounts_page(request: Request):
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    return templates.TemplateResponse(
        request,
        "accounts.html",
        {
            "title": "Social Accounts",
            "company": company,
            "linkedin": db.get_linkedin(company["id"]),
            "linkedin_ready": linkedin.configured(),
            "cards": social_oauth.account_cards(company["id"]),
            "pending": social_oauth.pending_choices(company["id"]),
            "is_admin": bool(company.get("is_admin")),
            "flash": _pop_flash(request),
        },
    )


@app.get("/login")
def login_page(request: Request):
    if _company_id(request):
        return RedirectResponse("/dashboard", status_code=303)
    return templates.TemplateResponse(
        request,
        "login.html",
        {"title": "Log in", "flash": _pop_flash(request), "email": ""},
    )


@app.post("/login")
def login(request: Request, email: str = Form(), password: str = Form()):
    email_clean = email.strip().lower()
    throttle_key = _login_key(request, email_clean)
    if _login_blocked(throttle_key):
        return _page_result(
            request,
            "Too many failed attempts. Wait 15 minutes and try again.",
            ok=False,
            error_to="/login",
            success_to="/dashboard",
            status_code=429,
        )
    record = db.get_company_by_email(email_clean)
    if record is None or not _check_password(password, record["password_hash"]):
        _record_login_fail(throttle_key)
        return _page_result(request, "That email and password do not match.", ok=False, error_to="/login", success_to="/dashboard")
    _LOGIN_FAILS.pop(throttle_key, None)
    after_login = str(request.session.get("after_login") or "")
    success_to = after_login if after_login in _AFTER_LOGIN_ALLOWED else "/dashboard"
    # Fresh session on login (prevents session fixation carrying over pre-login state).
    request.session.clear()
    request.session["company_id"] = record["id"]
    return _page_result(request, "Logged in.", ok=True, error_to="/login", success_to=success_to)


@app.get("/forgot-password")
def forgot_password_page(request: Request):
    return templates.TemplateResponse(
        request,
        "forgot_password.html",
        {"title": "Forgot password", "flash": _pop_flash(request)},
    )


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


@app.post("/forgot-password")
def forgot_password(request: Request, email: str = Form()):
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
    _flash(
        request,
        "If that email is registered, a password reset link has been generated (check your email, or server logs if SMTP is not configured).",
        "ok",
    )
    return RedirectResponse("/forgot-password", status_code=303)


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
def reset_password_page(request: Request, token: str = ""):
    row = db.get_password_reset_token(token.strip()) if token.strip() else None
    valid = _is_reset_token_valid(row)
    if not valid and token.strip():
        _flash(request, "This reset link is invalid or has expired.")
    return templates.TemplateResponse(
        request,
        "reset_password.html",
        {"title": "Reset password", "flash": _pop_flash(request), "token": token.strip(), "token_valid": valid},
    )


@app.post("/reset-password")
def reset_password(
    request: Request,
    token: str = Form(),
    password: str = Form(),
    confirm_password: str = Form(),
):
    tok = token.strip()
    row = db.get_password_reset_token(tok)
    if not _is_reset_token_valid(row):
        _flash(request, "This reset link is invalid or has expired.")
        return RedirectResponse("/forgot-password", status_code=303)
    if len(password) < 8:
        _flash(request, "Use a password of at least 8 characters.")
        return RedirectResponse(f"/reset-password?token={tok}", status_code=303)
    if len(password.encode()) > 72:
        _flash(request, "Password must be 72 bytes or fewer.")
        return RedirectResponse(f"/reset-password?token={tok}", status_code=303)
    if password != confirm_password:
        _flash(request, "Passwords do not match.")
        return RedirectResponse(f"/reset-password?token={tok}", status_code=303)
    db.update_company_password(int(row["company_id"]), _hash_password(password))
    db.mark_password_reset_used(tok)
    _LOGIN_FAILS.clear()
    _flash(request, "Password updated. You can now log in.", "ok")
    return RedirectResponse("/login", status_code=303)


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
    full = db.get_company_by_email(company["email"])
    if full is None or not _check_password(current_password, full["password_hash"]):
        _flash(request, "Current password is incorrect.")
        return RedirectResponse("/profile", status_code=303)
    if len(new_password) < 8:
        _flash(request, "New password must be at least 8 characters.")
        return RedirectResponse("/profile", status_code=303)
    if len(new_password.encode()) > 72:
        _flash(request, "New password must be 72 bytes or fewer.")
        return RedirectResponse("/profile", status_code=303)
    if new_password != confirm_password:
        _flash(request, "New passwords do not match.")
        return RedirectResponse("/profile", status_code=303)
    db.update_company_password(company["id"], _hash_password(new_password))
    _flash(request, "Password changed successfully.", "ok")
    return RedirectResponse("/profile", status_code=303)


@app.get("/register")
def register_page(request: Request):
    if _company_id(request):
        return RedirectResponse("/dashboard", status_code=303)
    return templates.TemplateResponse(
        request,
        "register.html",
        {"title": "Register", "flash": _pop_flash(request), "form": {}},
    )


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
    email_clean = email.strip().lower()
    profile = _profile_values(
        company_name, what_they_do, audience, offer, proof, voice, brand_colors, website
    )
    if not email_clean or "@" not in email_clean:
        return _page_result(request, "Enter a valid work email.", ok=False, error_to="/register", success_to="/dashboard")
    if len(password) < 8:
        return _page_result(request, "Use a password of at least 8 characters.", ok=False, error_to="/register", success_to="/dashboard")
    if len(password.encode("utf-8")) > 72:
        # bcrypt >= 4.1 raises ValueError above 72 bytes, which previously surfaced as a 500.
        return _page_result(request, "Use a password of at most 72 bytes (about 72 characters).", ok=False, error_to="/register", success_to="/dashboard")
    if isinstance(profile, str):
        return _page_result(request, profile, ok=False, error_to="/register", success_to="/dashboard")
    if db.get_company_by_email(email_clean):
        return _page_result(request, "That email is already registered. Log in instead.", ok=False, error_to="/register", success_to="/dashboard")
    company = db.create_company(email=email_clean, password_hash=_hash_password(password), **profile)
    request.session["company_id"] = company["id"]
    return _page_result(request, "Company registered.", ok=True, error_to="/register", success_to="/dashboard")


@app.post("/logout")
def logout(request: Request):
    request.session.clear()
    if _wants_json(request):
        return {"ok": True, "message": "Logged out."}
    return RedirectResponse("/login", status_code=303)


@app.get("/studio")
def studio(request: Request):
    """Legacy URL: the LinkedIn studio now lives inside the unified /create workspace."""
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    return RedirectResponse(CREATE_LINKEDIN_URL, status_code=303)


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
    if content_language == "ar":
        brief = f"{brief.strip()} (Write caption and hashtags in Arabic)".strip()
    elif content_language == "both":
        brief = f"{brief.strip()} (Include bilingual English and Arabic caption)".strip()
    provider = generate.normalize_provider(provider)
    selected_model = {"openai": model_openai, "gemini": model_gemini}[provider]
    model = generate.resolve_model(provider, selected_model)
    previous = db.latest_draft(company["id"])
    avoid = previous["angle"] if previous else ""
    previous_style = previous.get("visual_style") if previous else None
    try:
        plan = generate.strategize(company, provider, model, avoid, brief)
        chosen = plan["captions"][plan["recommended"]]
        edited = generate.edit_caption(company, provider, model, chosen, plan["art_direction"])
        img_plan = generate.build_image_plan(
            company,
            edited["image_brief"],
            caption=edited["caption"],
            brief=brief,
            image_format=image_format,
            visual_style=visual_style,
            previous_style=previous_style,
        )
        draft = db.create_draft(
            company_id=company["id"],
            angle=plan["angle"],
            provider=provider,
            model=model,
            captions=plan["captions"],
            caption=edited["caption"],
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
        _store_draft_image(
            draft["id"],
            company["id"],
            png_bytes,
            json.dumps(report.to_dict()),
        )
        message = "A new post is ready. Review the caption and image, then approve it."
        ok = True
        status_code = 200
    except generate.GenerationError as exc:
        message = str(exc)
        ok = False
        status_code = 400
    except Exception as exc:  # noqa: BLE001
        logger.exception("LinkedIn post generation failed for company %s", company["id"])
        message = f"Could not generate the post: {exc}"
        ok = False
        status_code = 400
    return _publish_result(request, message, ok=ok, status_code=status_code)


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
    draft = db.get_draft(draft_id, company["id"])
    caption = caption.strip()
    if draft is None or not caption:
        return _publish_result(request, "Generate a post before approving it.", ok=False)
    if draft.get("linkedin_post_id"):
        return _publish_result(request, "This post is already on LinkedIn.", ok=False)
    db.update_draft(draft["id"], company["id"], caption=caption[:3000], approved=1)
    return _publish_result(request, "Approved. Post it to LinkedIn when you are ready.", ok=True)


@app.post("/studio/revise")
def studio_revise(request: Request, draft_id: int = Form()):
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    draft = db.get_draft(draft_id, company["id"])
    if draft is None:
        _flash(request, "Generate a post before editing it.")
        return RedirectResponse(_back_to(request), status_code=303)
    if draft.get("linkedin_post_id"):
        _flash(request, "This post is already on LinkedIn.")
        return RedirectResponse(_back_to(request), status_code=303)
    db.update_draft(draft["id"], company["id"], approved=0)
    _flash(request, "Edit the caption, then approve it again.", "ok")
    return RedirectResponse(_back_to(request), status_code=303)


@app.post("/studio/publish")
async def studio_publish(
    request: Request,
    draft_id: int = Form(),
):
    # Every DB/file call runs in the threadpool: this is an async route and SQLite/file IO would otherwise
    # block the whole event loop (all users) for the duration.
    company = await run_in_threadpool(_require_company, request)
    if isinstance(company, RedirectResponse):
        if _wants_json(request):
            return JSONResponse(
                {"ok": False, "message": "Log in before posting.", "login_url": "/login"},
                status_code=401,
            )
        return company
    draft = await run_in_threadpool(db.get_draft, draft_id, company["id"])
    caption = (draft.get("caption") or "").strip() if draft else ""
    if draft is None or not caption:
        return _publish_result(request, "Generate a post before publishing.", ok=False)
    if not draft.get("approved"):
        return _publish_result(request, "Approve the caption before posting.", ok=False)
    if draft.get("image_status") == db.PUBLISH_UNCONFIRMED:
        # A previous attempt timed out (or the server restarted) after LinkedIn may already have posted it.
        # Warn once; the next click is treated as "I checked, it's not there — post it".
        await run_in_threadpool(db.acknowledge_unconfirmed_publish, draft["id"], company["id"])
        return _publish_result(
            request,
            "The last attempt did not get a confirmation from LinkedIn, so it may already be live. "
            "Check your LinkedIn profile first. If the post is not there, click Post again.",
            ok=False,
            status_code=409,
        )
    connection = await run_in_threadpool(db.get_linkedin, company["id"])
    if not connection or not connection.get("access_token") or not connection.get("member_sub"):
        return _publish_result(request, "Connect LinkedIn (or reconnect it) before posting.", ok=False)
    # Refresh an expiring LinkedIn sign-in (or flag "needs reconnect") before using it.
    from video.social.base import SocialAuthError
    from video.social.oauth import fresh_linkedin_token

    try:
        access_token = await run_in_threadpool(fresh_linkedin_token, company["id"], connection)
    except SocialAuthError as exc:
        return _publish_result(request, str(exc), ok=False, status_code=401)
    # Claim BEFORE reading the image: the cleanup task never deletes PUBLISHING images.
    if not await run_in_threadpool(db.claim_draft_for_publish, draft["id"], company["id"]):
        return _publish_result(
            request,
            "This post is already published, being published, or its image expired. Refresh the page.",
            ok=False,
            status_code=409,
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
        return _publish_result(request, "This draft image is missing or expired. Regenerate the image first.", ok=False)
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
        return _publish_result(
            request,
            "LinkedIn did not confirm the post in time. It may already be live: check your profile before "
            "posting again.",
            ok=False,
            status_code=504,
        )
    except linkedin.LinkedInError as exc:
        await run_in_threadpool(_release, temp_storage.STATUS_UPLOADED)
        return _publish_result(request, str(exc), ok=False, status_code=502)
    except Exception as exc:  # noqa: BLE001
        logger.exception("LinkedIn publish failed for draft %s", draft["id"])
        await run_in_threadpool(_release, temp_storage.STATUS_UPLOADED)
        return _publish_result(request, f"Could not publish post: {exc}", ok=False, status_code=502)
    await run_in_threadpool(
        lambda: db.update_draft(
            draft["id"],
            company["id"],
            caption=caption[:3000],
            # Non-empty sentinel when LinkedIn omits x-restli-id, so the draft can't be published twice.
            linkedin_post_id=post_id or "published",
            image_status=temp_storage.STATUS_PUBLISHED,
            image_expires_at=temp_storage.compute_expiry_iso(),
        )
    )
    return _publish_result(
        request,
        "Posted to your LinkedIn profile.",
        ok=True,
        post_id=post_id or "",
    )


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
    draft = db.get_draft(draft_id, company["id"])
    if draft is None:
        return _publish_result(request, "Generate a post before regenerating its image.", ok=False)
    if draft.get("linkedin_post_id"):
        return _publish_result(request, "This post is already on LinkedIn.", ok=False)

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
        return _publish_result(request, "Image regenerated. Review and approve before posting.", ok=True)
    except generate.GenerationError as exc:
        return _publish_result(request, f"Could not regenerate the image: {exc}", ok=False)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Image regeneration failed for draft %s", draft["id"])
        return _publish_result(request, f"Could not regenerate the image: {exc}", ok=False)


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
def profile(request: Request):
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    connection = db.get_linkedin(company["id"])
    return templates.TemplateResponse(
        request,
        "profile.html",
        {
            "title": "Profile",
            "company": company,
            "linkedin": connection,
            "linkedin_ready": linkedin.configured(),
            "flash": _pop_flash(request),
        },
    )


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


# ---------- Social account connections (OAuth "Connect" buttons) and admin Platform setup ----------
#
# Every client company connects its own accounts through the shared developer apps that the workspace admin
# registers on /integrations. Tokens are stored per company (encrypted); a company only ever sees, uses or
# disconnects its own connections. The flow logic lives in video/social/oauth.py.

_RETURN_TARGETS = {"/accounts", "/create?platform=linkedin"}


def _request_base(request: Request) -> str:
    return str(request.base_url).rstrip("/")


def _oauth_default_return(app: str) -> str:
    return "/create?platform=linkedin" if app == "linkedin" else "/accounts"


def _safe_return(value: str | None, app: str) -> str:
    return value if value in _RETURN_TARGETS else _oauth_default_return(app)


def _callback_host_url(request: Request, redirect: str, extra_query: str = "") -> str | None:
    """The platform returns the browser to the redirect URL's host, and the session cookie is per host.

    If the app was opened on a different host (e.g. 127.0.0.1:8000 while the redirect URL says
    localhost:8000), the callback arrives without the session and every attempt looks "expired". Returns
    the same path on the redirect URL's host so the whole flow runs there, or None when the hosts match.
    """
    from urllib.parse import urlsplit

    try:
        target = urlsplit(redirect)
    except ValueError:
        return None
    if not target.scheme or not target.netloc:
        return None
    current = (request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc or "")
    if current.strip().lower() == target.netloc.lower():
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


@app.post("/accounts/disconnect")
def accounts_disconnect(request: Request, platform: str = Form()):
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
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
        _flash(request, "Unknown platform.")
        return RedirectResponse("/accounts", status_code=303)
    label = cards.get(platform, {}).get("label") or platform
    _flash(request, f"{label} disconnected.", "ok")
    return RedirectResponse("/accounts", status_code=303)


def _require_admin(request: Request) -> dict | RedirectResponse:
    company = _require_company(request)
    if isinstance(company, RedirectResponse):
        return company
    if not company.get("is_admin"):
        _flash(request, "Only your workspace admin can open Platform setup.")
        return RedirectResponse("/accounts", status_code=303)
    return company


@app.get("/integrations")
def integrations_page(request: Request):
    company = _require_admin(request)
    if isinstance(company, RedirectResponse):
        return company
    return templates.TemplateResponse(
        request,
        "integrations.html",
        {
            "title": "Platform setup",
            "company": company,
            "apps": social_apps.admin_summary(_request_base(request)),
            "flash": _pop_flash(request),
        },
    )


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
