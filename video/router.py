"""FastAPI router for persistent video generation jobs and temporary media access."""

from __future__ import annotations

import ipaddress
import os
import urllib.parse
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

import db
import linkedin
from video import jobs, storage
from video.animated.planner import (
    ANIMATION_STYLES,
    SUPPORTED_ANIMATED_ASPECTS,
    SUPPORTED_ANIMATED_DURATIONS,
    VISUAL_THEMES,
    plan_animated_scenes,
)
from video.composer import (
    ComposerError,
    ComposerMissingDependencyError,
    CompositionCancelledError,
    ComposeOptions,
    check_ffmpeg_available,
    compose_video,
)
from video.cultural import validate_video_content, validate_video_scene
from video.pricing import PricingError, SpendApprovalError, SpendLimitExceededError, estimate_cost
from video.prompt_helper import build_video_prompt
from video.providers.base import VideoValidationError
from video.providers.fal_provider import (
    CAPABILITIES,
    H3_I2V_MODEL,
    H3_T2V_MODEL,
    HAILUO02_I2V_MODEL,
    FalVideoProvider,
)
from video.social import (
    SocialPublishingError,
    check_publish_compatibility,
    list_company_platforms,
    list_job_publications,
    publish_video_to_platforms,
    save_social_connection,
)
from video.subtitles import SubtitleError, SubtitleStyle, build_subtitles, translate_script
from video.voiceover import (
    VoiceoverError,
    adapt_arabic_script_for_saudi,
    get_voiceover_provider,
    list_voices,
    resolve_voice,
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
templates = Jinja2Templates(directory=str(FRONTEND_DIR))

page_router = APIRouter(tags=["video-studio-pages"])
router = APIRouter(prefix="/api/video", tags=["video"])


class CreateVideoJobPayload(BaseModel):
    provider: str = "fal"
    video_mode: str = "realistic"  # "realistic" | "animated"
    model: str
    generation_mode: str  # "text_to_video" | "image_to_video"
    prompt: str = Field(..., min_length=1, max_length=2000)
    duration: int | None = None
    resolution: str | None = None
    aspect_ratio: str = "16:9"
    source_draft_id: int | None = None
    end_image_url: str | None = None
    prompt_enhance: bool = False
    seed: int | None = None
    visual_style: str = "corporate"
    animation_style: str = "brand_intro"
    visual_theme: str = "executive_navy"
    voiceover_language: str = "en"  # "none" | "en" | "ar"
    voice_gender: str = "female"
    voice_tone: str = "professional"
    subtitle_language: str = "none"  # "none" | "en" | "ar" | "both"
    background_music: str = "none"
    cost_approved: bool = False
    max_spend_usd: float | None = None
    idempotency_key: str | None = Field(default=None, max_length=128)


class EstimateCostPayload(BaseModel):
    model: str
    duration: int
    resolution: str | None = None
    scene_count: int = 1


class PromptSuggestPayload(BaseModel):
    brief: str = ""
    generation_mode: str = "text_to_video"
    aspect_ratio: str = "16:9"
    duration: int = 5
    use_ai: bool = False
    ai_provider: str = "openai"


class VoiceoverGeneratePayload(BaseModel):
    script: str = Field(..., min_length=1, max_length=3000)
    language: str = "en"  # "en" | "ar"
    gender: str = "female"
    tone: str = "professional"
    voice_id: str | None = None
    arabic_dialect: str = "msa"  # "msa" | "saudi"
    provider: str | None = None


class SubtitlesGeneratePayload(BaseModel):
    subtitle_language: str = "en"  # "none" | "en" | "ar" | "both"
    script_en: str = ""
    script_ar: str = ""
    auto_translate: bool = False
    translation_provider: str = "openai"
    font_name: str = "Tahoma"
    font_size: int = 20
    position: str = "bottom"
    background_opacity: float = 0.6
    use_whisper: bool = True


class CulturalValidatePayload(BaseModel):
    scene_prompt: str = ""
    script_en: str = ""
    script_ar: str = ""
    dialect: str = "msa"
    apply_corrections: bool = False


class ComposeJobPayload(BaseModel):
    aspect_ratio: str = "16:9"
    use_voiceover: bool = True
    use_subtitles: bool = True
    music_track: str = "none"  # "none" or safe filename inside assets/music/
    music_volume: float = 0.20
    duck_music: bool = True
    fade_seconds: float = 0.5


class SocialConnectionPayload(BaseModel):
    platform: str
    account_id: str = Field(..., min_length=1, max_length=256)
    account_name: str = ""
    access_token: str = Field(..., min_length=1, max_length=4096)
    refresh_token: str | None = None
    scopes: str = ""


class SocialPublishCheckPayload(BaseModel):
    platforms: list[str] = Field(..., min_length=1)
    public_video_url: str | None = None


class SocialPublishPayload(BaseModel):
    platforms: list[str] = Field(..., min_length=1)
    caption: str = Field(..., min_length=1, max_length=3000)
    title: str = ""
    public_video_url: str | None = None
    idempotency_key: str | None = Field(default=None, max_length=128)
    confirmed: bool = False


def _validate_public_https_url(url: str | None) -> str | None:
    """Reject non-HTTPS or private/loopback/link-local URLs to prevent SSRF."""
    if not url:
        return None
    clean = url.strip()
    parsed = urllib.parse.urlparse(clean)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("public_video_url must be a valid https:// URL.")
    host = parsed.hostname.lower()
    if host in ("localhost", "ip6-localhost") or host.endswith(".local"):
        raise ValueError("public_video_url cannot target localhost or internal hosts.")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError("public_video_url cannot target private or loopback IP addresses.")
    except ValueError as exc:
        if "cannot target" in str(exc):
            raise
    return clean


def _require_company_id(request: Request) -> int | JSONResponse:
    if request.method in ("POST", "PUT", "DELETE", "PATCH"):
        origin = request.headers.get("origin", "").strip().rstrip("/")
        if origin:
            allowed = {
                str(request.base_url).rstrip("/"),
                *(o.strip().rstrip("/") for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()),
            }
            prod_url = os.getenv("PRODUCTION_URL", "").strip().rstrip("/")
            if prod_url:
                allowed.add(prod_url)
            if origin not in allowed and not origin.startswith(("http://localhost", "http://127.0.0.1")):
                return JSONResponse(
                    {"ok": False, "message": "Cross-origin request rejected."},
                    status_code=403,
                )
    raw = request.session.get("company_id")
    if not raw:
        return JSONResponse(
            {"ok": False, "message": "Authentication required.", "login_url": "/login"},
            status_code=401,
        )
    company_id = int(raw)
    if db.get_company(company_id) is None:
        request.session.clear()
        return JSONResponse(
            {"ok": False, "message": "Authentication required.", "login_url": "/login"},
            status_code=401,
        )
    return company_id


def _serialize_job(job: dict[str, Any], assets: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    job_id = int(job["id"])
    asset_list = []
    for asset in assets or []:
        if asset.get("status") == storage.ASSET_READY:
            asset_list.append(
                {
                    "id": asset["id"],
                    "asset_type": asset["asset_type"],
                    "content_type": asset["content_type"],
                    "size_bytes": asset["size_bytes"],
                    "sha256": asset.get("sha256"),
                    "expires_at": asset.get("expires_at"),
                    "media_url": f"/api/video/jobs/{job_id}/media",
                }
            )
    return {
        "id": job_id,
        "provider": job["provider"],
        "model": job["model"],
        "generation_mode": job["generation_mode"],
        "prompt": job["prompt"],
        "settings": job.get("settings") or {},
        "estimated_cost_usd": job["estimated_cost_usd"],
        "actual_cost_usd": job.get("actual_cost_usd"),
        "cost_approved": bool(job.get("cost_approved")),
        "status": job["status"],
        "cancellation_pending": job["status"] == jobs.STATUS_CANCEL_REQUESTED,
        "attempt_count": job["attempt_count"],
        "max_attempts": job["max_attempts"],
        "error_code": job.get("error_code"),
        "error_message": job.get("error_message"),
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
        "expires_at": job.get("expires_at"),
        "completed_at": job.get("completed_at"),
        "assets": asset_list,
    }


@page_router.get("/video-studio")
def video_studio_page(request: Request):
    raw = request.session.get("company_id")
    if not raw:
        return RedirectResponse("/login", status_code=303)
    company = db.get_company(int(raw))
    if company is None:
        request.session.clear()
        return RedirectResponse("/login", status_code=303)
    connection = db.get_linkedin(company["id"])
    return templates.TemplateResponse(
        request,
        "video_studio.html",
        {
            "title": "Video Studio",
            "company": company,
            "linkedin": connection,
            "linkedin_ready": linkedin.configured(),
            "models": [
                {
                    "id": m.model,
                    "mode": m.mode,
                    "durations": list(m.supported_durations),
                    "default_duration": m.default_duration,
                    "resolutions": list(m.supported_resolutions),
                    "default_resolution": m.default_resolution,
                    "aspect_ratios": list(m.supported_aspect_ratios),
                    "inherits_image_aspect_ratio": m.inherits_image_aspect_ratio,
                }
                for m in (
                    CAPABILITIES[H3_T2V_MODEL],
                    CAPABILITIES[H3_I2V_MODEL],
                    CAPABILITIES[HAILUO02_I2V_MODEL],
                )
            ],
        },
    )


@router.get("/capabilities")
def get_capabilities(request: Request):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    models_payload = []
    for cap in (
        CAPABILITIES[H3_T2V_MODEL],
        CAPABILITIES[H3_I2V_MODEL],
        CAPABILITIES[HAILUO02_I2V_MODEL],
    ):
        models_payload.append(
            {
                "provider": cap.provider,
                "model": cap.model,
                "mode": cap.mode,
                "supported_durations": list(cap.supported_durations),
                "default_duration": cap.default_duration,
                "supported_resolutions": list(cap.supported_resolutions),
                "default_resolution": cap.default_resolution,
                "supported_aspect_ratios": list(cap.supported_aspect_ratios),
                "inherits_image_aspect_ratio": cap.inherits_image_aspect_ratio,
                "supports_end_image": cap.supports_end_image,
                "supports_cancel": cap.supports_cancel,
            }
        )
    return {
        "ok": True,
        "modes": {
            "realistic": {"available": True, "models": models_payload},
            "animated": {
                "available": True,
                "model": "animated/motion-graphics-v1",
                "supported_durations": list(SUPPORTED_ANIMATED_DURATIONS),
                "supported_aspect_ratios": list(SUPPORTED_ANIMATED_ASPECTS),
                "animation_styles": [
                    {"key": k, "label": v} for k, v in ANIMATION_STYLES.items()
                ],
                "visual_themes": [
                    {"key": k, "label": v} for k, v in VISUAL_THEMES.items()
                ],
            },
        },
    }


@router.post("/estimate")
def estimate_video_cost(request: Request, body: EstimateCostPayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    provider = FalVideoProvider()
    try:
        est = provider.estimate_cost(
            body.model,
            resolution=body.resolution,
            duration=body.duration,
            scene_count=body.scene_count,
        )
    except (VideoValidationError, PricingError) as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
    return {"ok": True, "estimate": est.to_dict()}


@router.post("/prompt-suggest")
def suggest_video_prompt(request: Request, body: PromptSuggestPayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    company = db.get_company(company_id)
    if company is None:
        return JSONResponse({"ok": False, "message": "Company not found."}, status_code=404)
    try:
        result = build_video_prompt(
            company,
            brief=body.brief,
            generation_mode=body.generation_mode,
            aspect_ratio=body.aspect_ratio,
            duration=body.duration,
            use_ai=body.use_ai,
            ai_provider=body.ai_provider,
        )
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "message": f"Could not draft prompt: {exc}"}, status_code=400)
    return {"ok": True, **result}


@router.get("/source-images")
def list_source_images(request: Request):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    drafts = jobs.list_source_image_drafts(company_id)
    items = [
        {
            "id": d["id"],
            "angle": d.get("angle") or "",
            "caption": (d.get("caption") or "")[:140],
            "image_format": d.get("image_format") or "square",
            "image_url": f"/media/{d['id']}",
            "created_at": d.get("created_at") or "",
        }
        for d in drafts
    ]
    return {"ok": True, "images": items}


@router.get("/jobs")
def list_jobs(request: Request):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    company_jobs = jobs.list_company_jobs(company_id)
    payload = []
    for job in company_jobs:
        assets = jobs.list_job_assets(int(job["id"]), company_id)
        payload.append(_serialize_job(job, assets))
    return {"ok": True, "jobs": payload}


@router.post("/jobs")
def create_job(request: Request, body: CreateVideoJobPayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    if body.video_mode == "animated":
        company = db.get_company(company_id)
        dur = body.duration if body.duration is not None else 5
        try:
            plan = plan_animated_scenes(
                company,
                prompt=body.prompt,
                animation_style=body.animation_style,
                visual_theme=body.visual_theme,
                duration=dur,
                aspect_ratio=body.aspect_ratio,
            )
        except ValueError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

        anim_settings: dict[str, Any] = {
            "duration": dur,
            "resolution": "720P",
            "aspect_ratio": body.aspect_ratio,
            "video_mode": "animated",
            "animation_style": body.animation_style,
            "visual_theme": body.visual_theme,
            "voiceover_language": body.voiceover_language,
            "voice_gender": body.voice_gender,
            "voice_tone": body.voice_tone,
            "subtitle_language": body.subtitle_language,
            "background_music": body.background_music,
            "scene_count": len(plan.scenes),
        }
        job, estimate, created = jobs.create_video_job(
            company_id=company_id,
            provider="local_animated",
            model="animated/motion-graphics-v1",
            generation_mode="animated",
            prompt=body.prompt,
            settings=anim_settings,
            duration_seconds=dur,
            resolution="720P",
            cost_approved=True,
            max_spend_usd=0.0,
            idempotency_key=body.idempotency_key,
        )
        return JSONResponse(
            {
                "ok": True,
                "created": created,
                "job": _serialize_job(job),
                "cost_estimate": estimate.to_dict(),
                "scene_plan": plan.to_dict(),
            },
            status_code=201 if created else 200,
        )

    if body.provider != "fal":
        return JSONResponse({"ok": False, "message": "Unsupported video provider."}, status_code=400)

    company = db.get_company(company_id)
    scene_report = validate_video_scene(company, scene_prompt=body.prompt)
    if not scene_report.passed:
        return JSONResponse(
            {
                "ok": False,
                "message": "Video prompt failed Saudi cultural validation. Review issues and revalidate before generating.",
                "cultural_validation": scene_report.to_dict(),
            },
            status_code=400,
        )
    if body.generation_mode not in ("text_to_video", "image_to_video"):
        return JSONResponse(
            {"ok": False, "message": "generation_mode must be text_to_video or image_to_video."},
            status_code=400,
        )

    provider = FalVideoProvider()
    try:
        caps = provider.get_capabilities(body.model)
    except VideoValidationError as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

    if caps.mode != body.generation_mode:
        return JSONResponse(
            {
                "ok": False,
                "message": f"Model '{body.model}' supports '{caps.mode}', not '{body.generation_mode}'.",
            },
            status_code=400,
        )

    duration = body.duration if body.duration is not None else caps.default_duration
    resolution = body.resolution or caps.default_resolution
    if duration not in caps.supported_durations:
        return JSONResponse(
            {"ok": False, "message": f"Unsupported duration {duration}s for {body.model}."},
            status_code=400,
        )

    if body.generation_mode == "text_to_video":
        if body.aspect_ratio not in caps.supported_aspect_ratios:
            return JSONResponse(
                {"ok": False, "message": f"Unsupported aspect_ratio '{body.aspect_ratio}'."},
                status_code=400,
            )
    else:
        if not body.source_draft_id:
            return JSONResponse(
                {"ok": False, "message": "source_draft_id is required for image_to_video."},
                status_code=400,
            )
        draft = db.get_draft(body.source_draft_id, company_id)
        if draft is None:
            return JSONResponse(
                {"ok": False, "message": "Source image draft not found."},
                status_code=404,
            )

    settings: dict[str, Any] = {
        "duration": duration,
        "resolution": resolution,
        "prompt_enhance": body.prompt_enhance,
        "video_mode": body.video_mode,
        "visual_style": body.visual_style,
        "voiceover_language": body.voiceover_language,
        "voice_gender": body.voice_gender,
        "voice_tone": body.voice_tone,
        "subtitle_language": body.subtitle_language,
        "background_music": body.background_music,
    }
    if body.generation_mode == "text_to_video":
        settings["aspect_ratio"] = body.aspect_ratio
    else:
        settings["source_draft_id"] = body.source_draft_id
        if body.end_image_url:
            settings["end_image_url"] = body.end_image_url
    if body.seed is not None:
        settings["seed"] = body.seed

    try:
        job, estimate, created = jobs.create_video_job(
            company_id=company_id,
            provider=body.provider,
            model=body.model,
            generation_mode=body.generation_mode,
            prompt=body.prompt,
            settings=settings,
            duration_seconds=duration,
            resolution=resolution,
            cost_approved=body.cost_approved,
            max_spend_usd=body.max_spend_usd,
            idempotency_key=body.idempotency_key,
        )
    except (SpendApprovalError, SpendLimitExceededError, PricingError) as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

    return JSONResponse(
        {
            "ok": True,
            "created": created,
            "job": _serialize_job(job),
            "cost_estimate": estimate.to_dict(),
        },
        status_code=201 if created else 200,
    )


@router.get("/jobs/{job_id}")
def get_job_details(request: Request, job_id: int):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    job = jobs.get_job_for_company(job_id, company_id)
    if job is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)
    assets = jobs.list_job_assets(job_id, company_id)
    return {"ok": True, "job": _serialize_job(job, assets)}


@router.get("/jobs/{job_id}/status")
def get_job_status(request: Request, job_id: int):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    job = jobs.get_job_for_company(job_id, company_id)
    if job is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)
    return {
        "ok": True,
        "id": job["id"],
        "status": job["status"],
        "cancellation_pending": job["status"] == jobs.STATUS_CANCEL_REQUESTED,
        "attempt_count": job["attempt_count"],
        "error_code": job.get("error_code"),
        "error_message": job.get("error_message"),
        "expires_at": job.get("expires_at"),
        "updated_at": job["updated_at"],
    }


@router.post("/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: int):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    updated = jobs.request_cancel(job_id, company_id)
    if updated is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)
    return {"ok": True, "job": _serialize_job(updated)}


@router.get("/jobs/{job_id}/media")
def get_job_media(request: Request, job_id: int, download: int = 0):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    job = jobs.get_job_for_company(job_id, company_id)
    if job is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)
    if job["status"] == jobs.STATUS_EXPIRED:
        return JSONResponse({"ok": False, "message": "Video has expired."}, status_code=410)
    if job["status"] != jobs.STATUS_COMPLETED:
        return JSONResponse({"ok": False, "message": "Video is not ready yet."}, status_code=409)

    assets = [
        a
        for a in jobs.list_job_assets(job_id, company_id)
        if a["asset_type"] == "video" and a["status"] == storage.ASSET_READY
    ]
    if not assets:
        return JSONResponse({"ok": False, "message": "Video file is no longer available."}, status_code=404)

    asset = assets[0]
    path = storage.get_video_storage().resolve_existing(asset["storage_key"])
    if path is None:
        return JSONResponse({"ok": False, "message": "Video file is missing."}, status_code=404)

    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="postroom-video-{job_id}.mp4"'
    return FileResponse(path, media_type=asset["content_type"], headers=headers)


@router.get("/voices")
def list_available_voices(request: Request, language: str = "all"):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    return {
        "ok": True,
        "voices": [v.to_dict() for v in list_voices(language)],
        "subtitle_positions": ["bottom", "top", "center"],
        "subtitle_languages": ["none", "en", "ar", "both"],
    }


@router.post("/jobs/{job_id}/voiceover")
def generate_job_voiceover(request: Request, job_id: int, body: VoiceoverGeneratePayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    job = jobs.get_job_for_company(job_id, company_id)
    if job is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)

    try:
        voice = resolve_voice(
            language=body.language,
            gender=body.gender,
            tone=body.tone,
            voice_id=body.voice_id,
        )
        script_text = body.script.strip()
        dialect_meta = None
        if voice.language == "ar":
            dialect_meta = adapt_arabic_script_for_saudi(script_text, dialect=body.arabic_dialect)
            script_text = dialect_meta["text"]

        vstorage = storage.get_video_storage()
        storage_key, dest_path = vstorage.asset_path(job_id, "voiceover.wav")
        tts = get_voiceover_provider(body.provider)
        duration_sec, sample_rate = tts.synthesize(script_text, voice, dest_path)
        size_bytes = dest_path.stat().st_size
        import hashlib

        sha256 = hashlib.sha256(dest_path.read_bytes()).hexdigest()
        asset = jobs.create_video_asset(
            job_id=job_id,
            company_id=company_id,
            asset_type="voiceover",
            storage_key=storage_key,
            content_type="audio/wav",
            size_bytes=size_bytes,
            sha256=sha256,
        )
    except VoiceoverError as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

    return {
        "ok": True,
        "voice": voice.to_dict(),
        "dialect_note": dialect_meta,
        "duration_seconds": duration_sec,
        "sample_rate": sample_rate,
        "audio_url": f"/api/video/jobs/{job_id}/audio",
        "asset_id": asset["id"],
    }


@router.get("/jobs/{job_id}/audio")
def get_job_audio(request: Request, job_id: int):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    job = jobs.get_job_for_company(job_id, company_id)
    if job is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)
    assets = [
        a
        for a in jobs.list_job_assets(job_id, company_id)
        if a["asset_type"] == "voiceover" and a["status"] == storage.ASSET_READY
    ]
    if not assets:
        return JSONResponse({"ok": False, "message": "Voiceover audio not found."}, status_code=404)
    path = storage.get_video_storage().resolve_existing(assets[0]["storage_key"])
    if path is None:
        return JSONResponse({"ok": False, "message": "Voiceover audio file is missing."}, status_code=404)
    return FileResponse(path, media_type="audio/wav")


@router.post("/jobs/{job_id}/subtitles")
def generate_job_subtitles(request: Request, job_id: int, body: SubtitlesGeneratePayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    job = jobs.get_job_for_company(job_id, company_id)
    if job is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)

    settings = job.get("settings") or {}
    audio_assets = [
        a
        for a in jobs.list_job_assets(job_id, company_id)
        if a["asset_type"] == "voiceover" and a["status"] == storage.ASSET_READY
    ]
    audio_path = (
        storage.get_video_storage().resolve_existing(audio_assets[0]["storage_key"])
        if audio_assets
        else None
    )
    audio_lang = str(settings.get("voiceover_language") or "none")
    target_dur = float(settings.get("duration") or 5.0)
    if audio_path is not None:
        try:
            import wave

            with wave.open(str(audio_path), "rb") as wf:
                if wf.getframerate() > 0:
                    target_dur = round(wf.getnframes() / float(wf.getframerate()), 3)
        except Exception:  # noqa: BLE001
            pass

    script_en = body.script_en.strip()
    script_ar = body.script_ar.strip()
    try:
        if body.auto_translate:
            if body.subtitle_language in ("ar", "both") and not script_ar and script_en:
                script_ar = translate_script(
                    script_en,
                    source_lang="en",
                    target_lang="ar",
                    provider=body.translation_provider,
                )
            elif body.subtitle_language in ("en", "both") and not script_en and script_ar:
                script_en = translate_script(
                    script_ar,
                    source_lang="ar",
                    target_lang="en",
                    provider=body.translation_provider,
                )

        style = SubtitleStyle(
            font_name=body.font_name,
            font_size=max(12, min(48, int(body.font_size))),
            position=body.position if body.position in ("bottom", "top", "center") else "bottom",
            background_opacity=max(0.0, min(1.0, float(body.background_opacity))),
        )
        res = build_subtitles(
            subtitle_language=body.subtitle_language,
            script_en=script_en,
            script_ar=script_ar,
            audio_path=audio_path,
            audio_language=audio_lang,
            duration_seconds=target_dur,
            style=style,
            use_whisper=body.use_whisper,
        )
    except (SubtitleError, Exception) as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

    vstorage = storage.get_video_storage()
    if res["srt"]:
        srt_key, _ = vstorage.asset_path(job_id, "subtitles.srt")
        srt_path = vstorage.put_bytes(srt_key, res["srt"].encode("utf-8"))
        import hashlib

        jobs.create_video_asset(
            job_id=job_id,
            company_id=company_id,
            asset_type="subtitles_srt",
            storage_key=srt_key,
            content_type="application/x-subrip",
            size_bytes=srt_path.stat().st_size,
            sha256=hashlib.sha256(res["srt"].encode("utf-8")).hexdigest(),
        )
    if res["ass"]:
        ass_key, _ = vstorage.asset_path(job_id, "subtitles.ass")
        ass_path = vstorage.put_bytes(ass_key, res["ass"].encode("utf-8"))
        import hashlib

        jobs.create_video_asset(
            job_id=job_id,
            company_id=company_id,
            asset_type="subtitles_ass",
            storage_key=ass_key,
            content_type="text/plain",
            size_bytes=ass_path.stat().st_size,
            sha256=hashlib.sha256(res["ass"].encode("utf-8")).hexdigest(),
        )

    return {"ok": True, **res}


@router.post("/validate-cultural")
def validate_cultural_precheck(request: Request, body: CulturalValidatePayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    company = db.get_company(company_id)
    if company is None:
        return JSONResponse({"ok": False, "message": "Company not found."}, status_code=404)
    result = validate_video_content(
        company,
        scene_prompt=body.scene_prompt,
        script_en=body.script_en,
        script_ar=body.script_ar,
        dialect=body.dialect,
    )
    return {"ok": True, **result}


@router.post("/jobs/{job_id}/validate-cultural")
def validate_job_cultural(request: Request, job_id: int, body: CulturalValidatePayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    job = jobs.get_job_for_company(job_id, company_id)
    if job is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)

    company = db.get_company(company_id)
    prompt_to_check = body.scene_prompt.strip() or job["prompt"]
    result = validate_video_content(
        company,
        scene_prompt=prompt_to_check,
        script_en=body.script_en,
        script_ar=body.script_ar,
        dialect=body.dialect,
    )

    # Never mutate approved/stored job prompt unless explicitly authorized and passed.
    applied = False
    if body.apply_corrections and body.scene_prompt.strip() and result["scene_report"]["passed"]:
        if job["status"] == jobs.STATUS_QUEUED:
            with db.session() as conn:
                conn.execute(
                    "UPDATE video_jobs SET prompt = ?, updated_at = ? WHERE id = ? AND company_id = ?",
                    (prompt_to_check[:2000], jobs._now_iso(), job_id, company_id),
                )
            applied = True

    return {"ok": True, "applied_to_queued_job": applied, **result}


@router.get("/composer/status")
def composer_status(request: Request):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    try:
        ff, fp = check_ffmpeg_available()
        return {"ok": True, "ffmpeg_available": True, "ffmpeg": Path(ff).name, "ffprobe": Path(fp).name}
    except ComposerMissingDependencyError as exc:
        return {"ok": True, "ffmpeg_available": False, "message": str(exc)}


@router.post("/jobs/{job_id}/compose")
def compose_job_media(request: Request, job_id: int, body: ComposeJobPayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    job = jobs.get_job_for_company(job_id, company_id)
    if job is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)
    if job["status"] != jobs.STATUS_COMPLETED:
        return JSONResponse(
            {"ok": False, "message": "Source video must be COMPLETED before composition."},
            status_code=409,
        )

    vstorage = storage.get_video_storage()
    assets = jobs.list_job_assets(job_id, company_id)

    def _find_ready(asset_type: str) -> Path | None:
        for a in assets:
            if a["asset_type"] == asset_type and a["status"] == storage.ASSET_READY:
                p = vstorage.resolve_existing(a["storage_key"])
                if p is not None:
                    return p
        return None

    video_path = _find_ready("video")
    if video_path is None:
        return JSONResponse({"ok": False, "message": "Source MP4 asset is missing or expired."}, status_code=404)

    vo_path = _find_ready("voiceover") if body.use_voiceover else None
    sub_path = (_find_ready("subtitles_ass") or _find_ready("subtitles_srt")) if body.use_subtitles else None

    music_path: Path | None = None
    if body.music_track and body.music_track != "none":
        music_dir = (Path(__file__).resolve().parent.parent / "assets" / "music").resolve()
        safe_name = Path(body.music_track).name
        candidate = (music_dir / safe_name).resolve()
        if not candidate.is_relative_to(music_dir) or not candidate.is_file():
            return JSONResponse({"ok": False, "message": "Selected background music track was not found."}, status_code=400)
        music_path = candidate

    out_key, out_path = vstorage.asset_path(job_id, "composed.mp4")

    def _is_cancelled() -> bool:
        cur = jobs.get_job(job_id)
        return bool(cur and cur["status"] in (jobs.STATUS_CANCEL_REQUESTED, jobs.STATUS_CANCELLED))

    try:
        result = compose_video(
            video_path=video_path,
            output_path=out_path,
            voiceover_path=vo_path,
            music_path=music_path,
            subtitle_path=sub_path,
            options=ComposeOptions(
                aspect_ratio=body.aspect_ratio,
                music_volume=max(0.0, min(1.0, float(body.music_volume))),
                duck_music=body.duck_music,
                fade_seconds=max(0.0, min(2.0, float(body.fade_seconds))),
                burn_subtitles=body.use_subtitles and sub_path is not None,
            ),
            cancel_check=_is_cancelled,
        )
    except ComposerMissingDependencyError as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=503)
    except CompositionCancelledError as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=409)
    except ComposerError as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

    import hashlib

    sha256 = hashlib.sha256(result.output_path.read_bytes()).hexdigest()
    composed_asset = jobs.create_video_asset(
        job_id=job_id,
        company_id=company_id,
        asset_type="composed_video",
        storage_key=out_key,
        content_type="video/mp4",
        size_bytes=result.probe.size_bytes,
        sha256=sha256,
    )
    return {
        "ok": True,
        "asset_id": composed_asset["id"],
        "media_url": f"/api/video/jobs/{job_id}/composed",
        "probe": result.probe.to_dict(),
        "used_voiceover": result.used_voiceover,
        "used_music": result.used_music,
        "used_subtitles": result.used_subtitles,
        "used_ducking": result.used_ducking,
    }


@router.get("/jobs/{job_id}/composed")
def get_composed_media(request: Request, job_id: int, download: int = 0):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    job = jobs.get_job_for_company(job_id, company_id)
    if job is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)
    assets = [
        a
        for a in jobs.list_job_assets(job_id, company_id)
        if a["asset_type"] == "composed_video" and a["status"] == storage.ASSET_READY
    ]
    if not assets:
        return JSONResponse({"ok": False, "message": "Composed video not found."}, status_code=404)
    path = storage.get_video_storage().resolve_existing(assets[0]["storage_key"])
    if path is None:
        return JSONResponse({"ok": False, "message": "Composed video file is missing."}, status_code=404)
    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="postroom-composed-{job_id}.mp4"'
    return FileResponse(path, media_type="video/mp4", headers=headers)


@router.get("/social/platforms")
def get_social_platforms(request: Request):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    return {"ok": True, "platforms": list_company_platforms(company_id)}


@router.post("/social/connections")
def upsert_social_connection(request: Request, body: SocialConnectionPayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    try:
        conn = save_social_connection(
            company_id=company_id,
            platform=body.platform,
            account_id=body.account_id,
            account_name=body.account_name,
            access_token=body.access_token,
            refresh_token=body.refresh_token,
            scopes=body.scopes,
        )
    except SocialPublishingError as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
    return {"ok": True, "connection": conn}


@router.post("/jobs/{job_id}/publish-check")
def publish_compatibility_check(request: Request, job_id: int, body: SocialPublishCheckPayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    try:
        clean_public_url = _validate_public_https_url(body.public_video_url)
        res = check_publish_compatibility(
            company_id=company_id,
            job_id=job_id,
            platforms=body.platforms,
            public_video_url=clean_public_url,
        )
    except (SocialPublishingError, ValueError) as exc:
        code = 404 if getattr(exc, "code", "") == "not_found" else 400
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=code)
    return {"ok": True, **res}


@router.post("/jobs/{job_id}/publish")
def publish_video_job(request: Request, job_id: int, body: SocialPublishPayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    if not body.confirmed:
        return JSONResponse(
            {"ok": False, "message": "Explicit publishing confirmation is required."},
            status_code=400,
        )
    try:
        clean_public_url = _validate_public_https_url(body.public_video_url)
        results = publish_video_to_platforms(
            company_id=company_id,
            job_id=job_id,
            platforms=body.platforms,
            caption=body.caption,
            title=body.title,
            public_video_url=clean_public_url,
            idempotency_key=body.idempotency_key,
        )
    except (SocialPublishingError, ValueError) as exc:
        code = 404 if getattr(exc, "code", "") == "not_found" else 400
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=code)
    return {"ok": True, "results": results}


@router.get("/jobs/{job_id}/publications")
def get_job_publications(request: Request, job_id: int):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    job = jobs.get_job_for_company(job_id, company_id)
    if job is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)
    return {"ok": True, "publications": list_job_publications(job_id, company_id)}
