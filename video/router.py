"""FastAPI router for persistent video generation jobs and temporary media access."""

from __future__ import annotations

import ipaddress
import logging
import os
import urllib.parse
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

import db
from video import jobs, storage
from video.animated.planner import (
    ANIMATION_STYLES,
    CARTOON_CHARACTER_STYLE,
    CARTOON_CHARACTERS,
    CHARACTER_3D_STYLE,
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
from video.intelligence import (
    build_ai_video_plan,
    recommend_duration,
)
from video.pricing import (
    CompanyQuotaError,
    PricingError,
    SpendApprovalError,
    SpendLimitExceededError,
    estimate_cost,
    multi_scene_layout,
)
from video.prompt_helper import build_video_prompt
from video.providers.base import VideoValidationError
from video.providers.fal_provider import (
    CAPABILITIES,
    H3_I2V_MODEL,
    H3_LIPSYNC_MODEL,
    H3_T2V_MODEL,
    HAILUO02_I2V_MODEL,
    KLING_AVATAR_MODEL,
    KLING_AVATAR_PRO_MODEL,
    LTX_T2V_MODEL,
)
from video.providers.stock_provider import STOCK_MODEL_ID, STOCK_PROVIDER, stock_configured
from video.providers.openai_video_provider import OPENAI_VIDEO_MODEL_ID, openai_video_configured
from video.providers.test_mode_provider import make_fal_provider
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
    check_voiceover_runtime,
    get_voiceover_provider,
    list_voices,
    resolve_voice,
)

from video import platforms as content_platforms
from video import reel


def _platform_error(exc: Exception) -> JSONResponse:
    return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)


page_router = APIRouter(tags=["video-studio-pages"])
router = APIRouter(prefix="/api/video", tags=["video"])
logger = logging.getLogger("postroom.video.router")


class CreateVideoJobPayload(BaseModel):
    provider: str = "fal"
    video_mode: str = "realistic"  # "realistic" | "animated"
    model: str
    generation_mode: str  # "text_to_video" | "image_to_video" | "talking_avatar"
    prompt: str = Field(default="", max_length=2000)
    duration: int | None = Field(default=None, ge=1, le=120)
    resolution: str | None = None
    aspect_ratio: str = "16:9"
    source_draft_id: int | None = None
    end_image_url: str | None = None
    prompt_enhance: bool = False
    seed: int | None = None
    hybrid_extend: bool = False
    multi_scene: bool = False
    # Ignored for multi-scene videos: the server derives the scene count from the requested length
    # (video.pricing.multi_scene_layout) so the approved estimate always matches what is ordered.
    scene_count: int = Field(default=1, ge=1, le=12)
    visual_style: str = "corporate"
    animation_style: str = "brand_intro"
    # Presenter for animation_style "cartoon_character": "auto" (match the voice) | "male" | "female".
    cartoon_character: str = "auto"
    visual_theme: str = "executive_navy"
    voiceover_language: str = "en"  # "none" | "en" | "ar"
    # "auto" picks ElevenLabs via fal.ai -> OpenAI TTS -> local Audar. The old default "audar" ran a
    # local LLM-based TTS on CPU, which could take minutes per clip.
    voiceover_provider: str = "auto"
    voiceover_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    # "auto" = decided per video by video/voice_casting.py: from the presenter (talking avatar) or from
    # the content/industry/platform (no presenter). Explicit values are always respected.
    voice_gender: str = "auto"  # "auto" | "male" | "female"
    voice_tone: str = "auto"  # personality: auto | authoritative | professional | warm | friendly | energetic | calm | premium | inspiring
    presenter_age: str = "auto"  # "auto" | "young" | "middle" | "senior" — drives presenter look AND voice
    subtitle_language: str = "none"  # "none" | "en" | "ar" | "both"
    subtitle_font_name: str = "Tahoma"
    subtitle_font_size: int = 20
    subtitle_text_color: str = "#FFFFFF"
    subtitle_position: str = "bottom"
    subtitle_background_opacity: float = 0.6
    background_music: str = "none"
    music_volume: float = Field(default=0.20, ge=0.0, le=1.0)
    voiceover_volume: float = 1.0
    duck_music: bool = True
    cost_approved: bool = False
    max_spend_usd: float | None = None
    idempotency_key: str | None = Field(default=None, max_length=128)
    target_platform: str = "facebook_page"
    auto_compose: bool = False
    duration_mode: str = "manual"  # "manual" | "auto"


class PlanVideoPayload(BaseModel):
    prompt: str = Field(default="", max_length=2000)
    target_platform: str = "facebook_page"
    video_mode: str = "animated"
    duration: int | None = Field(default=None, ge=1, le=120)
    aspect_ratio: str | None = None
    animation_style: str = "brand_intro"
    language: str = "en"
    model: str | None = None


class EstimateCostPayload(BaseModel):
    model: str
    duration: int = Field(ge=1, le=120)
    resolution: str | None = None
    scene_count: int = Field(default=1, ge=1, le=12)
    # Realistic multi-scene video: `duration` is the full requested length; the server works out the
    # scenes + end card exactly as job creation will (scene_count is then ignored).
    multi_scene: bool = False


class PromptSuggestPayload(BaseModel):
    brief: str = ""
    generation_mode: str = "text_to_video"
    aspect_ratio: str = "16:9"
    duration: int = Field(default=5, ge=1, le=120)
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
    text_color: str = "#FFFFFF"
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
    music_volume: float = Field(default=0.20, ge=0.0, le=1.0)
    voiceover_volume: float = 1.0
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
            from urllib.parse import urlparse

            try:
                parsed_origin = urlparse(origin)
                is_local_origin = parsed_origin.scheme in ("http", "https") and (
                    parsed_origin.hostname in ("localhost", "127.0.0.1")
                )
            except ValueError:
                is_local_origin = False
            # Same host as the request (scheme-insensitive, so a TLS-terminating proxy works), as main.py's
            # CSRF middleware does. Exact hostname match: startswith() would accept localhost.attacker.com.
            host_header = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").strip().lower()
            try:
                same_host = bool(host_header) and urlparse(origin).netloc.lower() == host_header
            except ValueError:
                same_host = False
            if origin not in allowed and not is_local_origin and not same_host:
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
        "voice_cast": _read_voice_cast(job_id),
    }


def _read_voice_cast(job_id: int) -> dict[str, Any] | None:
    """The voice the caster picked for this job (name, gender, age, personality, why), if decided yet."""
    import json as _json

    try:
        # _safe_path (not job_dir) so listing jobs never creates empty folders.
        path = storage.get_video_storage()._safe_path(f"job-{int(job_id)}") / "voice_cast.json"
        if not path.is_file():
            return None
        data = _json.loads(path.read_text(encoding="utf-8"))
        return {
            k: data.get(k) for k in ("voice", "gender", "age_group", "personality", "source", "reasons")
        }
    except Exception:  # noqa: BLE001
        return None


def _all_fal_model_caps():
    return (
        CAPABILITIES[H3_T2V_MODEL],
        CAPABILITIES[H3_I2V_MODEL],
        CAPABILITIES[HAILUO02_I2V_MODEL],
        CAPABILITIES[KLING_AVATAR_MODEL],
        CAPABILITIES[KLING_AVATAR_PRO_MODEL],
        CAPABILITIES[H3_LIPSYNC_MODEL],
        CAPABILITIES[LTX_T2V_MODEL],
    )


def list_model_options() -> list[dict[str, Any]]:
    """Return UI model metadata for realistic video models."""
    return [
        {
            "id": m.model,
            "mode": m.mode,
            "generation_mode": m.mode,
            "durations": list(m.supported_durations),
            "default_duration": m.default_duration,
            "resolutions": list(m.supported_resolutions),
            "supported_resolutions": list(m.supported_resolutions),
            "default_resolution": m.default_resolution,
            "aspect_ratios": list(m.supported_aspect_ratios),
            "inherits_image_aspect_ratio": m.inherits_image_aspect_ratio,
        }
        for m in _all_fal_model_caps()
    ]


@page_router.get("/video-studio")
def video_studio_page(request: Request):
    raw = request.session.get("company_id")
    if not raw:
        return RedirectResponse("/login", status_code=303)
    company = db.get_company(int(raw))
    if company is None:
        request.session.clear()
        return RedirectResponse("/login", status_code=303)
    # Legacy URL: video creation lives in the unified /create workspace.
    return RedirectResponse("/create?platform=facebook_page", status_code=303)


@router.get("/capabilities")
def get_capabilities(request: Request):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    models_payload = []
    for cap in _all_fal_model_caps():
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
    from video.providers.test_mode_provider import test_mode_enabled
    from video.voiceover import free_mode

    free = free_mode()
    test_mode = test_mode_enabled()
    # Free mode: every style is made by the free video engine, so paid providers are never offered.
    fal_ok = not free and (test_mode or bool(os.getenv("FAL_KEY", "").strip()))
    openai_vid_ok = not free and openai_video_configured()
    stock_ok = stock_configured()
    realistic_ok = free or fal_ok or stock_ok
    local_tts_ok, local_tts_reason = check_voiceover_runtime()
    music_dir = Path(__file__).resolve().parent.parent / "assets" / "music"
    music_tracks = []
    if music_dir.is_dir():
        for p in sorted(music_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".m4a", ".aac"):
                music_tracks.append({"filename": p.name, "label": p.stem.replace("_", " ").title()})
    try:
        from video.worker import worker_online as _worker_online

        worker_is_online = _worker_online()
    except Exception:  # noqa: BLE001
        worker_is_online = False
    return {
        "ok": True,
        "worker_online": worker_is_online,
        # Free test mode: fal.ai is replaced by locally rendered sample footage; nothing is charged.
        "test_mode": test_mode,
        # Free mode (VIDEO_FREE_MODE=1): realistic, presenter and animated videos all cost $0.
        "free_mode": free,
        "modes": {
            "realistic": {
                "available": True,
                "configured": realistic_ok,
                "fal_configured": fal_ok,
                "openai_video_configured": openai_vid_ok,
                "stock_configured": stock_ok,
                "provider": FREE_ENGINE_PROVIDER if free else (
                    "fal" if fal_ok else ("openai_video" if openai_vid_ok else STOCK_PROVIDER)),
                "models": [] if free else models_payload,
            },
            "presenter": {"available": free or fal_ok, "free": free},
            "animated": {
                "available": True,
                "configured": True,
                "model": FREE_ENGINE_MODEL if free else "animated/motion-graphics-v1",
                "supported_durations": list(SUPPORTED_ANIMATED_DURATIONS),
                "supported_aspect_ratios": list(SUPPORTED_ANIMATED_ASPECTS),
                "animation_styles": [
                    {"key": k, "label": v} for k, v in (FREE_ANIMATION_STYLES if free else ANIMATION_STYLES).items()
                ],
                # Cartoon presenter style: an anime-style Saudi character with lip sync, gestures and a moving
                # illustrated office, rendered locally at no cost (voiceover provider costs are unchanged).
                "cartoon_character_style": CARTOON_CHARACTER_STYLE,
                "cartoon_characters": [
                    {"key": k, "label": v} for k, v in CARTOON_CHARACTERS.items()
                ],
                # Realistic 3D presenter: character pack + sets are generated once (paid images), then every
                # video is rendered locally; see POST /api/video/character-estimate for the exact cost.
                "character_3d_style": CHARACTER_3D_STYLE,
                "visual_themes": [
                    {"key": k, "label": v} for k, v in VISUAL_THEMES.items()
                ],
            },
        },
        "tts_providers": {
            "local_tts": {
                "available": local_tts_ok,
                "configured": local_tts_ok,
                "reason": local_tts_reason,
                "languages": ["en", "ar"],
            },
        },
        "music": {
            "available": bool(music_tracks),
            "tracks": music_tracks,
            "reason": None if music_tracks else "No audio preset files found in assets/music/.",
        },
    }


@router.post("/estimate")
def estimate_video_cost(request: Request, body: EstimateCostPayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    from video.voiceover import free_mode

    if free_mode():
        # Every video is made by the free engine in free mode: nothing is ever charged.
        est = estimate_cost(FREE_ENGINE_MODEL, resolution="720P", duration_seconds=float(max(1, body.duration)))
        return {"ok": True, "estimate": est.to_dict(), "broll_clips": 0, "free_mode": True}

    if body.model == OPENAI_VIDEO_MODEL_ID:
        if not 5 <= body.duration <= 60:
            return JSONResponse({"ok": False, "message": "Duration must be between 5 and 60 seconds."}, status_code=400)
        try:
            est = estimate_cost(body.model, resolution="720P", duration_seconds=float(body.duration))
        except PricingError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        return {"ok": True, "estimate": est.to_dict(), "broll_clips": 0}

    provider = make_fal_provider()
    try:
        caps = provider.get_capabilities(body.model)
        if body.multi_scene and caps.mode == "text_to_video":
            layout = multi_scene_layout(body.duration, caps.supported_durations)
            est = estimate_cost(
                body.model,
                resolution=_normalize_estimate_resolution(caps, body.resolution),
                duration_seconds=float(layout.clip_seconds),
                scene_count=layout.scene_count,
            )
            return {
                "ok": True,
                "estimate": est.to_dict(),
                "broll_clips": 0,
                "layout": layout.to_dict(),
                "daily_budget": jobs.company_daily_budget(company_id),
            }
        if _is_reel_avatar(body.model):
            if not 5 <= body.duration <= REEL_MAX_SECONDS:
                raise VideoValidationError(f"Presenter videos can be 5 to {REEL_MAX_SECONDS} seconds long.")
        elif body.duration not in caps.supported_durations:
            raise VideoValidationError(
                f"Unsupported duration {body.duration}s for {body.model}. Allowed: {caps.supported_durations}"
            )
        extra, note = _presenter_reel_extra(body.model, body.duration, body.resolution)
        est = estimate_cost(
            body.model,
            resolution=_normalize_estimate_resolution(caps, body.resolution),
            duration_seconds=float(body.duration),
            scene_count=body.scene_count,
            extra_usd=extra,
            extra_note=note,
        )
    except (VideoValidationError, PricingError) as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
    return {
        "ok": True,
        "estimate": est.to_dict(),
        "broll_clips": reel.broll_count_for(body.duration) if extra else 0,
        "daily_budget": jobs.company_daily_budget(company_id),
    }


REEL_MAX_SECONDS = 60

# The free video engine (video_engine): script + voice on free tiers, everything rendered on this server.
FREE_ENGINE_PROVIDER = "free_engine"
FREE_ENGINE_MODEL = "free/scene-video-v1"
# Animated styles offered in free mode: both are a talking, gesturing character over moving sets.
FREE_ANIMATION_STYLES: dict[str, str] = {
    "anim_2d": "2D animated character",
    "anim_3d": "3D animated character",
}


def free_engine_style(video_mode: str, generation_mode: str, animation_style: str) -> str:
    """Which free-engine style ("realistic" | "2d" | "3d") a Create-page request maps to.

    Talking presenter -> 3D character presenter. Animated -> 3D for the 3D choices, otherwise 2D (the old
    motion-graphics styles had no character, so they now get the 2D character). Everything else -> realistic."""
    if generation_mode == "talking_avatar":
        return "3d"
    if video_mode == "animated" or generation_mode == "animated":
        return "3d" if animation_style in ("anim_3d", CHARACTER_3D_STYLE) else "2d"
    return "realistic"


def _free_character(cartoon_character: str, voice_gender: str) -> str:
    if cartoon_character in ("male", "female"):
        return cartoon_character
    return voice_gender if voice_gender in ("male", "female") else "male"


class CharacterEstimatePayload(BaseModel):
    character: str = "auto"  # auto | male | female
    presenter_age: str = "auto"  # auto | young | middle | senior
    voice_gender: str = "auto"
    aspect_ratio: str = "9:16"


# Script writing (one small LLM call) + TTS for up to a minute of narration, rounded up.
CHARACTER_3D_PER_VIDEO_USD = 0.02


def resolve_character_pack(character: str, presenter_age: str, voice_gender: str = "auto") -> tuple[str, str, str]:
    """(gender, age_group, pack key) for a 3D presenter request.

    An explicit gender/age is respected. "auto" age prefers a character that already exists for that gender
    (no image cost), so a client is never charged for a new character it did not ask for.
    """
    from video.animated.character_pack import missing_raw_images, pack_key

    g = character if character in ("male", "female") else (voice_gender if voice_gender in ("male", "female") else "male")
    if presenter_age in ("young", "middle", "senior"):
        a = presenter_age
    else:
        preferred = ("middle", "young", "senior") if g == "male" else ("young", "middle", "senior")
        a = next((age for age in preferred if not missing_raw_images(pack_key(g, age))), preferred[0])
    return g, a, pack_key(g, a)


def character_3d_costs(company_id: int, character: str, presenter_age: str, voice_gender: str, aspect_ratio: str) -> dict[str, Any]:
    from video.animated.backdrops import estimate_backdrop_cost
    from video.animated.character_pack import estimate_pack_cost

    from video.voiceover import free_mode

    g, a, key = resolve_character_pack(character, presenter_age, voice_gender)
    pack_usd = estimate_pack_cost(key)
    sets_usd = estimate_backdrop_cost(company_id, aspect_ratio)
    one_time = round(pack_usd + sets_usd, 3)
    free = free_mode()
    per_video = 0.0 if free else CHARACTER_3D_PER_VIDEO_USD
    return {
        "gender": g,
        "age_group": a,
        "pack": key,
        "pack_ready": pack_usd == 0,
        "sets_ready": sets_usd == 0,
        "one_time_usd": one_time,
        "per_video_usd": per_video,
        "total_usd": round(one_time + per_video, 3),
        "free_mode": free,
        "note": (
            ("Free mode: script and voice use the Gemini free tier, everything else renders locally. Cost: $0."
             if free else "Character and sets already exist: only the script and voice are paid (about 2 cents).")
            if one_time == 0
            else "One-time images for "
            + " and ".join(x for x, need in (("this presenter", pack_usd > 0), ("your brand's 3D sets", sets_usd > 0)) if need)
            + "; later videos reuse them."
        ),
    }


@router.post("/character-estimate")
def estimate_character_3d(request: Request, body: CharacterEstimatePayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    if body.aspect_ratio not in SUPPORTED_ANIMATED_ASPECTS:
        return JSONResponse({"ok": False, "message": f"Unsupported aspect ratio '{body.aspect_ratio}'."}, status_code=400)
    if body.character not in CARTOON_CHARACTERS:
        return JSONResponse({"ok": False, "message": f"Unsupported character '{body.character}'."}, status_code=400)
    return {"ok": True, **character_3d_costs(company_id, body.character, body.presenter_age, body.voice_gender, body.aspect_ratio)}


def _is_reel_avatar(model: str) -> bool:
    """Talking presenters are rendered by the reel editor, which covers any length (parallel chunks)."""
    from video.providers.fal_provider import TALKING_AVATAR_MODELS

    return model in TALKING_AVATAR_MODELS and reel.reel_enabled()


def _normalize_estimate_resolution(caps: Any, resolution: str | None) -> str:
    wanted = (resolution or caps.default_resolution).strip().upper()
    return next((r for r in caps.supported_resolutions if r.upper() == wanted), caps.default_resolution)


def _presenter_reel_broll(
    model: str, duration: float, resolution: str | None
) -> tuple[float, str | None, str | None, str | None]:
    """B-roll cutaways ordered by a talking-presenter reel, so the approved estimate covers them.

    Picks the sharpest B-roll tier that keeps the whole reel inside VIDEO_MAX_SPEND_USD.
    Returns (extra_cost, note, broll_model, broll_resolution).
    """
    from video.pricing import default_max_spend_usd
    from video.providers.fal_provider import TALKING_AVATAR_MODELS

    if model not in TALKING_AVATAR_MODELS or not reel.reel_enabled() or reel.broll_count_for(duration) <= 0:
        return 0.0, None, None, None
    caps = CAPABILITIES[model]
    base = estimate_cost(
        model, resolution=_normalize_estimate_resolution(caps, resolution), duration_seconds=float(duration)
    ).estimated_total_usd
    b_model, b_res, extra = reel.choose_broll(duration, base, default_max_spend_usd())
    n = reel.broll_count_for(duration)
    note = f"Includes {n} B-roll cutaway clip{'s' if n != 1 else ''} ({b_model} {b_res}), about ${extra:.2f}."
    return extra, note, b_model, b_res


def _presenter_reel_extra(model: str, duration: float, resolution: str | None = None) -> tuple[float, str | None]:
    extra, note, _, _ = _presenter_reel_broll(model, duration, resolution)
    return extra, note


@router.post("/plan")
def plan_video_content(request: Request, body: PlanVideoPayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    try:
        norm_platform = content_platforms.require(body.target_platform, content_platforms.FORMAT_VIDEO).key
    except content_platforms.UnsupportedPlatformError as exc:
        return _platform_error(exc)

    company = db.get_company(company_id)
    plan = build_ai_video_plan(
        company=company,
        prompt=body.prompt,
        platform=norm_platform,
        video_mode=body.video_mode,
        duration=body.duration,
        aspect_ratio=body.aspect_ratio,
        animation_style=body.animation_style,
        language=body.language,
        model=body.model,
    )
    return {"ok": True, "plan": plan}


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


def _create_free_engine_job(company_id: int, norm_platform: str, body: CreateVideoJobPayload) -> JSONResponse:
    """Queue a $0 video for the free engine (realistic footage, 2D or 3D character)."""
    company = db.get_company(company_id)
    style = free_engine_style(body.video_mode, body.generation_mode, body.animation_style)
    effective_prompt = (body.prompt or "").strip()
    if not effective_prompt:
        built = build_video_prompt(company, brief="", generation_mode="text_to_video",
                                   aspect_ratio=body.aspect_ratio, duration=body.duration or 20, use_ai=False)
        effective_prompt = built.get("prompt") or f"{(company or {}).get('company_name') or 'Company'} promotional video"
    if body.duration_mode == "auto" or body.duration is None:
        rec = recommend_duration(prompt=effective_prompt, platform=norm_platform, video_mode="animated",
                                 voiceover_language=body.voiceover_language)
        dur = int(rec["recommended_duration"])
    else:
        dur = int(body.duration)
    if not (5 <= dur <= 60):
        return JSONResponse({"ok": False, "message": "Duration must be between 5 and 60 seconds."}, status_code=400)
    if body.aspect_ratio not in ("16:9", "9:16", "1:1"):
        return JSONResponse({"ok": False, "message": f"Unsupported aspect ratio '{body.aspect_ratio}'."}, status_code=400)
    lang = body.voiceover_language if body.voiceover_language in ("en", "ar") else (
        "ar" if body.subtitle_language == "ar" else "en")
    character = _free_character(body.cartoon_character, body.voice_gender)
    settings: dict[str, Any] = {
        "duration": dur,
        "resolution": "720P",
        "aspect_ratio": body.aspect_ratio,
        "video_mode": "animated" if style in ("2d", "3d") else "realistic",
        "engine_style": style,
        "character": character,
        "voiceover_language": lang,  # the engine always narrates (the timing and captions follow the voice)
        "voice_gender": character,  # the narrator is the character on screen
        "background_music": body.background_music,
        "target_platform": norm_platform,
        "captions_in_picture": True,
        "requested_style": body.generation_mode if body.generation_mode == "talking_avatar" else body.video_mode,
    }
    try:
        job, estimate, created = jobs.create_video_job(
            company_id=company_id,
            provider=FREE_ENGINE_PROVIDER,
            model=FREE_ENGINE_MODEL,
            generation_mode="animated" if style in ("2d", "3d") else "text_to_video",
            prompt=effective_prompt,
            settings=settings,
            duration_seconds=dur,
            resolution="720P",
            cost_approved=True,
            max_spend_usd=0.0,
            idempotency_key=body.idempotency_key,
        )
    except CompanyQuotaError as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=429)
    except (SpendApprovalError, SpendLimitExceededError, PricingError) as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
    return JSONResponse(
        {"ok": True, "created": created, "job": _serialize_job(job), "cost_estimate": estimate.to_dict(),
         "free_engine": {"style": style, "character": character}},
        status_code=201 if created else 200,
    )


@router.post("/jobs")
def create_job(request: Request, body: CreateVideoJobPayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    try:
        norm_platform = content_platforms.require(body.target_platform, content_platforms.FORMAT_VIDEO).key
    except content_platforms.UnsupportedPlatformError as exc:
        return _platform_error(exc)

    from video.voiceover import free_mode

    if free_mode():
        # $0 guarantee: whatever the page asked for, the free video engine makes it. No paid API is called.
        return _create_free_engine_job(company_id, norm_platform, body)

    if body.generation_mode == "talking_avatar" and body.provider != "fal":
        return JSONResponse(
            {"ok": False, "message": "Talking presenter videos need the fal.ai provider. It is not selected for this request."},
            status_code=400,
        )

    if body.video_mode == "animated" and body.provider != "openai_video":
        company = db.get_company(company_id)
        effective_prompt = (body.prompt or "").strip()
        if not effective_prompt:
            built = build_video_prompt(
                company,
                brief="",
                generation_mode="animated",
                aspect_ratio=body.aspect_ratio,
                duration=body.duration or 15,
                use_ai=False,
            )
            effective_prompt = built.get("prompt") or f"{(company or {}).get('company_name') or 'Company'} promotional video"
        is_3d = body.animation_style == CHARACTER_3D_STYLE
        if body.animation_style in (CARTOON_CHARACTER_STYLE, CHARACTER_3D_STYLE) and body.cartoon_character not in CARTOON_CHARACTERS:
            return JSONResponse(
                {"ok": False, "message": f"Unsupported cartoon_character '{body.cartoon_character}'."}, status_code=400
            )
        char_costs: dict[str, Any] | None = None
        if is_3d:
            if body.aspect_ratio not in SUPPORTED_ANIMATED_ASPECTS:
                return JSONResponse({"ok": False, "message": f"Unsupported aspect ratio '{body.aspect_ratio}'."}, status_code=400)
            char_costs = character_3d_costs(
                company_id, body.cartoon_character, body.presenter_age, body.voice_gender, body.aspect_ratio
            )
        if body.duration_mode == "auto" or body.duration is None:
            rec = recommend_duration(
                prompt=body.prompt,
                platform=norm_platform,
                video_mode="animated",
                voiceover_language=body.voiceover_language,
            )
            dur = int(rec["recommended_duration"])
        else:
            dur = int(body.duration)
        try:
            plan = plan_animated_scenes(
                company,
                prompt=effective_prompt,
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
            "cartoon_character": body.cartoon_character if body.animation_style == CARTOON_CHARACTER_STYLE else None,
            "visual_theme": body.visual_theme,
            "voiceover_language": body.voiceover_language,
            "voiceover_provider": body.voiceover_provider,
            "voiceover_speed": body.voiceover_speed,
            "voice_gender": body.voice_gender,
            "voice_tone": body.voice_tone, "presenter_age": body.presenter_age,
            "subtitle_language": body.subtitle_language,
            "subtitle_font_name": body.subtitle_font_name,
            "subtitle_font_size": body.subtitle_font_size,
            "subtitle_text_color": body.subtitle_text_color,
            "subtitle_position": body.subtitle_position,
            "subtitle_background_opacity": body.subtitle_background_opacity,
            "background_music": body.background_music,
            "music_volume": body.music_volume,
            "voiceover_volume": body.voiceover_volume,
            "duck_music": body.duck_music,
            "target_platform": norm_platform,
            "auto_compose": body.auto_compose,
            "scene_count": len(plan.scenes),
        }
        extra_usd, extra_note, approved, cap = 0.0, None, True, 0.0
        if is_3d and char_costs is not None:
            # The presenter talks, so it always has a voice (and the mix step must run); captions are drawn
            # word-by-word inside the picture, so the composer must not burn a second subtitle track.
            vo_lang = body.voiceover_language if body.voiceover_language in ("en", "ar") else "en"
            anim_settings.update({
                "voiceover_language": vo_lang,
                "auto_compose": True,
                "subtitle_language": "none",
                "captions_in_picture": True,
                "character_gender": char_costs["gender"],
                "presenter_age": char_costs["age_group"],
                "voice_gender": char_costs["gender"],
                "character_pack": char_costs["pack"],
                "cartoon_character": body.cartoon_character,
            })
            extra_usd = float(char_costs["total_usd"])
            extra_note = char_costs["note"]
            # Image generation is only charged once (new presenter / new brand sets) and needs approval.
            approved = bool(body.cost_approved) if char_costs["one_time_usd"] > 0 else True
            cap = None
        try:
            job, estimate, created = jobs.create_video_job(
                company_id=company_id,
                provider="local_animated",
                model="animated/motion-graphics-v1",
                generation_mode="animated",
                prompt=effective_prompt,
                settings=anim_settings,
                duration_seconds=dur,
                resolution="720P",
                cost_approved=approved,
                max_spend_usd=cap,
                idempotency_key=body.idempotency_key,
                extra_cost_usd=extra_usd,
                extra_cost_note=extra_note,
            )
        except CompanyQuotaError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=429)
        except (SpendApprovalError, SpendLimitExceededError, PricingError) as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        return JSONResponse(
            {
                "ok": True,
                "created": created,
                "job": _serialize_job(job),
                "cost_estimate": estimate.to_dict(),
                "scene_plan": plan.to_dict(),
                **({"character": char_costs} if char_costs else {}),
            },
            status_code=201 if created else 200,
        )

    if body.provider == "openai_video":
        company = db.get_company(company_id)
        if not openai_video_configured():
            return JSONResponse(
                {"ok": False, "message": "OPENAI_API_KEY is not configured in .env."},
                status_code=400,
            )
        effective_prompt = (body.prompt or "").strip()
        if not effective_prompt:
            built = build_video_prompt(
                company,
                brief="",
                generation_mode="animated" if body.video_mode == "animated" else "text_to_video",
                aspect_ratio=body.aspect_ratio,
                duration=body.duration or 15,
                use_ai=False,
            )
            effective_prompt = built.get("prompt") or f"{(company or {}).get('company_name') or 'Company'} promotional video"
        if body.duration_mode == "auto" or body.duration is None:
            rec = recommend_duration(
                prompt=effective_prompt,
                platform=norm_platform,
                video_mode="animated",
                voiceover_language=body.voiceover_language,
            )
            dur = int(rec["recommended_duration"])
        else:
            dur = int(body.duration)
        if not (5 <= dur <= 60):
            return JSONResponse({"ok": False, "message": "Duration must be between 5 and 60 seconds."}, status_code=400)
        if body.aspect_ratio not in ("16:9", "9:16", "1:1"):
            return JSONResponse({"ok": False, "message": f"Unsupported aspect_ratio '{body.aspect_ratio}'."}, status_code=400)
        plan = build_ai_video_plan(
            company=company,
            prompt=effective_prompt,
            platform=norm_platform,
            video_mode=body.video_mode,
            duration=dur,
            aspect_ratio=body.aspect_ratio,
            animation_style=body.animation_style,
        )
        oai_settings: dict[str, Any] = {
            "duration": dur,
            "resolution": "720P",
            "aspect_ratio": body.aspect_ratio,
            "video_mode": body.video_mode,
            "animation_style": body.animation_style,
            "visual_theme": body.visual_theme,
            "voiceover_language": body.voiceover_language,
            "voiceover_provider": body.voiceover_provider,
            "voiceover_speed": body.voiceover_speed,
            "voice_gender": body.voice_gender,
            "voice_tone": body.voice_tone, "presenter_age": body.presenter_age,
            "subtitle_language": body.subtitle_language,
            "subtitle_font_name": body.subtitle_font_name,
            "subtitle_font_size": body.subtitle_font_size,
            "subtitle_text_color": body.subtitle_text_color,
            "subtitle_position": body.subtitle_position,
            "subtitle_background_opacity": body.subtitle_background_opacity,
            "background_music": body.background_music,
            "music_volume": body.music_volume,
            "voiceover_volume": body.voiceover_volume,
            "duck_music": body.duck_music,
            "target_platform": norm_platform,
            "auto_compose": body.auto_compose,
        }
        try:
            job, estimate, created = jobs.create_video_job(
                company_id=company_id,
                provider="openai_video",
                model=OPENAI_VIDEO_MODEL_ID,
                generation_mode="text_to_video",
                prompt=effective_prompt,
                settings=oai_settings,
                duration_seconds=dur,
                resolution="720P",
                # OpenAI scene videos are paid (images + narration), so require the user's explicit approval.
                cost_approved=bool(body.cost_approved),
                max_spend_usd=None,
                idempotency_key=body.idempotency_key,
                # Real (estimated) OpenAI cost is now recorded and counted toward the company's daily budget;
                # the per-job fal cap doesn't apply because this path has no per-second provider billing.
                enforce_job_cap=False,
                enforce_company_quota=True,
            )
        except CompanyQuotaError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=429)
        except PricingError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        return JSONResponse(
            {
                "ok": True,
                "created": created,
                "job": _serialize_job(job),
                "cost_estimate": estimate.to_dict(),
                "scene_plan": plan,
            },
            status_code=201 if created else 200,
        )

    if body.provider == STOCK_PROVIDER:
        company = db.get_company(company_id)
        if not stock_configured():
            return JSONResponse(
                {"ok": False, "message": "Realistic stock video requires PIXABAY_API_KEY in .env (free at pixabay.com/api/docs)."},
                status_code=400,
            )
        effective_prompt = (body.prompt or "").strip()
        if not effective_prompt:
            built = build_video_prompt(
                company,
                brief="",
                generation_mode="text_to_video",
                aspect_ratio=body.aspect_ratio,
                duration=body.duration or 15,
                use_ai=False,
            )
            effective_prompt = built.get("prompt") or f"{(company or {}).get('company_name') or 'Company'} promotional video"
        if body.duration_mode == "auto" or body.duration is None:
            rec = recommend_duration(
                prompt=effective_prompt,
                platform=norm_platform,
                video_mode="animated",
                voiceover_language=body.voiceover_language,
            )
            dur = int(rec["recommended_duration"])
        else:
            dur = int(body.duration)
        if not (5 <= dur <= 60):
            return JSONResponse({"ok": False, "message": "Duration must be between 5 and 60 seconds."}, status_code=400)
        if body.aspect_ratio not in ("16:9", "9:16", "1:1"):
            return JSONResponse({"ok": False, "message": f"Unsupported aspect_ratio '{body.aspect_ratio}'."}, status_code=400)
        stock_settings: dict[str, Any] = {
            "duration": dur,
            "resolution": "720P",
            "aspect_ratio": body.aspect_ratio,
            "video_mode": "realistic",
            "voiceover_language": body.voiceover_language,
            "voiceover_provider": body.voiceover_provider,
            "voiceover_speed": body.voiceover_speed,
            "voice_gender": body.voice_gender,
            "voice_tone": body.voice_tone, "presenter_age": body.presenter_age,
            "subtitle_language": body.subtitle_language,
            "subtitle_font_name": body.subtitle_font_name,
            "subtitle_font_size": body.subtitle_font_size,
            "subtitle_text_color": body.subtitle_text_color,
            "subtitle_position": body.subtitle_position,
            "subtitle_background_opacity": body.subtitle_background_opacity,
            "background_music": body.background_music,
            "music_volume": body.music_volume,
            "voiceover_volume": body.voiceover_volume,
            "duck_music": body.duck_music,
            "target_platform": norm_platform,
            "auto_compose": body.auto_compose,
        }
        try:
            job, estimate, created = jobs.create_video_job(
                company_id=company_id,
                provider=STOCK_PROVIDER,
                model=STOCK_MODEL_ID,
                generation_mode="text_to_video",
                prompt=effective_prompt,
                settings=stock_settings,
                duration_seconds=dur,
                resolution="720P",
                cost_approved=True,
                max_spend_usd=0.0,
                idempotency_key=body.idempotency_key,
            )
        except CompanyQuotaError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=429)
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

    if body.provider != "fal":
        return JSONResponse({"ok": False, "message": "Unsupported video provider."}, status_code=400)

    company = db.get_company(company_id)
    effective_prompt = (body.prompt or "").strip()
    if not effective_prompt:
        built = build_video_prompt(
            company,
            brief="",
            generation_mode="text_to_video",
            aspect_ratio=body.aspect_ratio,
            duration=body.duration or 5,
            use_ai=False,
        )
        effective_prompt = built.get("prompt") or f"{(company or {}).get('company_name') or 'Company'} promotional video"

    scene_report = validate_video_scene(company, scene_prompt=effective_prompt)
    if not scene_report.passed:
        return JSONResponse(
            {
                "ok": False,
                "message": "Video prompt failed Saudi cultural validation. Review issues and revalidate before generating.",
                "cultural_validation": scene_report.to_dict(),
            },
            status_code=400,
        )
    if body.generation_mode not in ("text_to_video", "image_to_video", "talking_avatar"):
        return JSONResponse(
            {"ok": False, "message": "generation_mode must be text_to_video, image_to_video, or talking_avatar."},
            status_code=400,
        )

    provider = make_fal_provider()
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

    target_duration = body.duration if body.duration is not None else caps.default_duration
    is_multi_scene = bool(body.multi_scene and body.generation_mode == "text_to_video")
    scene_count = 1
    layout = None
    if is_multi_scene:
        # The requested length decides how many footage scenes are ordered (same helper as /estimate).
        if body.duration_mode == "auto" or body.duration is None:
            target_duration = 15
        layout = multi_scene_layout(target_duration, caps.supported_durations)
        target_duration = layout.target_seconds
        scene_count = layout.scene_count
    reel_avatar = body.generation_mode == "talking_avatar" and _is_reel_avatar(body.model)
    if reel_avatar:
        # The presenter reel narrates and renders the full requested length (parallel avatar chunks), so
        # it is billed for all of it; never clamp to a 15 s clip and stretch it.
        if body.duration_mode == "auto":
            target_duration = 15
        duration = int(max(5, min(REEL_MAX_SECONDS, round(float(target_duration)))))
        target_duration = duration
    elif layout is not None:
        # Multi-scene commercial: N footage scenes rendered in parallel (bounded) + a branded end card.
        duration = layout.clip_seconds
    elif body.duration_mode == "auto":
        # Auto mode picks 10s when supported (or default) so the video is substantive without overspending
        preferred = [d for d in caps.supported_durations if d <= 10]
        duration = max(preferred) if preferred else caps.default_duration
        target_duration = duration
    elif body.hybrid_extend:
        # Use up to 15s of real fal.ai footage when target_duration > 15s (only extend beyond 15s locally)
        candidates = [d for d in caps.supported_durations if d <= min(15, target_duration)]
        duration = max(candidates) if candidates else caps.default_duration
    else:
        duration = target_duration
        if duration not in caps.supported_durations:
            # e.g. a custom 7 s or 12 s request on a model that renders 5/10 s clips: render the longest
            # supported clip within the target and extend it to the requested length (hybrid mode).
            fits = [d for d in caps.supported_durations if d <= target_duration]
            duration = max(fits) if fits else min(caps.supported_durations)
            body.hybrid_extend = True
    resolution = _normalize_estimate_resolution(caps, body.resolution)
    if not reel_avatar and duration not in caps.supported_durations:
        return JSONResponse(
            {"ok": False, "message": f"Unsupported duration {duration}s for {body.model}."},
            status_code=400,
        )

    if body.generation_mode in ("text_to_video", "talking_avatar"):
        if caps.supported_aspect_ratios and body.aspect_ratio not in caps.supported_aspect_ratios:
            return JSONResponse(
                {"ok": False, "message": f"Unsupported aspect_ratio '{body.aspect_ratio}'."},
                status_code=400,
            )
    if body.generation_mode == "image_to_video" or (body.generation_mode == "talking_avatar" and body.source_draft_id):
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
        "target_duration": target_duration,
        "hybrid_extend": bool(body.hybrid_extend) and not reel_avatar,
        "multi_scene": is_multi_scene,
        "scene_count": scene_count,
        **(
            {
                "scene_clip_seconds": layout.clip_seconds,
                "scene_seconds": layout.scene_seconds,
                "end_card_seconds": layout.end_card_seconds,
            }
            if layout is not None
            else {}
        ),
        "resolution": resolution,
        "prompt_enhance": body.prompt_enhance,
        "video_mode": body.video_mode,
        "visual_style": body.visual_style,
        "voiceover_language": body.voiceover_language,
        "voiceover_provider": body.voiceover_provider,
        "voiceover_speed": body.voiceover_speed,
        "voice_gender": body.voice_gender,
        "voice_tone": body.voice_tone, "presenter_age": body.presenter_age,
        "subtitle_language": body.subtitle_language,
        "subtitle_font_name": body.subtitle_font_name,
        "subtitle_font_size": body.subtitle_font_size,
        "subtitle_text_color": body.subtitle_text_color,
        "subtitle_position": body.subtitle_position,
        "subtitle_background_opacity": body.subtitle_background_opacity,
        "background_music": body.background_music,
        "music_volume": body.music_volume,
        "voiceover_volume": body.voiceover_volume,
        "duck_music": body.duck_music,
        "target_platform": norm_platform,
        "auto_compose": body.auto_compose,
    }
    if body.generation_mode in ("text_to_video", "talking_avatar"):
        settings["aspect_ratio"] = body.aspect_ratio
    if body.source_draft_id:
        settings["source_draft_id"] = body.source_draft_id
    if body.generation_mode == "image_to_video" and body.end_image_url:
        settings["end_image_url"] = body.end_image_url
    if body.seed is not None:
        settings["seed"] = body.seed
    extra_cost, extra_note = 0.0, None
    if body.generation_mode == "talking_avatar":
        extra_cost, extra_note, b_model, b_res = _presenter_reel_broll(body.model, duration, resolution)
        if b_model:
            settings["broll_model"], settings["broll_resolution"] = b_model, b_res

    try:
        job, estimate, created = jobs.create_video_job(
            company_id=company_id,
            provider=body.provider,
            model=body.model,
            generation_mode=body.generation_mode,
            prompt=effective_prompt,
            settings=settings,
            duration_seconds=duration,
            resolution=resolution,
            cost_approved=body.cost_approved,
            max_spend_usd=body.max_spend_usd,
            idempotency_key=body.idempotency_key,
            scene_count=scene_count,
            enforce_company_quota=True,
            extra_cost_usd=extra_cost,
            extra_cost_note=extra_note,
        )
    except CompanyQuotaError as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=429)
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

    ready_assets = [
        a
        for a in jobs.list_job_assets(job_id, company_id)
        if a["status"] == storage.ASSET_READY
    ]
    composed = [a for a in ready_assets if a["asset_type"] == "composed_video"]
    raw_videos = [a for a in ready_assets if a["asset_type"] == "video"]
    assets = composed or raw_videos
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
    except Exception as exc:  # noqa: BLE001 - network/provider errors must not surface as HTTP 500
        logger.warning("Voiceover generation failed for job %s: %s", job_id, exc)
        return JSONResponse(
            {"ok": False, "message": "The voiceover service didn't respond. Please try again in a moment."},
            status_code=502,
        )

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
            text_color=body.text_color,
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
                voiceover_volume=max(0.0, min(2.0, float(body.voiceover_volume))),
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
    by_publish_key = {p.get("platform"): p for p in list_company_platforms(company_id)}
    out = []
    for cp in content_platforms.all_platforms():
        if not cp.supports(content_platforms.FORMAT_VIDEO) or cp.publish_key not in by_publish_key:
            continue
        # content_platform lets the UI match its own platform key ("linkedin") to this publish target.
        out.append({**by_publish_key[cp.publish_key], "content_platform": cp.key})
    return {"ok": True, "platforms": out}


@router.post("/social/connections")
def upsert_social_connection(request: Request, body: SocialConnectionPayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    # Advanced fallback (paste a token). LinkedIn personal and Snapchat can't be connected this way.
    if body.platform in ("linkedin_personal", "snapchat"):
        return JSONResponse({"ok": False, "message": "Use the Connect button for this platform."}, status_code=400)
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


@router.delete("/social/connections/{platform}")
def delete_social_connection(request: Request, platform: str):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    # LinkedIn personal is disconnected through /auth/disconnect (it uses the OAuth connection, not this table).
    from video.social.apps import PLATFORM_APP

    if (
        platform not in content_platforms.VIDEO_PUBLISH_TARGETS and platform not in PLATFORM_APP
    ) or platform == "linkedin_personal":
        return JSONResponse({"ok": False, "message": "Unsupported platform."}, status_code=400)
    conn = db.connect()
    try:
        conn.execute(
            "DELETE FROM social_connections WHERE company_id = ? AND platform = ?",
            (company_id, platform),
        )
        conn.commit()
    finally:
        conn.close()
    return {"ok": True, "platform": platform}


@router.post("/jobs/{job_id}/publish-check")
def publish_compatibility_check(request: Request, job_id: int, body: SocialPublishCheckPayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    try:
        targets = content_platforms.resolve_publish_targets(body.platforms)
    except content_platforms.UnsupportedPlatformError as exc:
        return _platform_error(exc)
    try:
        clean_public_url = _validate_public_https_url(body.public_video_url)
        res = check_publish_compatibility(
            company_id=company_id,
            job_id=job_id,
            platforms=targets,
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
    try:
        targets = content_platforms.resolve_publish_targets(body.platforms)
    except content_platforms.UnsupportedPlatformError as exc:
        return _platform_error(exc)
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
            platforms=targets,
            caption=body.caption,
            title=body.title,
            public_video_url=clean_public_url,
            idempotency_key=body.idempotency_key,
        )
    except (SocialPublishingError, ValueError) as exc:
        code = 404 if getattr(exc, "code", "") == "not_found" else 400
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=code)
    return {"ok": True, "results": results}


@router.get("/public/{job_id}")
def public_signed_video(job_id: int, exp: int = 0, sig: str = ""):
    """Unauthenticated, signed + expiring MP4 download used by Instagram's Graph API (it must fetch the
    video from a public HTTPS URL). Without a valid signature this returns 404, revealing nothing."""
    from video.social.service import resolve_public_job_video, verify_public_video_signature

    job = jobs.get_job(job_id)
    if job is None or not verify_public_video_signature(job_id, int(job["company_id"]), exp, sig):
        return JSONResponse({"ok": False, "message": "Not found."}, status_code=404)
    path = resolve_public_job_video(job_id)
    if path is None:
        return JSONResponse({"ok": False, "message": "Not found."}, status_code=404)
    return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "private, max-age=600"})


@router.get("/jobs/{job_id}/publications")
def get_job_publications(request: Request, job_id: int):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id
    job = jobs.get_job_for_company(job_id, company_id)
    if job is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)
    return {"ok": True, "publications": list_job_publications(job_id, company_id)}
