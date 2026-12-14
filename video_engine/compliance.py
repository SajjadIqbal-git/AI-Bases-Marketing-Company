"""Description compliance analysis, overlay safe-zone layout, duration validation, and runtime capability audit."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SceneRequirements:
    raw_description: str
    has_person: bool
    wants_male: bool
    wants_female: bool
    wants_team: bool
    saudi_context: bool
    environment: str
    face_visible: bool
    lip_sync_required: bool
    clothing_hint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)


def parse_scene_requirements(description: str) -> SceneRequirements:
    """Extract structured character, clothing, environment, and lip-sync requirements from a prompt."""
    low = (description or "").lower()
    wants_team = _has_word(low, ("team", "group", "colleagues", "executives", "boardroom meeting", "panel"))
    wants_female = _has_word(low, ("female", "woman", "women", "consultant woman", "abaya", "hijab", "niqab", "she", "her"))
    wants_male = _has_word(low, ("male", "man", "men", "thobe", "shemagh", "ghutra", "agal", "he", "his"))
    explicit_no_person = any(w in low for w in ("no people", "without people", "no character", "no human", "motion graphics only"))
    has_person = (not explicit_no_person) and (wants_team or wants_female or wants_male or _has_word(low, ("advisor", "accountant", "presenter", "executive", "person", "professional")))
    saudi_context = _has_word(low, ("saudi", "riyadh", "kafd", "jeddah", "ksa", "zatca", "socpa", "vision 2030"))

    if "kafd" in low or "skyline" in low:
        env = "riyadh_skyline"
    elif "boardroom" in low or "meeting" in low:
        env = "boardroom"
    elif "airport" in low:
        env = "airport"
    elif "shop" in low or "retail" in low or "store" in low:
        env = "shop"
    elif "street" in low or "car" in low or "drive" in low:
        env = "street"
    else:
        env = "office"

    no_face = any(w in low for w in ("face not", "without face", "no face", "faceless", "from behind", "faces do not need"))
    no_lipsync = any(w in low for w in ("no lip", "lip-sync is not required", "no speaking animation", "voiceover narrates"))
    wants_lipsync = (not no_lipsync) and any(w in low for w in ("lip-sync", "lip sync", "speaking directly", "speak naturally to the camera", "talking presenter"))

    if "suit" in low:
        clothing = "formal_business_suit"
    elif "thobe" in low or "shemagh" in low:
        clothing = "saudi_thobe_shemagh"
    elif "abaya" in low or "niqab" in low or "hijab" in low:
        clothing = "saudi_modest_abaya"
    else:
        clothing = "corporate_default"

    return SceneRequirements(
        raw_description=(description or "").strip(),
        has_person=has_person,
        wants_male=wants_male,
        wants_female=wants_female,
        wants_team=wants_team,
        saudi_context=saudi_context,
        environment=env,
        face_visible=not no_face,
        lip_sync_required=wants_lipsync,
        clothing_hint=clothing,
    )


@dataclass(frozen=True)
class OverlayLayout:
    """Normalized (x0, y0, x1, y1) bounding boxes guaranteeing text never overlaps protected subjects."""

    subject_zone: tuple[float, float, float, float] | None
    text_zone: tuple[float, float, float, float]
    subtitle_zone: tuple[float, float, float, float]
    logo_zone: tuple[float, float, float, float]

    def overlaps_subject(self, box: tuple[float, float, float, float]) -> bool:
        if self.subject_zone is None:
            return False
        ax0, ay0, ax1, ay1 = self.subject_zone
        bx0, by0, bx1, by1 = box
        return (ax0 < bx1 and ax1 > bx0) and (ay0 < by1 and ay1 > by0)


def compute_overlay_safe_zone(
    *,
    has_person: bool,
    subject_side: str = "left",
    aspect: str = "16:9",
) -> OverlayLayout:
    """Compute non-overlapping overlay zones for 16:9, 1:1, and 9:16 layouts."""
    if not has_person:
        return OverlayLayout(
            subject_zone=None,
            text_zone=(0.08, 0.16, 0.92, 0.56),
            subtitle_zone=(0.08, 0.78, 0.92, 0.92) if aspect != "9:16" else (0.08, 0.56, 0.92, 0.65),
            logo_zone=(0.04, 0.04, 0.24, 0.13),
        )

    if aspect == "9:16":
        # Vertical Reels/TikTok safe zones: avoid top 14% and bottom 35% UI overlays.
        return OverlayLayout(
            subject_zone=(0.15, 0.30, 0.85, 0.65),
            text_zone=(0.08, 0.14, 0.92, 0.28),
            subtitle_zone=(0.08, 0.66, 0.92, 0.78),
            logo_zone=(0.06, 0.04, 0.36, 0.11),
        )

    if subject_side == "right":
        return OverlayLayout(
            subject_zone=(0.56, 0.14, 0.96, 0.96),
            text_zone=(0.05, 0.18, 0.52, 0.68),
            subtitle_zone=(0.05, 0.74, 0.52, 0.92),
            logo_zone=(0.05, 0.04, 0.26, 0.13),
        )

    # Default: subject on left, text & callouts on right.
    return OverlayLayout(
        subject_zone=(0.04, 0.14, 0.44, 0.96),
        text_zone=(0.48, 0.18, 0.95, 0.68),
        subtitle_zone=(0.48, 0.74, 0.95, 0.92),
        logo_zone=(0.74, 0.04, 0.95, 0.13),
    )


def probe_mp4_duration(path: str | Path) -> float:
    """Return actual encoded MP4 duration in seconds using configured ffprobe."""
    from video.composer import ffprobe_bin

    res = subprocess.run(
        [
            ffprobe_bin(),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return float((res.stdout or "0").strip())


def validate_duration(actual_seconds: float, target_seconds: float, *, tolerance_seconds: float = 1.5) -> dict[str, Any]:
    """Validate whether actual encoded video duration is within tolerance of target."""
    delta = round(actual_seconds - target_seconds, 2)
    return {
        "passed": abs(delta) <= tolerance_seconds,
        "target_seconds": round(float(target_seconds), 2),
        "actual_seconds": round(float(actual_seconds), 2),
        "delta_seconds": delta,
        "tolerance_seconds": tolerance_seconds,
    }


def evaluate_capabilities() -> dict[str, Any]:
    """Honest runtime audit of what video features are actually usable on this server."""
    from video.composer import check_ffmpeg_available
    from video_engine.config import ASSETS_3D
    from video_engine.renderers.render_3d import find_browser

    try:
        check_ffmpeg_available()
        ffmpeg_ok = True
    except Exception:
        ffmpeg_ok = False

    models_dir = ASSETS_3D / "models"
    glb_files = sorted(p.name for p in models_dir.glob("*.glb")) if models_dir.is_dir() else []
    free_mode = os.getenv("VIDEO_FREE_MODE", "").strip().lower() in ("1", "true", "yes", "on")
    browser = find_browser()
    return {
        "ffmpeg_available": ffmpeg_ok,
        "browser_path": browser,
        "three_js_procedural_3d": browser is not None and (ASSETS_3D / "vendor" / "three.module.min.js").is_file(),
        "custom_glb_models_present": bool(glb_files),
        "glb_models": glb_files,
        "video_free_mode": free_mode,
        "fal_key_configured": bool(os.getenv("FAL_KEY", "").strip()),
        "paid_talking_presenter_ready": (not free_mode) and bool(os.getenv("FAL_KEY", "").strip()),
        "pixabay_configured": bool(os.getenv("PIXABAY_API_KEY", "").strip()),
        "cloudflare_configured": bool(os.getenv("CLOUDFLARE_API_TOKEN", "").strip()),
        "openai_configured": bool(os.getenv("OPENAI_API_KEY", "").strip()),
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
    }
