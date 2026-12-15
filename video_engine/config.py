"""Settings for the $0 video engine: paths, ``.env`` loading and validation, small-server limits, brand presets.

Secrets are read from the environment only when needed and are never logged or printed: the helpers here
report whether a key is *set*, not its value.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
ASSETS_2D = ASSETS / "2d"
ASSETS_3D = ASSETS / "3d"
FOOTAGE_DIR = ASSETS / "footage"
SCENES_DIR = ASSETS / "scenes"
MUSIC_FILE = ASSETS / "music" / "corporate.wav"
ENV_FILE = ROOT / ".env"

STYLES = ("realistic", "glass_promo", "commercial_3d", "2d", "3d")
ASPECTS = ("9:16", "16:9", "1:1")
LANGUAGES = ("en", "ar")
CHARACTERS = ("male", "female")

USER_AGENT = "Postroom/1.0 (video composer)"

# Keys by purpose (all free tiers). Values are never exposed by this module.
REQUIRED_KEYS = ("GEMINI_API_KEY",)  # script + voice
OPTIONAL_KEYS = ("PIXABAY_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN")
PAID_KEYS = ("OPENAI_API_KEY", "FAL_KEY")

# 8 GB RAM, no GPU: one video at a time, two frame-render threads, two FFmpeg threads.
SMALL_SERVER_DEFAULTS = {
    "VIDEO_WORKER_CONCURRENCY": "1",
    "ANIMATED_RENDER_THREADS": "2",
    "FFMPEG_THREADS": "2",
    "FREE_MEDIA_MAX_DAYS": "14",
}


def load_env(path: Path = ENV_FILE) -> None:
    """Load ``.env`` into the process environment (values already set in the environment win)."""
    from dotenv import load_dotenv

    load_dotenv(path)


def apply_small_server_defaults() -> None:
    """Fill in the 8 GB-server limits for anything ``.env`` did not set (shared renderer code reads them)."""
    for k, v in SMALL_SERVER_DEFAULTS.items():
        if not os.getenv(k, "").strip():
            os.environ[k] = v


def lock_paid_apis() -> None:
    """$0 guarantee for this process: blank the paid-provider keys and force free mode (``.env`` untouched)."""
    for k in PAID_KEYS:
        os.environ[k] = ""
    os.environ["VIDEO_FREE_MODE"] = "1"


def secret(name: str) -> str:
    """The stripped value of an environment key ("" when unset). Callers must never print it."""
    return os.getenv(name, "").strip()


def has_keys(*names: str) -> bool:
    """True when every named key is set (non-empty)."""
    return all(secret(n) for n in names)


def _float_env(name: str, default: float, lo: float, hi: float) -> float:
    try:
        v = float(os.getenv(name, "") or default)
    except ValueError:
        v = default
    return max(lo, min(hi, v))


def _int_env(name: str, default: int, lo: int, hi: int) -> int:
    try:
        v = int(os.getenv(name, "") or default)
    except ValueError:
        v = default
    return max(lo, min(hi, v))


@dataclass(frozen=True)
class Limits:
    """Resource limits read from the environment (with the small-server defaults)."""

    ffmpeg_threads: int
    render_threads: int
    worker_concurrency: int
    three3d_scale: float
    media_max_days: float


def limits() -> Limits:
    """Current resource limits."""
    return Limits(
        ffmpeg_threads=_int_env("FFMPEG_THREADS", 2, 1, 4),
        render_threads=_int_env("ANIMATED_RENDER_THREADS", 2, 1, 8),
        worker_concurrency=_int_env("VIDEO_WORKER_CONCURRENCY", 1, 1, 4),
        three3d_scale=_float_env("THREE3D_SCALE", 0.75, 0.4, 1.0),
        media_max_days=_float_env("FREE_MEDIA_MAX_DAYS", 14.0, 0.0, 3650.0),
    )


def cache_dir() -> Path:
    """Where downloaded stock clips and AI stills are cached (env FREE_MEDIA_CACHE)."""
    return Path(secret("FREE_MEDIA_CACHE") or ROOT / ".data" / "free_media")


def browser_path() -> str:
    """Explicit Edge / Chrome for the 3D renderer (env BROWSER_PATH), or "" to search the usual places."""
    return secret("BROWSER_PATH")


def validate_env() -> list[str]:
    """Problems with the current configuration, as human-readable lines (never containing key values)."""
    out = [f"{k} is not set (needed for the script and voice)" for k in REQUIRED_KEYS if not secret(k)]
    if bool(secret("CLOUDFLARE_ACCOUNT_ID")) != bool(secret("CLOUDFLARE_API_TOKEN")):
        out.append("set both CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN, or neither")
    lim = limits()
    if lim.worker_concurrency > 1:
        out.append(f"VIDEO_WORKER_CONCURRENCY={lim.worker_concurrency}: more than one render at a time may run out of "
                   "memory on an 8 GB server")
    if lim.render_threads > 4:
        out.append(f"ANIMATED_RENDER_THREADS={lim.render_threads}: 2 is recommended on an 8 GB server")
    return out


def brand_for(company: dict[str, Any] | None) -> Any:
    """Brand preset (colours, fonts, logo) for a company row; neutral defaults when ``company`` is None."""
    from video.animated.branding import resolve_animated_brand

    return resolve_animated_brand(company)


def accent_rgb(company: dict[str, Any] | None) -> tuple[int, int, int]:
    """The company's accent colour as RGB."""
    return tuple(int(c) for c in brand_for(company).accent[:3])  # type: ignore[return-value]


def frame_size(aspect: str) -> tuple[int, int]:
    """Render size (width, height) for an aspect ratio."""
    from video.composer import ASPECT_DIMENSIONS

    return ASPECT_DIMENSIONS[aspect]


__all__ = [
    "ASPECTS", "ASSETS", "ASSETS_2D", "ASSETS_3D", "CHARACTERS", "FOOTAGE_DIR", "LANGUAGES", "Limits", "MUSIC_FILE",
    "ROOT", "SCENES_DIR", "STYLES", "USER_AGENT", "accent_rgb", "apply_small_server_defaults", "brand_for",
    "browser_path", "cache_dir", "frame_size", "has_keys", "limits", "load_env", "lock_paid_apis", "secret",
    "validate_env",
]
