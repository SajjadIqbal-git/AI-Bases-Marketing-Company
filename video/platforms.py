"""Content-platform registry: the single source of truth for *what* each social platform can post.

Every layer (page routes, video API, planner, publisher selection and the /create UI) asks this module
instead of keeping its own hard-coded platform tuple. Adding a platform, or enabling a new format on an
existing one, is a one-line change here.

Two names exist per platform and must not be confused:

* ``key``         — the *content* platform used by planning and video jobs (``"linkedin"``).
* ``publish_key`` — the *publishing* target used by ``video.social`` (``"linkedin_personal"``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from video.intelligence import normalize_platform

FORMAT_IMAGE = "image"
FORMAT_VIDEO = "video"


class UnsupportedPlatformError(ValueError):
    """Raised when a platform does not exist, or does not support the requested format."""


@dataclass(frozen=True)
class ContentPlatform:
    key: str
    display_name: str
    formats: tuple[str, ...]
    publish_key: str
    default_aspect: str
    aspect_hint: str

    def supports(self, fmt: str) -> bool:
        return fmt in self.formats

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "display_name": self.display_name,
            "formats": list(self.formats),
            "publish_key": self.publish_key,
            "default_aspect": self.default_aspect,
            "aspect_hint": self.aspect_hint,
        }


# Display order in the UI. LinkedIn first: it is the primary B2B channel for this product.
_PLATFORMS: tuple[ContentPlatform, ...] = (
    ContentPlatform(
        key="linkedin",
        display_name="LinkedIn",
        formats=(FORMAT_IMAGE, FORMAT_VIDEO),
        publish_key="linkedin_personal",
        default_aspect="1:1",
        aspect_hint="Square (1:1) fills the most feed space on LinkedIn; use 16:9 for talks and demos.",
    ),
    ContentPlatform(
        key="facebook_page",
        display_name="Facebook",
        formats=(FORMAT_VIDEO,),
        publish_key="facebook_page",
        default_aspect="1:1",
        aspect_hint="Square (1:1) or portrait (9:16) works best on Facebook.",
    ),
    ContentPlatform(
        key="instagram_reels",
        display_name="Instagram",
        formats=(FORMAT_VIDEO,),
        publish_key="instagram_reels",
        default_aspect="9:16",
        aspect_hint="Reels are full-screen portrait (9:16).",
    ),
    ContentPlatform(
        key="tiktok",
        display_name="TikTok",
        formats=(FORMAT_VIDEO,),
        publish_key="tiktok",
        default_aspect="9:16",
        aspect_hint="TikTok is full-screen portrait (9:16).",
    ),
    ContentPlatform(
        key="twitter_x",
        display_name="X (Twitter)",
        formats=(FORMAT_VIDEO,),
        publish_key="twitter_x",
        default_aspect="16:9",
        aspect_hint="Landscape (16:9) reads best in the X timeline.",
    ),
)

REGISTRY: dict[str, ContentPlatform] = {p.key: p for p in _PLATFORMS}
_BY_PUBLISH_KEY: dict[str, ContentPlatform] = {p.publish_key: p for p in _PLATFORMS}

#: Content platforms that can produce a video (used by planning and job creation).
VIDEO_PLATFORMS: tuple[str, ...] = tuple(p.key for p in _PLATFORMS if p.supports(FORMAT_VIDEO))
#: Publishing targets the video UI may post to.
VIDEO_PUBLISH_TARGETS: tuple[str, ...] = tuple(p.publish_key for p in _PLATFORMS if p.supports(FORMAT_VIDEO))
DEFAULT_PLATFORM = _PLATFORMS[0].key


def all_platforms() -> tuple[ContentPlatform, ...]:
    return _PLATFORMS


def get(raw: str | None) -> ContentPlatform | None:
    """Look a platform up by content key, alias (``"facebook"``) or publish key (``"linkedin_personal"``)."""
    if not raw:
        return None
    value = str(raw).strip().lower()
    if value in _BY_PUBLISH_KEY:
        return _BY_PUBLISH_KEY[value]
    return REGISTRY.get(normalize_platform(value))


def require(raw: str | None, fmt: str) -> ContentPlatform:
    """Return the platform or raise a user-facing ``UnsupportedPlatformError``."""
    platform = get(raw)
    if platform is None:
        name = (raw or "").strip() or "(none)"
        if name.lower().startswith("snapchat"):
            raise UnsupportedPlatformError("Snapchat is not supported.")
        raise UnsupportedPlatformError(f"Unsupported platform: {name}")
    if not platform.supports(fmt):
        raise UnsupportedPlatformError(f"{platform.display_name} does not support {fmt} posts.")
    return platform


def resolve_publish_targets(raw_targets: Iterable[str]) -> list[str]:
    """Validate requested video publish targets and map content keys to publish keys.

    ``"linkedin"`` becomes ``"linkedin_personal"``; duplicates are removed while preserving order.
    """
    out: list[str] = []
    for raw in raw_targets:
        if str(raw or "").strip().lower() == "linkedin_organization":
            # Posting as the company's LinkedIn Page (connected via OAuth with Page admin rights).
            if "linkedin_organization" not in out:
                out.append("linkedin_organization")
            continue
        platform = require(raw, FORMAT_VIDEO)
        if platform.publish_key not in out:
            out.append(platform.publish_key)
    if not out:
        raise UnsupportedPlatformError("Choose at least one platform to publish to.")
    return out


def page_platform(raw: str | None) -> str:
    """Platform key for the /create page; unknown values fall back to the default platform."""
    platform = get(raw)
    return platform.key if platform else DEFAULT_PLATFORM
