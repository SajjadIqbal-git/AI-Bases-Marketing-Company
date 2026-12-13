"""Platform-independent contracts, capability registry, and error types."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol


class SocialPublishingError(Exception):
    """Base error for social video publishing."""

    def __init__(self, message: str, *, retryable: bool = False, code: str = "publish_error") -> None:
        super().__init__(message)
        self.retryable = retryable
        self.code = code


class SocialAuthError(SocialPublishingError):
    """Raised when OAuth tokens or scopes are missing, expired, or rejected."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False, code="auth_error")


@dataclass(frozen=True)
class PlatformCapability:
    platform: str
    display_name: str
    headless_api_available: bool
    required_scopes: tuple[str, ...]
    max_duration_seconds: int
    min_duration_seconds: int
    max_file_size_mb: int
    recommended_aspect_ratios: tuple[str, ...]
    requires_public_video_url: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PLATFORM_CAPABILITIES: dict[str, PlatformCapability] = {
    "linkedin_personal": PlatformCapability(
        platform="linkedin_personal",
        display_name="LinkedIn Personal Profile",
        headless_api_available=True,
        required_scopes=("openid", "profile", "w_member_social"),
        max_duration_seconds=600,
        min_duration_seconds=3,
        max_file_size_mb=200,
        recommended_aspect_ratios=("16:9", "1:1", "9:16"),
        notes="Uses existing Postroom LinkedIn personal OAuth connection (/rest/videos).",
    ),
    "linkedin_organization": PlatformCapability(
        platform="linkedin_organization",
        display_name="LinkedIn Company Page",
        headless_api_available=True,
        required_scopes=("w_organization_social",),
        max_duration_seconds=600,
        min_duration_seconds=3,
        max_file_size_mb=200,
        recommended_aspect_ratios=("16:9", "1:1", "9:16"),
        notes="Requires w_organization_social and Page Admin/Content Admin role.",
    ),
    "facebook_page": PlatformCapability(
        platform="facebook_page",
        display_name="Facebook Page",
        headless_api_available=True,
        required_scopes=("pages_show_list", "pages_read_engagement", "pages_manage_posts"),
        max_duration_seconds=90,
        min_duration_seconds=3,
        max_file_size_mb=1024,
        recommended_aspect_ratios=("9:16", "1:1", "16:9"),
        notes="Publishes via /{page_id}/video_reels; limited to 30 API-published posts per 24h.",
    ),
    "instagram_reels": PlatformCapability(
        platform="instagram_reels",
        display_name="Instagram Reels",
        headless_api_available=True,
        required_scopes=("instagram_basic", "instagram_content_publish", "pages_read_engagement", "pages_show_list"),
        max_duration_seconds=900,
        min_duration_seconds=3,
        max_file_size_mb=1024,
        recommended_aspect_ratios=("9:16",),
        requires_public_video_url=True,
        notes="Instagram Graph API (Facebook Login) requires a publicly accessible HTTPS video_url and a Business/Creator account linked to a Facebook Page.",
    ),
    "tiktok": PlatformCapability(
        platform="tiktok",
        display_name="TikTok",
        headless_api_available=True,
        required_scopes=("video.publish",),
        max_duration_seconds=600,
        min_duration_seconds=3,
        max_file_size_mb=4096,
        recommended_aspect_ratios=("9:16",),
        notes="Uses TikTok Content Posting API FILE_UPLOAD; unaudited apps are restricted to private (SELF_ONLY) posts.",
    ),
    "twitter_x": PlatformCapability(
        platform="twitter_x",
        display_name="X (Twitter)",
        headless_api_available=True,
        required_scopes=("tweet.read", "tweet.write", "users.read", "media", "offline.access"),
        max_duration_seconds=140,
        min_duration_seconds=1,
        max_file_size_mb=512,
        recommended_aspect_ratios=("16:9", "1:1", "9:16"),
        notes="Uses X API v2 chunked media upload (initialize/append/finalize + STATUS) + POST /2/tweets.",
    ),
    "snapchat": PlatformCapability(
        platform="snapchat",
        display_name="Snapchat",
        headless_api_available=False,
        required_scopes=(),
        max_duration_seconds=60,
        min_duration_seconds=1,
        max_file_size_mb=1024,
        recommended_aspect_ratios=("9:16",),
        notes="No public headless organic publishing API (Marketing API is Ads-only; Creative Kit requires mobile client interaction). Manual fallback provided.",
    ),
}


@dataclass(frozen=True)
class SocialPublishRequest:
    platform: str
    account_id: str
    access_token: str
    video_path: Path
    caption: str
    title: str = ""
    public_video_url: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SocialPublishResult:
    platform: str
    status: str  # "PUBLISHED" | "MANUAL_REQUIRED"
    platform_post_id: str = ""
    platform_post_url: str = ""
    warnings: tuple[str, ...] = ()
    manual_instructions: str = ""


class SocialPublisher(Protocol):
    platform: str

    def publish_video(self, req: SocialPublishRequest) -> SocialPublishResult: ...
