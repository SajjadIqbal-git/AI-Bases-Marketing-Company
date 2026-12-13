"""Multi-platform social video publishing package."""

from video.social.base import (
    PLATFORM_CAPABILITIES,
    PlatformCapability,
    SocialAuthError,
    SocialPublishRequest,
    SocialPublishResult,
    SocialPublishingError,
)
from video.social.compatibility import CompatibilityReport, validate_video_for_platform
from video.social.service import (
    check_publish_compatibility,
    list_company_platforms,
    list_job_publications,
    publish_video_to_platforms,
    save_social_connection,
)

__all__ = [
    "CompatibilityReport",
    "PLATFORM_CAPABILITIES",
    "PlatformCapability",
    "SocialAuthError",
    "SocialPublishRequest",
    "SocialPublishResult",
    "SocialPublishingError",
    "check_publish_compatibility",
    "list_company_platforms",
    "list_job_publications",
    "publish_video_to_platforms",
    "save_social_connection",
    "validate_video_for_platform",
]
