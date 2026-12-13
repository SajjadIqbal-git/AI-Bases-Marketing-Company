"""Video generation provider adapters."""

from video.providers.base import (
    CleanupReport,
    DownloadResult,
    ImageToVideoRequest,
    ProviderCapabilities,
    ProviderJobResult,
    ProviderJobStatus,
    ProviderJobSubmission,
    TalkingAvatarRequest,
    TextToVideoRequest,
    VideoAuthError,
    VideoProvider,
    VideoProviderError,
    VideoRateLimitError,
    VideoTimeoutError,
    VideoValidationError,
)
from video.providers.fal_provider import FalVideoProvider

__all__ = [
    "CleanupReport",
    "DownloadResult",
    "FalVideoProvider",
    "ImageToVideoRequest",
    "ProviderCapabilities",
    "ProviderJobResult",
    "ProviderJobStatus",
    "ProviderJobSubmission",
    "TalkingAvatarRequest",
    "TextToVideoRequest",
    "VideoAuthError",
    "VideoProvider",
    "VideoProviderError",
    "VideoRateLimitError",
    "VideoTimeoutError",
    "VideoValidationError",
]
