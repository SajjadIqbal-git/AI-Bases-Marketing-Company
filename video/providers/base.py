"""Provider-independent video generation interfaces and normalized data contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from video.pricing import CostEstimate


class VideoProviderError(Exception):
    """Base error raised by any video generation provider."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "provider_error",
        retryable: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.status_code = status_code


class VideoValidationError(VideoProviderError):
    """Raised when request inputs fail schema or capability validation."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="validation_error", retryable=False, status_code=400)


class VideoAuthError(VideoProviderError):
    """Raised when provider credentials are missing or rejected."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="auth_error", retryable=False, status_code=401)


class VideoRateLimitError(VideoProviderError):
    """Raised when provider rate limits or quotas are exceeded."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="rate_limit", retryable=True, status_code=429)


class VideoTimeoutError(VideoProviderError):
    """Raised when a provider network call or download times out."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="timeout", retryable=True, status_code=504)


@dataclass(frozen=True)
class ProviderCapabilities:
    provider: str
    model: str
    mode: str  # "text_to_video" | "image_to_video"
    supported_durations: tuple[int, ...]
    default_duration: int
    supported_resolutions: tuple[str, ...]
    default_resolution: str
    supported_aspect_ratios: tuple[str, ...]
    inherits_image_aspect_ratio: bool = False
    supports_end_image: bool = False
    supports_cancel: bool = True
    max_prompt_length: int = 2000


@dataclass(frozen=True)
class TextToVideoRequest:
    model: str
    prompt: str
    duration: int | None = None
    resolution: str | None = None
    aspect_ratio: str = "16:9"
    seed: int | None = None
    prompt_enhance: bool = False
    approved: bool = False
    max_spend_usd: float | None = None


@dataclass(frozen=True)
class ImageToVideoRequest:
    model: str
    prompt: str
    image_bytes: bytes | None = None
    image_filename: str = "input.png"
    image_content_type: str = "image/png"
    image_url: str | None = None
    end_image_url: str | None = None
    duration: int | None = None
    resolution: str | None = None
    seed: int | None = None
    prompt_enhance: bool = True
    approved: bool = False
    max_spend_usd: float | None = None


@dataclass(frozen=True)
class TalkingAvatarRequest:
    model: str
    prompt: str
    image_bytes: bytes | None = None
    image_content_type: str = "image/png"
    image_url: str | None = None
    audio_bytes: bytes | None = None
    audio_content_type: str = "audio/wav"
    audio_url: str | None = None
    duration: int | None = None
    resolution: str | None = None
    approved: bool = False
    max_spend_usd: float | None = None


@dataclass(frozen=True)
class ProviderJobSubmission:
    provider: str
    model: str
    request_id: str
    status: str
    estimated_cost: CostEstimate
    uploaded_input_urls: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProviderJobStatus:
    provider: str
    model: str
    request_id: str
    state: str  # "queued" | "generating" | "completed" | "failed" | "cancelled"
    queue_position: int | None = None
    logs: tuple[str, ...] = ()
    error_message: str | None = None


@dataclass(frozen=True)
class ProviderJobResult:
    provider: str
    model: str
    request_id: str
    video_url: str
    content_type: str = "video/mp4"
    width: int | None = None
    height: int | None = None
    duration_seconds: float | None = None
    file_size_bytes: int | None = None
    actual_cost_usd: float | None = None
    provider_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DownloadResult:
    local_path: Path
    size_bytes: int
    content_type: str


@dataclass(frozen=True)
class CleanupReport:
    attempted_urls: tuple[str, ...]
    deleted_urls: tuple[str, ...]
    failed_urls: dict[str, str] = field(default_factory=dict)

    @property
    def all_deleted(self) -> bool:
        return len(self.deleted_urls) == len(self.attempted_urls) and not self.failed_urls


class VideoProvider(Protocol):
    """Abstract interface that all video generation provider adapters must implement."""

    name: str

    def get_capabilities(self, model: str) -> ProviderCapabilities: ...

    def estimate_cost(
        self,
        model: str,
        *,
        resolution: str | None = None,
        duration: int | None = None,
        scene_count: int = 1,
        max_spend_usd: float | None = None,
    ) -> CostEstimate: ...

    def submit_text_to_video(self, req: TextToVideoRequest) -> ProviderJobSubmission: ...

    def submit_image_to_video(self, req: ImageToVideoRequest) -> ProviderJobSubmission: ...

    def get_job_status(self, model: str, request_id: str) -> ProviderJobStatus: ...

    def get_job_result(self, model: str, request_id: str) -> ProviderJobResult: ...

    def cancel_job(self, model: str, request_id: str) -> bool: ...

    def download_result(self, result: ProviderJobResult, dest_path: Path) -> DownloadResult: ...

    def cleanup_provider_media(self, urls: list[str] | tuple[str, ...]) -> CleanupReport: ...
