"""Platform-specific video compatibility validation before social publishing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from video.composer import ProbeResult
from video.social.base import PLATFORM_CAPABILITIES


@dataclass(frozen=True)
class CompatibilityReport:
    platform: str
    compatible: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)
    errors: tuple[str, ...] = field(default_factory=tuple)
    recommended_aspect_ratio: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _aspect_label(width: int, height: int) -> str:
    if width <= 0 or height <= 0:
        return "unknown"
    ratio = width / float(height)
    if abs(ratio - 1.0) < 0.08:
        return "1:1"
    if ratio < 0.85:
        return "9:16"
    return "16:9"


def validate_video_for_platform(
    platform: str,
    probe: ProbeResult,
    *,
    has_public_url: bool = False,
) -> CompatibilityReport:
    """
    Validate MP4 codec, dimensions, aspect ratio, duration, file size, and platform rules
    without modifying the original composed video.
    """
    if platform not in PLATFORM_CAPABILITIES:
        return CompatibilityReport(
            platform=platform,
            compatible=False,
            errors=(f"Unsupported social platform: {platform}",),
        )

    cap = PLATFORM_CAPABILITIES[platform]
    errors: list[str] = []
    warnings: list[str] = []

    if not cap.headless_api_available:
        warnings.append(cap.notes)
        return CompatibilityReport(
            platform=platform,
            compatible=True,
            warnings=tuple(warnings),
            errors=(),
            recommended_aspect_ratio=cap.recommended_aspect_ratios[0],
        )

    if probe.video_codec.lower() not in ("h264", "avc1", "hevc", "h265"):
        errors.append(f"Unsupported video codec '{probe.video_codec}'; H.264 MP4 is required.")

    if probe.duration_seconds < cap.min_duration_seconds:
        errors.append(
            f"Video duration {probe.duration_seconds}s is below {cap.display_name} minimum ({cap.min_duration_seconds}s)."
        )
    if probe.duration_seconds > cap.max_duration_seconds:
        errors.append(
            f"Video duration {probe.duration_seconds}s exceeds {cap.display_name} limit ({cap.max_duration_seconds}s)."
        )

    size_mb = probe.size_bytes / (1024 * 1024)
    if size_mb > cap.max_file_size_mb:
        errors.append(
            f"File size {size_mb:.1f} MB exceeds {cap.display_name} limit ({cap.max_file_size_mb} MB)."
        )

    aspect = _aspect_label(probe.width, probe.height)
    if aspect not in cap.recommended_aspect_ratios:
        warnings.append(
            f"Video aspect {aspect} ({probe.width}x{probe.height}) is not optimal for {cap.display_name}; "
            f"recommended: {', '.join(cap.recommended_aspect_ratios)}."
        )

    if not probe.has_audio and platform in ("instagram_reels", "tiktok"):
        warnings.append(f"{cap.display_name} performs best with an audio track (AAC).")

    if cap.requires_public_video_url and not has_public_url:
        errors.append(
            f"{cap.display_name} requires a publicly accessible HTTPS video_url (not a private localhost path)."
        )

    return CompatibilityReport(
        platform=platform,
        compatible=len(errors) == 0,
        warnings=tuple(warnings),
        errors=tuple(errors),
        recommended_aspect_ratio=cap.recommended_aspect_ratios[0],
    )
