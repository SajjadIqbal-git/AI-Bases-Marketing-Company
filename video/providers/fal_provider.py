"""Isolated fal.ai video generation provider adapter."""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import httpx

from video.pricing import CostEstimate, PricingError, estimate_cost, validate_spend_limit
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
    VideoProviderError,
    VideoRateLimitError,
    VideoTimeoutError,
    VideoValidationError,
)

logger = logging.getLogger("postroom.video.fal")

H3_T2V_MODEL = "minimax/h3-max-turbo/text-to-video"
H3_I2V_MODEL = "minimax/h3-max-turbo/image-to-video"
HAILUO02_I2V_MODEL = "fal-ai/minimax/hailuo-02/standard/image-to-video"
LTX_T2V_MODEL = "fal-ai/ltx-video"
KLING_AVATAR_MODEL = "fal-ai/kling-video/ai-avatar/v2/standard"
KLING_AVATAR_PRO_MODEL = "fal-ai/kling-video/ai-avatar/v2/pro"
# MiniMax H3 Max Lip Sync: photo + audio -> talking presenter. Renders in ~20 s (Kling: ~3-4 min).
# Inputs: image_url, audio_url (>= 5 s), resolution. No prompt; output length == audio length.
H3_LIPSYNC_MODEL = "minimax/h3-max/lip-sync/image-to-video"
H3_LIPSYNC_MIN_AUDIO_SECONDS = 5.0
TALKING_AVATAR_MODELS = (H3_LIPSYNC_MODEL, KLING_AVATAR_MODEL, KLING_AVATAR_PRO_MODEL)
# Models whose output is exactly as long as the audio (no 5/10/15 s duration buckets).
AUDIO_LENGTH_AVATAR_MODELS = (H3_LIPSYNC_MODEL,)

FAL_STORAGE_DELETE_URL = "https://rest.fal.ai/storage/files/delete"
MAX_IMAGE_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB per Hailuo-02 / fal media limits
MAX_INLINE_AUDIO_BYTES = 1024 * 1024  # ~60 s of 128 kbps MP3; larger audio goes through fal storage
ALLOWED_IMAGE_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/gif",
    "image/avif",
    "image/heic",
}

CAPABILITIES: dict[str, ProviderCapabilities] = {
    H3_T2V_MODEL: ProviderCapabilities(
        provider="fal",
        model=H3_T2V_MODEL,
        mode="text_to_video",
        supported_durations=tuple(range(5, 16)),
        default_duration=5,
        supported_resolutions=("480P", "768P", "1080P"),
        default_resolution="768P",
        supported_aspect_ratios=("16:9", "9:16", "1:1", "4:3", "3:4", "21:9"),
        inherits_image_aspect_ratio=False,
        supports_end_image=False,
        supports_cancel=True,
    ),
    H3_I2V_MODEL: ProviderCapabilities(
        provider="fal",
        model=H3_I2V_MODEL,
        mode="image_to_video",
        supported_durations=tuple(range(5, 16)),
        default_duration=5,
        supported_resolutions=("480P", "768P", "1080P"),
        default_resolution="768P",
        supported_aspect_ratios=(),
        inherits_image_aspect_ratio=True,
        supports_end_image=True,
        supports_cancel=True,
    ),
    HAILUO02_I2V_MODEL: ProviderCapabilities(
        provider="fal",
        model=HAILUO02_I2V_MODEL,
        mode="image_to_video",
        supported_durations=(6, 10),
        default_duration=6,
        supported_resolutions=("512P", "768P"),
        default_resolution="768P",
        supported_aspect_ratios=(),
        inherits_image_aspect_ratio=True,
        supports_end_image=True,
        supports_cancel=True,
    ),
    LTX_T2V_MODEL: ProviderCapabilities(
        provider="fal",
        model=LTX_T2V_MODEL,
        mode="text_to_video",
        supported_durations=(5,),
        default_duration=5,
        supported_resolutions=("480P", "720P"),
        default_resolution="720P",
        supported_aspect_ratios=("16:9", "9:16", "1:1"),
        inherits_image_aspect_ratio=False,
        supports_end_image=False,
        supports_cancel=True,
    ),
    KLING_AVATAR_MODEL: ProviderCapabilities(
        provider="fal",
        model=KLING_AVATAR_MODEL,
        mode="talking_avatar",
        supported_durations=(5, 10, 15),
        default_duration=5,
        supported_resolutions=("720P",),
        default_resolution="720P",
        supported_aspect_ratios=("16:9", "9:16", "1:1"),
        inherits_image_aspect_ratio=True,
        supports_end_image=False,
        supports_cancel=True,
    ),
    H3_LIPSYNC_MODEL: ProviderCapabilities(
        provider="fal",
        model=H3_LIPSYNC_MODEL,
        mode="talking_avatar",
        # Output length == audio length (billed per second), so any whole-second length is valid.
        supported_durations=tuple(range(5, 61)),
        default_duration=5,
        supported_resolutions=("480P", "768P", "1080P"),
        default_resolution="768P",
        supported_aspect_ratios=("16:9", "9:16", "1:1"),
        inherits_image_aspect_ratio=True,
        supports_end_image=False,
        supports_cancel=True,
    ),
    KLING_AVATAR_PRO_MODEL: ProviderCapabilities(
        provider="fal",
        model=KLING_AVATAR_PRO_MODEL,
        mode="talking_avatar",
        supported_durations=(5, 10, 15),
        default_duration=5,
        supported_resolutions=("720P",),
        default_resolution="720P",
        supported_aspect_ratios=("16:9", "9:16", "1:1"),
        inherits_image_aspect_ratio=True,
        supports_end_image=False,
        supports_cancel=True,
    ),
}


def _lifecycle_ttl_seconds() -> int:
    raw = os.getenv("FAL_OBJECT_TTL_SECONDS", "86400").strip()
    try:
        return max(300, int(raw))
    except ValueError:
        return 86400


def _lifecycle_header() -> dict[str, str]:
    pref = {
        "expiration_duration_seconds": _lifecycle_ttl_seconds(),
        "initial_acl": {"default": "allow"},
    }
    return {"X-Fal-Object-Lifecycle-Preference": json.dumps(pref)}


def _normalize_resolution(value: str | None, supported: tuple[str, ...], default: str) -> str:
    if not value:
        return default
    clean = value.strip()
    for option in supported:
        if option.lower() == clean.lower():
            return option
    raise VideoValidationError(
        f"Unsupported resolution '{value}'. Allowed: {', '.join(supported)}"
    )


def _validate_prompt(prompt: str, max_len: int) -> str:
    clean = (prompt or "").strip()
    if not clean:
        raise VideoValidationError("Video prompt must not be empty.")
    if len(clean) > max_len:
        raise VideoValidationError(f"Video prompt exceeds {max_len} characters.")
    return clean


def _validate_image_input(req: ImageToVideoRequest) -> None:
    if not req.image_url and not req.image_bytes:
        raise VideoValidationError("Image-to-video requires either image_bytes or image_url.")
    if req.image_bytes is not None:
        if len(req.image_bytes) == 0:
            raise VideoValidationError("Input image bytes cannot be empty.")
        if len(req.image_bytes) > MAX_IMAGE_UPLOAD_BYTES:
            raise VideoValidationError("Input image exceeds 20 MB limit.")
        ctype = (req.image_content_type or "").strip().lower()
        if ctype not in ALLOWED_IMAGE_CONTENT_TYPES:
            raise VideoValidationError(f"Unsupported image content type: {ctype}")


def _map_fal_exception(exc: Exception) -> VideoProviderError:
    if isinstance(exc, VideoProviderError):
        return exc
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return VideoTimeoutError(f"fal.ai request timed out: {exc}")
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code in (401, 403):
            return VideoAuthError("fal.ai rejected credentials (check FAL_KEY).")
        if code == 429:
            return VideoRateLimitError("fal.ai rate limit or quota exceeded.")
        if code == 422 or 400 <= code < 500:
            return VideoValidationError(f"fal.ai rejected request ({code}): {exc.response.text[:300]}")
        return VideoProviderError(
            f"fal.ai server error ({code})",
            code="server_error",
            retryable=True,
            status_code=code,
        )
    msg = str(exc)
    low = msg.lower()
    if "401" in low or "unauthorized" in low or "invalid key" in low:
        return VideoAuthError("fal.ai rejected credentials (check FAL_KEY).")
    if "429" in low or "rate limit" in low:
        return VideoRateLimitError("fal.ai rate limit exceeded.")
    if "timeout" in low or "timed out" in low:
        return VideoTimeoutError(f"fal.ai request timed out: {msg}")
    return VideoProviderError(f"fal.ai error: {msg}", retryable=False)


class FalVideoProvider:
    """Provider adapter for fal.ai queue-based video generation."""

    name = "fal"

    def __init__(self, api_key: str | None = None, client_module: Any | None = None) -> None:
        self._explicit_api_key = (api_key or "").strip() or None
        self._client_module = client_module

    def _require_api_key(self) -> str:
        key = self._explicit_api_key or os.getenv("FAL_KEY", "").strip()
        if not key:
            raise VideoAuthError("FAL_KEY is not set in environment variables.")
        return key

    def _sdk(self) -> Any:
        if self._client_module is not None:
            return self._client_module
        try:
            import fal_client  # type: ignore[import-not-found]
        except ImportError as exc:
            raise VideoProviderError(
                "fal-client package is not installed in the active Python environment.",
                code="missing_dependency",
            ) from exc
        return fal_client

    def get_capabilities(self, model: str) -> ProviderCapabilities:
        if model not in CAPABILITIES:
            raise VideoValidationError(f"Unsupported fal.ai video model: {model}")
        return CAPABILITIES[model]

    def estimate_cost(
        self,
        model: str,
        *,
        resolution: str | None = None,
        duration: int | None = None,
        scene_count: int = 1,
        max_spend_usd: float | None = None,
    ) -> CostEstimate:
        caps = self.get_capabilities(model)
        dur = duration if duration is not None else caps.default_duration
        res = _normalize_resolution(resolution, caps.supported_resolutions, caps.default_resolution)
        if dur not in caps.supported_durations:
            raise VideoValidationError(
                f"Unsupported duration {dur}s for {model}. Allowed: {caps.supported_durations}"
            )
        try:
            return estimate_cost(
                model,
                resolution=res,
                duration_seconds=float(dur),
                scene_count=scene_count,
                max_spend_usd=max_spend_usd,
            )
        except PricingError as exc:
            raise VideoValidationError(str(exc)) from exc

    # --- Endpoint-specific request builders ---

    def build_h3_t2v_payload(self, req: TextToVideoRequest) -> dict[str, Any]:
        caps = self.get_capabilities(H3_T2V_MODEL)
        prompt = _validate_prompt(req.prompt, caps.max_prompt_length)
        duration = req.duration if req.duration is not None else caps.default_duration
        if duration not in caps.supported_durations:
            raise VideoValidationError(
                f"Unsupported duration {duration}s for {H3_T2V_MODEL}. Allowed: 5-15s."
            )
        resolution = _normalize_resolution(
            req.resolution, caps.supported_resolutions, caps.default_resolution
        )
        aspect = (req.aspect_ratio or "16:9").strip()
        if aspect not in caps.supported_aspect_ratios:
            raise VideoValidationError(
                f"Unsupported aspect ratio '{aspect}' for {H3_T2V_MODEL}. "
                f"Allowed: {', '.join(caps.supported_aspect_ratios)}"
            )
        payload: dict[str, Any] = {
            "prompt": prompt,
            "duration": duration,
            "resolution": resolution,
            "aspect_ratio": aspect,
            "prompt_expansion_mode": "enabled" if req.prompt_enhance else "disabled",
            "enable_safety_checker": True,
            "sync_mode": False,
        }
        if req.seed is not None:
            payload["seed"] = int(req.seed)
        return payload

    def build_h3_i2v_payload(self, req: ImageToVideoRequest, image_url: str) -> dict[str, Any]:
        caps = self.get_capabilities(H3_I2V_MODEL)
        prompt = _validate_prompt(req.prompt, caps.max_prompt_length)
        duration = req.duration if req.duration is not None else caps.default_duration
        if duration not in caps.supported_durations:
            raise VideoValidationError(
                f"Unsupported duration {duration}s for {H3_I2V_MODEL}. Allowed: 5-15s."
            )
        resolution = _normalize_resolution(
            req.resolution, caps.supported_resolutions, caps.default_resolution
        )
        payload: dict[str, Any] = {
            "prompt": prompt,
            "image_url": image_url,
            "duration": duration,
            "resolution": resolution,
            "prompt_expansion_mode": "enabled" if req.prompt_enhance else "disabled",
            "enable_safety_checker": True,
            "sync_mode": False,
        }
        if req.end_image_url:
            payload["end_image_url"] = req.end_image_url
        if req.seed is not None:
            payload["seed"] = int(req.seed)
        return payload

    def build_hailuo02_i2v_payload(
        self,
        req: ImageToVideoRequest,
        image_url: str,
    ) -> dict[str, Any]:
        caps = self.get_capabilities(HAILUO02_I2V_MODEL)
        prompt = _validate_prompt(req.prompt, caps.max_prompt_length)
        duration = req.duration if req.duration is not None else caps.default_duration
        if duration not in caps.supported_durations:
            raise VideoValidationError(
                f"Unsupported duration {duration}s for {HAILUO02_I2V_MODEL}. Allowed: {caps.supported_durations}"
            )
        resolution = _normalize_resolution(
            req.resolution, caps.supported_resolutions, caps.default_resolution
        )
        payload: dict[str, Any] = {
            "prompt": prompt,
            "image_url": image_url,
            "duration": str(duration),
            "resolution": resolution,
            "prompt_optimizer": bool(req.prompt_enhance),
        }
        if req.end_image_url:
            payload["end_image_url"] = req.end_image_url
        return payload

    def build_ltx_t2v_payload(self, req: TextToVideoRequest) -> dict[str, Any]:
        caps = self.get_capabilities(LTX_T2V_MODEL)
        prompt = _validate_prompt(req.prompt, caps.max_prompt_length)
        duration = req.duration if req.duration is not None else caps.default_duration
        if duration not in caps.supported_durations:
            raise VideoValidationError(
                f"Unsupported duration {duration}s for {LTX_T2V_MODEL}. Allowed: {caps.supported_durations}"
            )
        resolution = _normalize_resolution(
            req.resolution, caps.supported_resolutions, caps.default_resolution
        )
        aspect = (req.aspect_ratio or "16:9").strip()
        if aspect not in caps.supported_aspect_ratios:
            raise VideoValidationError(
                f"Unsupported aspect ratio '{aspect}' for {LTX_T2V_MODEL}. "
                f"Allowed: {', '.join(caps.supported_aspect_ratios)}"
            )
        payload: dict[str, Any] = {
            "prompt": prompt,
            "aspect_ratio": aspect,
            "num_frames": 121,
            "frame_rate": 24,
            "resolution": resolution.lower(),
            "expand_prompt": bool(req.prompt_enhance),
        }
        if req.seed is not None:
            payload["seed"] = int(req.seed)
        return payload

    def build_kling_avatar_payload(
        self,
        req: TalkingAvatarRequest,
        image_url: str,
        audio_url: str,
    ) -> dict[str, Any]:
        caps = self.get_capabilities(req.model if req.model in TALKING_AVATAR_MODELS else KLING_AVATAR_MODEL)
        if req.model == H3_LIPSYNC_MODEL:
            wanted = (req.resolution or "").strip().upper()
            res = wanted if wanted in caps.supported_resolutions else caps.default_resolution
            # enable_transcription (default on) guides mouth shapes from the words; leave it on for speech.
            return {"image_url": image_url, "audio_url": audio_url, "resolution": res}
        prompt = _validate_prompt(req.prompt, caps.max_prompt_length)
        return {
            "image_url": image_url,
            "audio_url": audio_url,
            "prompt": prompt,
        }

    def _upload_bytes(self, data: bytes, content_type: str) -> str:
        key = self._require_api_key()
        sdk = self._sdk()
        os.environ.setdefault("FAL_KEY", key)
        lifecycle: Any = None
        try:
            from fal_client.client import StorageACL, StorageSettings  # type: ignore[import-not-found]

            lifecycle = StorageSettings(
                expires_in=_lifecycle_ttl_seconds(),
                initial_acl=StorageACL(default="allow"),
            )
        except Exception:  # noqa: BLE001
            lifecycle = None
        try:
            try:
                if lifecycle is not None:
                    url = sdk.upload(data, content_type=content_type, lifecycle=lifecycle)
                else:
                    url = sdk.upload(data, content_type=content_type)
            except TypeError:
                url = sdk.upload(data, content_type=content_type)
        except Exception as exc:  # noqa: BLE001
            raise _map_fal_exception(exc) from exc
        if not isinstance(url, str) or not url.startswith("http"):
            raise VideoProviderError("fal.ai upload did not return a valid URL.")
        return url

    def upload_media(self, data: bytes, content_type: str) -> str:
        """Upload once, reuse the URL across several requests (e.g. one portrait for N avatar chunks)."""
        if content_type.startswith("image/") and len(data) > MAX_IMAGE_UPLOAD_BYTES:
            raise VideoValidationError("Image exceeds 20 MB upload limit.")
        return self._upload_bytes(data, content_type)

    def _upload_image_bytes(self, data: bytes, content_type: str) -> str:
        return self._upload_bytes(data, content_type)

    def _submit_queue(self, model: str, payload: dict[str, Any]) -> str:
        key = self._require_api_key()
        sdk = self._sdk()
        os.environ.setdefault("FAL_KEY", key)
        try:
            try:
                handler = sdk.submit(model, arguments=payload, headers=_lifecycle_header())
            except TypeError:
                handler = sdk.submit(model, arguments=payload)
        except Exception as exc:  # noqa: BLE001
            raise _map_fal_exception(exc) from exc
        request_id = getattr(handler, "request_id", None)
        if not request_id:
            raise VideoProviderError("fal.ai submit did not return a request_id.")
        return str(request_id)

    def submit_text_to_video(self, req: TextToVideoRequest) -> ProviderJobSubmission:
        if req.model == H3_T2V_MODEL:
            payload = self.build_h3_t2v_payload(req)
            dur_val = int(payload["duration"])
            res_val = str(payload["resolution"])
        elif req.model == LTX_T2V_MODEL:
            payload = self.build_ltx_t2v_payload(req)
            dur_val = 5
            res_val = _normalize_resolution(req.resolution, ("480P", "720P"), "720P")
        else:
            raise VideoValidationError(f"Model '{req.model}' does not support text-to-video.")
        estimate = self.estimate_cost(
            req.model,
            resolution=res_val,
            duration=dur_val,
            max_spend_usd=req.max_spend_usd,
        )
        validate_spend_limit(estimate, approved=req.approved)
        request_id = self._submit_queue(req.model, payload)
        logger.info("Submitted fal T2V job model=%s request_id=%s", req.model, request_id)
        return ProviderJobSubmission(
            provider=self.name,
            model=req.model,
            request_id=request_id,
            status="queued",
            estimated_cost=estimate,
        )

    def submit_talking_avatar(self, req: TalkingAvatarRequest) -> ProviderJobSubmission:
        if req.model not in TALKING_AVATAR_MODELS:
            raise VideoValidationError(f"Model '{req.model}' does not support talking_avatar.")
        if not req.image_url and not req.image_bytes:
            raise VideoValidationError("Talking avatar requires a character image.")
        if not req.audio_url and not req.audio_bytes:
            raise VideoValidationError("Talking avatar requires voiceover audio.")
        if req.image_bytes is not None and len(req.image_bytes) > MAX_IMAGE_UPLOAD_BYTES:
            raise VideoValidationError("Character image exceeds 20 MB upload limit.")

        caps = self.get_capabilities(req.model)
        dur = req.duration if req.duration is not None else caps.default_duration
        wanted = (req.resolution or "").strip().upper()
        # Avatar models each support different tiers; fall back to the model default instead of failing a job.
        res = wanted if wanted in caps.supported_resolutions else caps.default_resolution
        estimate = self.estimate_cost(
            req.model,
            resolution=res,
            duration=dur,
            max_spend_usd=req.max_spend_usd,
        )
        # Validate approval & spend limit BEFORE uploading any media to fal CDN.
        validate_spend_limit(estimate, approved=req.approved)

        uploaded_urls: list[str] = []
        image_url = req.image_url
        if not image_url and req.image_bytes is not None:
            image_url = self._upload_bytes(req.image_bytes, req.image_content_type)
            uploaded_urls.append(image_url)
        audio_url = req.audio_url
        if not audio_url and req.audio_bytes is not None:
            if len(req.audio_bytes) <= MAX_INLINE_AUDIO_BYTES:
                # Inline the (small MP3) voiceover: a fal storage upload costs 3-6 s of latency regardless of size.
                audio_url = f"data:{req.audio_content_type};base64," + base64.b64encode(req.audio_bytes).decode("ascii")
            else:
                audio_url = self._upload_bytes(req.audio_bytes, req.audio_content_type)
                uploaded_urls.append(audio_url)
        assert image_url is not None and audio_url is not None

        payload = self.build_kling_avatar_payload(req, image_url, audio_url)
        request_id = self._submit_queue(req.model, payload)
        logger.info("Submitted fal talking_avatar job model=%s request_id=%s", req.model, request_id)
        return ProviderJobSubmission(
            provider=self.name,
            model=req.model,
            request_id=request_id,
            status="queued",
            estimated_cost=estimate,
            uploaded_input_urls=tuple(uploaded_urls),
        )

    def submit_image_to_video(self, req: ImageToVideoRequest) -> ProviderJobSubmission:
        if req.model not in (H3_I2V_MODEL, HAILUO02_I2V_MODEL):
            raise VideoValidationError(f"Model '{req.model}' does not support image-to-video.")
        _validate_image_input(req)
        caps = self.get_capabilities(req.model)
        dur = req.duration if req.duration is not None else caps.default_duration
        res = _normalize_resolution(req.resolution, caps.supported_resolutions, caps.default_resolution)
        estimate = self.estimate_cost(
            req.model,
            resolution=res,
            duration=dur,
            max_spend_usd=req.max_spend_usd,
        )
        # Validate approval & spend limit BEFORE uploading any media to fal CDN.
        validate_spend_limit(estimate, approved=req.approved)

        uploaded_urls: list[str] = []
        image_url = req.image_url
        if not image_url and req.image_bytes is not None:
            image_url = self._upload_image_bytes(req.image_bytes, req.image_content_type)
            uploaded_urls.append(image_url)
        assert image_url is not None

        if req.model == H3_I2V_MODEL:
            payload = self.build_h3_i2v_payload(req, image_url)
        else:
            payload = self.build_hailuo02_i2v_payload(req, image_url)

        request_id = self._submit_queue(req.model, payload)
        logger.info("Submitted fal I2V job model=%s request_id=%s", req.model, request_id)
        return ProviderJobSubmission(
            provider=self.name,
            model=req.model,
            request_id=request_id,
            status="queued",
            estimated_cost=estimate,
            uploaded_input_urls=tuple(uploaded_urls),
        )

    def get_job_status(self, model: str, request_id: str) -> ProviderJobStatus:
        self.get_capabilities(model)
        key = self._require_api_key()
        sdk = self._sdk()
        os.environ.setdefault("FAL_KEY", key)
        try:
            raw = sdk.status(model, request_id, with_logs=True)
        except Exception as exc:  # noqa: BLE001
            raise _map_fal_exception(exc) from exc

        cls_name = type(raw).__name__
        raw_status = str(getattr(raw, "status", cls_name)).upper()
        logs_raw = getattr(raw, "logs", None) or []
        logs = tuple(
            str(entry.get("message", entry) if isinstance(entry, dict) else entry)
            for entry in logs_raw
        )
        queue_pos = getattr(raw, "position", None)

        if cls_name == "Completed" or "COMPLETED" in raw_status:
            state = "completed"
        elif cls_name == "InProgress" or "IN_PROGRESS" in raw_status:
            state = "generating"
        elif "CANCEL" in raw_status:
            state = "cancelled"
        elif "FAIL" in raw_status or "ERROR" in raw_status:
            state = "failed"
        else:
            state = "queued"

        return ProviderJobStatus(
            provider=self.name,
            model=model,
            request_id=request_id,
            state=state,
            queue_position=int(queue_pos) if queue_pos is not None else None,
            logs=logs,
        )

    def get_job_result(self, model: str, request_id: str) -> ProviderJobResult:
        self.get_capabilities(model)
        key = self._require_api_key()
        sdk = self._sdk()
        os.environ.setdefault("FAL_KEY", key)
        try:
            payload = sdk.result(model, request_id)
        except Exception as exc:  # noqa: BLE001
            raise _map_fal_exception(exc) from exc

        if not isinstance(payload, dict):
            raise VideoProviderError("fal.ai result payload was not a JSON object.")

        video_obj = payload.get("video") if isinstance(payload.get("video"), dict) else {}
        video_url = str(video_obj.get("url") or payload.get("video_url") or "").strip()
        if not video_url:
            raise VideoProviderError("fal.ai result did not contain a video URL.")

        return ProviderJobResult(
            provider=self.name,
            model=model,
            request_id=request_id,
            video_url=video_url,
            content_type=str(video_obj.get("content_type") or "video/mp4"),
            width=int(video_obj["width"]) if video_obj.get("width") is not None else None,
            height=int(video_obj["height"]) if video_obj.get("height") is not None else None,
            duration_seconds=(
                float(video_obj["duration"]) if video_obj.get("duration") is not None else None
            ),
            file_size_bytes=(
                int(video_obj["file_size"]) if video_obj.get("file_size") is not None else None
            ),
            provider_metadata={"has_video": True},
        )

    def cancel_job(self, model: str, request_id: str) -> bool:
        self.get_capabilities(model)
        key = self._require_api_key()
        sdk = self._sdk()
        os.environ.setdefault("FAL_KEY", key)
        try:
            sdk.cancel(model, request_id)
            logger.info("Cancelled fal job model=%s request_id=%s", model, request_id)
            return True
        except Exception as exc:  # noqa: BLE001
            raise _map_fal_exception(exc) from exc

    def download_result(
        self,
        result: ProviderJobResult,
        dest_path: Path,
        *,
        max_bytes: int = 250 * 1024 * 1024,
    ) -> DownloadResult:
        if not result.video_url.startswith("http"):
            raise VideoValidationError("Invalid video URL for download.")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
        total = 0
        try:
            with httpx.stream("GET", result.video_url, timeout=120.0, follow_redirects=True) as resp:
                resp.raise_for_status()
                ctype = resp.headers.get("content-type", result.content_type)
                with open(tmp_path, "wb") as handle:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        total += len(chunk)
                        if total > max_bytes:
                            raise VideoProviderError(
                                f"Downloaded video exceeds max allowed size ({max_bytes} bytes)."
                            )
                        handle.write(chunk)
            if total == 0:
                raise VideoProviderError("Downloaded video file was empty.")
            tmp_path.replace(dest_path)
            return DownloadResult(local_path=dest_path, size_bytes=total, content_type=ctype)
        except Exception as exc:  # noqa: BLE001
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise _map_fal_exception(exc) from exc

    def cleanup_provider_media(
        self,
        urls: list[str] | tuple[str, ...],
        *,
        max_retries: int = 2,
    ) -> CleanupReport:
        """Delete uploaded or generated fal CDN files; only report deleted when confirmed."""
        clean_urls = tuple(u.strip() for u in urls if u and u.strip())
        if not clean_urls:
            return CleanupReport(attempted_urls=(), deleted_urls=(), failed_urls={})

        key = self._require_api_key()
        deleted: list[str] = []
        failed: dict[str, str] = {}

        with httpx.Client(timeout=20.0) as client:
            for url in clean_urls:
                last_err = "unknown error"
                confirmed = False
                for attempt in range(1, max_retries + 2):
                    try:
                        resp = client.post(
                            FAL_STORAGE_DELETE_URL,
                            headers={
                                "Authorization": f"Key {key}",
                                "Content-Type": "application/json",
                            },
                            json={"file_url": url},
                        )
                        if 200 <= resp.status_code < 300:
                            confirmed = True
                            break
                        last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    except Exception as exc:  # noqa: BLE001
                        last_err = str(exc)
                    if attempt <= max_retries:
                        time.sleep(0.2 * attempt)

                if confirmed:
                    deleted.append(url)
                    logger.info("Confirmed fal CDN deletion for %s", url)
                else:
                    failed[url] = last_err
                    logger.warning("Failed fal CDN deletion for %s: %s", url, last_err)

        return CleanupReport(
            attempted_urls=clean_urls,
            deleted_urls=tuple(deleted),
            failed_urls=failed,
        )
