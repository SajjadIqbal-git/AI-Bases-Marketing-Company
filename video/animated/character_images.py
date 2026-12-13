"""Image generation/edit clients for the 3D character studio, with per-call cost accounting.

Two backends:
* OpenAI ``gpt-image-*`` (primary): ``images.generate`` and ``images.edit`` with a reference image, which
  keeps the same character across mouth-shape / blink / gesture variants. Supports transparent PNG output.
* Gemini native ``generateContent`` (fallback): accepts reference images for consistent edits too.

``generate_image`` picks the first configured backend that works. Cost is computed from the token usage the
API reports, priced conservatively, so the job's spend record never under-states the real charge.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import time
from dataclasses import dataclass

import httpx

logger = logging.getLogger("postroom.video.character_images")

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-image"
DEFAULT_OPENAI_MODEL = "gpt-image-2.5-sunburst"
# Conservative list prices. OpenAI gpt-image: $30-40 / 1M image output tokens; input text $5 / 1M,
# input image $10 / 1M. Gemini 2.5 Flash Image: $30 / 1M output tokens (~1290 tokens per image).
_OAI_OUT = 40.0 / 1_000_000
_OAI_IN_TEXT = 5.0 / 1_000_000
_OAI_IN_IMAGE = 10.0 / 1_000_000
_GEM_OUT = 30.0 / 1_000_000
_GEM_IN = 0.30 / 1_000_000
IMAGE_COST_ESTIMATE_USD = 0.050  # per image, used for up-front estimates

_GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

_OAI_SIZE = {"9:16": "1024x1536", "2:3": "1024x1536", "16:9": "1536x1024", "3:2": "1536x1024", "1:1": "1024x1024"}


class GeminiImageError(RuntimeError):
    """Raised when no backend could produce the image (name kept for backward compatibility)."""


CharacterImageError = GeminiImageError


@dataclass
class GeminiImageResult:
    data: bytes
    mime: str
    cost_usd: float
    provider: str = ""


def gemini_image_model() -> str:
    raw = os.getenv("GEMINI_IMAGE_MODEL", "").strip()
    return raw if raw.startswith("gemini-") else DEFAULT_GEMINI_MODEL


def openai_image_model() -> str:
    raw = os.getenv("CHARACTER_IMAGE_MODEL", "").strip() or os.getenv("OPENAI_IMAGE_MODEL", "").strip()
    return raw if raw.startswith("gpt-image") else DEFAULT_OPENAI_MODEL


def gemini_image_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def character_images_configured() -> bool:
    return bool(os.getenv("OPENAI_API_KEY", "").strip()) or gemini_image_configured()


def _sniff_mime(blob: bytes) -> str:
    if blob[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if blob[:4] == b"RIFF" and blob[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


# --------------------------------------------------------------------------------------------------- OpenAI


def _openai_cost(usage: object) -> float:
    if usage is None:
        return IMAGE_COST_ESTIMATE_USD
    get = (lambda k: usage.get(k)) if isinstance(usage, dict) else (lambda k: getattr(usage, k, None))
    out_tok = int(get("output_tokens") or 0)
    details = get("input_tokens_details")
    if details is not None:
        dget = (lambda k: details.get(k)) if isinstance(details, dict) else (lambda k: getattr(details, k, None))
        in_text = int(dget("text_tokens") or 0)
        in_img = int(dget("image_tokens") or 0)
    else:
        in_text, in_img = int(get("input_tokens") or 0), 0
    if not out_tok:
        return IMAGE_COST_ESTIMATE_USD
    return round(out_tok * _OAI_OUT + in_text * _OAI_IN_TEXT + in_img * _OAI_IN_IMAGE, 5)


def _openai_image(
    prompt: str,
    *,
    reference_images: list[bytes] | None,
    aspect_ratio: str,
    transparent: bool,
    quality: str,
    timeout: float,
) -> GeminiImageResult:
    from openai import OpenAI

    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise GeminiImageError("OPENAI_API_KEY is not set")
    client = OpenAI(api_key=key, timeout=timeout, max_retries=1)
    model = openai_image_model()
    size = _OAI_SIZE.get(aspect_ratio, "1024x1536")
    kwargs: dict = {"model": model, "prompt": prompt, "size": size, "quality": quality, "n": 1}
    if transparent:
        kwargs["background"] = "transparent"
        kwargs["output_format"] = "png"

    def _call(extra: dict):
        if reference_images:
            files = [(f"ref{i}.png", io.BytesIO(b), "image/png") for i, b in enumerate(reference_images)]
            return client.images.edit(image=files if len(files) > 1 else files[0], **kwargs, **extra)
        return client.images.generate(**kwargs, **extra)

    # gpt-image-2.x rejects ``input_fidelity`` (400); it is only tried when explicitly enabled.
    hi_fi = os.getenv("CHARACTER_IMAGE_INPUT_FIDELITY", "").strip().lower() in ("1", "true", "high")
    attempts: list[dict] = [{"input_fidelity": "high"}, {}] if (reference_images and hi_fi) else [{}]
    last_exc: Exception | None = None
    for extra in attempts:
        try:
            resp = _call(extra)
            b64 = getattr(resp.data[0], "b64_json", None)
            if not b64:
                raise GeminiImageError("OpenAI returned no image data")
            blob = base64.b64decode(b64)
            return GeminiImageResult(blob, _sniff_mime(blob), _openai_cost(getattr(resp, "usage", None)), "openai")
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            msg = str(exc)
            # Unsupported optional parameters: retry without them; anything else is a real failure.
            if "input_fidelity" in msg or "background" in msg:
                if "background" in msg:
                    kwargs.pop("background", None)
                continue
            break
    raise GeminiImageError(f"OpenAI image failed: {type(last_exc).__name__}: {str(last_exc)[:160]}")


# --------------------------------------------------------------------------------------------------- Gemini


def _gemini_image(
    prompt: str,
    *,
    reference_images: list[bytes] | None,
    aspect_ratio: str,
    timeout: float,
    retries: int,
) -> GeminiImageResult:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise GeminiImageError("GEMINI_API_KEY is not set")
    parts: list[dict] = []
    for ref in reference_images or []:
        parts.append({"inline_data": {"mime_type": _sniff_mime(ref), "data": base64.b64encode(ref).decode("ascii")}})
    parts.append({"text": prompt})
    body = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": aspect_ratio}},
    }
    last_err = "unknown error"
    for attempt in range(retries + 1):
        try:
            resp = httpx.post(
                _GEMINI_ENDPOINT.format(model=gemini_image_model()),
                headers={"x-goog-api-key": key, "content-type": "application/json"},
                json=body,
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            last_err = f"network error: {type(exc).__name__}"
            time.sleep(2 + attempt * 3)
            continue
        if resp.status_code != 200:
            try:
                reason = str(resp.json().get("error", {}).get("message", ""))[:120]
            except Exception:  # noqa: BLE001
                reason = ""
            last_err = f"HTTP {resp.status_code} {reason}".strip()
            # 429 here is usually "no billing on this key", which retrying will not fix.
            if resp.status_code in (500, 502, 503, 504):
                time.sleep(3 + attempt * 5)
                continue
            raise GeminiImageError(last_err)
        payload = resp.json()
        usage = payload.get("usageMetadata") or {}
        cost = round(
            int(usage.get("candidatesTokenCount") or 1290) * _GEM_OUT + int(usage.get("promptTokenCount") or 0) * _GEM_IN,
            5,
        )
        for cand in payload.get("candidates") or []:
            for part in (cand.get("content") or {}).get("parts") or []:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    blob = base64.b64decode(inline["data"])
                    return GeminiImageResult(blob, _sniff_mime(blob), cost, "gemini")
        last_err = "no image returned"
    raise GeminiImageError(last_err)


# --------------------------------------------------------------------------------------------------- public


def generate_image(
    prompt: str,
    *,
    reference_images: list[bytes] | None = None,
    aspect_ratio: str = "9:16",
    transparent: bool = False,
    quality: str = "medium",
    timeout: float = 180.0,
    retries: int = 1,
    providers: tuple[str, ...] | None = None,
) -> GeminiImageResult:
    """Generate one image (or edit ``reference_images``). Tries OpenAI, then Gemini, unless told otherwise."""
    order = providers or tuple(
        p.strip() for p in os.getenv("CHARACTER_IMAGE_PROVIDERS", "openai,gemini").split(",") if p.strip()
    )
    errors: list[str] = []
    for name in order:
        try:
            if name == "openai" and os.getenv("OPENAI_API_KEY", "").strip():
                return _openai_image(
                    prompt,
                    reference_images=reference_images,
                    aspect_ratio=aspect_ratio,
                    transparent=transparent,
                    quality=quality,
                    timeout=timeout,
                )
            if name == "gemini" and gemini_image_configured():
                return _gemini_image(
                    prompt, reference_images=reference_images, aspect_ratio=aspect_ratio, timeout=timeout, retries=retries
                )
        except GeminiImageError as exc:
            logger.warning("Character image via %s failed: %s", name, exc)
            errors.append(f"{name}: {exc}")
    raise GeminiImageError("; ".join(errors) or "no image provider configured")
