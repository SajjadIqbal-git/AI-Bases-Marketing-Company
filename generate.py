from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import Any

import httpx
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageStat

from guidelines.brand_guidelines import BrandGuidelines, resolve_brand_guidelines
from guidelines.prompt_builder import ImagePromptPlan, build_image_prompt
from guidelines.quality_validator import QualityReport, validate_image_bytes, validate_prompt
from guidelines.visual_styles import resolve_linkedin_format

#: Text providers, in order of preference. OpenAI is the default everywhere.
PROVIDERS: tuple[str, ...] = ("openai", "gemini")
DEFAULT_PROVIDER = "openai"

_FALLBACK_MODELS: dict[str, list[str]] = {
    "openai": [
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4.1",
        "gpt-4.1-mini",
    ],
    "gemini": [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
    ],
}
_MODEL_ENV_KEYS = {
    "openai": "OPENAI_MODELS",
    "gemini": "GEMINI_MODELS",
}
# gpt-image-1 was shut down on 2026-10-23.
_FALLBACK_IMAGE_MODELS = {
    "openai": "gpt-image-2.5-sunburst",
    "gemini": "gemini-2.5-flash-image",
}


def normalize_provider(provider: str | None) -> str:
    """Map any unknown or retired provider name (old drafts may carry one) to the default."""
    value = (provider or "").strip().lower()
    return value if value in PROVIDERS else DEFAULT_PROVIDER


def models_for(provider: str) -> list[str]:
    provider = normalize_provider(provider)
    raw = os.getenv(_MODEL_ENV_KEYS[provider], "").strip()
    if raw:
        items = [item.strip() for item in raw.split(",") if item.strip()]
        if items:
            return items
    return list(_FALLBACK_MODELS[provider])


def default_model(provider: str) -> str:
    return models_for(provider)[0]


def image_model(provider: str = "openai") -> str:
    if provider == "gemini":
        return os.getenv("GEMINI_IMAGE_MODEL", "").strip() or _FALLBACK_IMAGE_MODELS["gemini"]
    return os.getenv("OPENAI_IMAGE_MODEL", "").strip() or _FALLBACK_IMAGE_MODELS["openai"]

BANNED = (
    "excited to announce",
    "in today's world",
    "game-changer",
    "delve",
    "unlock",
    "elevate",
    "proud to",
    "thrilled",
)


class GenerationError(Exception):
    pass


def provider_for_model(model: str) -> str:
    if model in models_for("openai") or model.startswith("gpt-"):
        return "openai"
    if model in models_for("gemini") or model.startswith("gemini-"):
        return "gemini"
    return DEFAULT_PROVIDER


def resolve_model(provider: str, model: str | None) -> str:
    allowed = models_for(provider)
    if model in allowed:
        return model
    return allowed[0]


def chat_client(provider: str) -> OpenAI:
    # Bounded timeouts: the SDK default (2 retries x 120s) could hold a request ~6 minutes.
    provider = normalize_provider(provider)
    if provider == "gemini":
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise GenerationError("GEMINI_API_KEY is not set in .env")
        base = (
            os.getenv("GEMINI_BASE_URL", "").strip()
            or "https://generativelanguage.googleapis.com/v1beta/openai/"
        )
        return OpenAI(api_key=key, base_url=base.rstrip("/") + "/", timeout=60, max_retries=1)
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise GenerationError("OPENAI_API_KEY is not set in .env")
    return OpenAI(api_key=key, timeout=60, max_retries=1)


def _profile_block(company: dict[str, Any]) -> str:
    return (
        f"Company: {company['company_name']}\n"
        f"What they do: {company['what_they_do']}\n"
        f"Audience: {company['audience']}\n"
        f"Offer: {company['offer']}\n"
        f"Proof: {company['proof']}\n"
        f"Voice: {company['voice']}\n"
        f"Brand colors: {company['brand_colors']}\n"
        f"Website: {company.get('website') or 'n/a'}"
    )


def _parse_json(text: str) -> dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            raise GenerationError("The model did not return JSON") from None
        data = json.loads(raw[start : end + 1])
    if not isinstance(data, dict):
        raise GenerationError("The model did not return a JSON object")
    return data


def _complete(provider: str, model: str, system: str, user: str, temperature: float) -> dict[str, Any]:
    client = chat_client(provider)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    try:
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                response_format={"type": "json_object"},
            )
        except Exception:
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
            )
    except GenerationError:
        raise
    except Exception as exc:
        raise GenerationError(f"{provider} error: {exc}") from exc
    content = (completion.choices[0].message.content or "").strip()
    if not content:
        raise GenerationError(f"{provider} returned an empty caption")
    return _parse_json(content)


def strategize(
    company: dict[str, Any],
    provider: str,
    model: str,
    avoid_angle: str,
    brief: str = "",
) -> dict[str, Any]:
    brief = (brief or "").strip()[:1200]
    if brief:
        direction = (
            "The user supplied a campaign brief. Follow that brief and the company profile. "
            "Stay in this company's industry, offer, and audience."
        )
        user = f"{_profile_block(company)}\n\nCampaign brief:\n{brief}"
    else:
        direction = "No topic was given. Invent one fresh post from the company profile."
        user = _profile_block(company)
    system = (
        "You are a LinkedIn creative director. "
        f"{direction} Return only JSON with keys angle, captions, recommended, art_direction. "
        "captions is an array of exactly 3 strings. recommended is 0, 1, or 2. "
        "Each caption is 140 to 220 characters. The first sentence must stand alone when the feed cuts the rest. "
        "One concrete idea: a buyer moment, a result, or a before and after. "
        f"Do not reuse this previous angle: {avoid_angle or 'none'}. "
        f"Never use these phrases: {', '.join(BANNED)}. "
        "Match the voice. Use the company name only if the sentence needs it. "
        "At most two specific hashtags at the end. No emoji. "
        "Write to the named audience. "
        "art_direction is one sentence for a square photograph with no text, letters, or logos in the frame."
    )
    data = _complete(provider, model, system, user, 0.9)
    captions = data.get("captions")
    if not isinstance(captions, list) or len(captions) < 1:
        raise GenerationError("The model did not return captions")
    captions = [str(item).strip() for item in captions if str(item).strip()]
    if len(captions) < 1:
        raise GenerationError("The model returned blank captions")
    while len(captions) < 3:
        captions.append(captions[0])
    captions = captions[:3]
    try:
        recommended = int(data.get("recommended", 0))
    except (TypeError, ValueError):
        recommended = 0
    if recommended not in (0, 1, 2):
        recommended = 0
    angle = str(data.get("angle") or "company moment").strip()
    art = str(data.get("art_direction") or "").strip()
    return {
        "angle": angle,
        "captions": captions,
        "recommended": recommended,
        "art_direction": art,
    }


def edit_caption(
    company: dict[str, Any],
    provider: str,
    model: str,
    caption: str,
    art_direction: str,
) -> dict[str, str]:
    system = (
        "You tighten one LinkedIn caption. Return only JSON with keys caption, alt_text, image_brief. "
        "caption stays 140 to 220 characters, keeps the same idea, and makes the first line sharper. "
        f"Never use these phrases: {', '.join(BANNED)}. No emoji. At most two specific hashtags. "
        "alt_text is one sentence for a screen reader and has no hashtags. "
        "image_brief describes a square photograph. No words, letters, logos, or interface in the picture. "
        "Use the brand colors only as a color mood."
    )
    user = (
        f"{_profile_block(company)}\n\n"
        f"Caption to tighten:\n{caption}\n\n"
        f"Starting art direction:\n{art_direction or 'A single concrete scene from the caption.'}"
    )
    data = _complete(provider, model, system, user, 0.4)
    final = str(data.get("caption") or caption).strip()
    if not final:
        final = caption
    return {
        "caption": final,
        "alt_text": str(data.get("alt_text") or f"Image for {company['company_name']}").strip(),
        "image_brief": str(data.get("image_brief") or art_direction or caption).strip(),
    }


def build_image_plan(
    company: dict[str, Any],
    image_brief: str,
    *,
    caption: str = "",
    brief: str = "",
    image_format: str = "square",
    visual_style: str = "auto",
    previous_style: str | None = None,
) -> ImagePromptPlan:
    brand = resolve_brand_guidelines(company)
    plan = build_image_prompt(
        company,
        image_brief,
        caption=caption,
        brief=brief,
        image_format=image_format,
        visual_style=visual_style,
        previous_style=previous_style,
        brand=brand,
    )
    errors = validate_prompt(plan)
    if errors:
        raise GenerationError("Cultural/brand prompt validation failed: " + "; ".join(errors))
    return plan


def image_prompt(
    company: dict[str, Any],
    image_brief: str,
    *,
    caption: str = "",
    brief: str = "",
    image_format: str = "square",
    visual_style: str = "auto",
    previous_style: str | None = None,
) -> str:
    return build_image_plan(
        company,
        image_brief,
        caption=caption,
        brief=brief,
        image_format=image_format,
        visual_style=visual_style,
        previous_style=previous_style,
    ).prompt


def _pick_logo_placement(
    canvas: Image.Image,
    logo_w: int,
    logo_h: int,
    margin: int,
) -> tuple[int, int, float]:
    """Choose the emptiest corner (never covering icons/subjects) and return (x, y, mean_luma)."""
    cw, ch = canvas.size
    gray = canvas.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    candidates = [
        ("top_left", margin, margin, 0.0),
        ("top_right", cw - logo_w - margin, margin, 2.0),
        ("bottom_left", margin, ch - logo_h - margin, 4.0),
        ("bottom_right", cw - logo_w - margin, ch - logo_h - margin, 4.0),
    ]
    best = (margin, margin, 255.0)
    best_score = float("inf")
    for _, x, y, tie_penalty in candidates:
        box = (max(0, x), max(0, y), min(cw, x + logo_w), min(ch, y + logo_h))
        edge_stat = ImageStat.Stat(edges.crop(box))
        luma_stat = ImageStat.Stat(gray.crop(box))
        # Lower edge mean + variance = emptier area; prefer lighter corners slightly too
        busyness = edge_stat.mean[0] + edge_stat.stddev[0]
        luma = luma_stat.mean[0]
        darkness_penalty = 0.0 if luma >= 180 else 15.0
        score = busyness + darkness_penalty + tie_penalty
        if score < best_score:
            best_score = score
            best = (x, y, luma)
    return best


def _postprocess_image_bytes(
    blob: bytes,
    *,
    image_format: str,
    brand: BrandGuidelines | None,
) -> tuple[bytes, bool]:
    fmt = resolve_linkedin_format(image_format)
    with Image.open(io.BytesIO(blob)) as raw_img:
        canvas = ImageOps.fit(
            raw_img.convert("RGBA"),
            (fmt.width, fmt.height),
            method=Image.Resampling.LANCZOS,
        )
    logo_applied = False
    if brand and brand.logo_available and brand.logo_path:
        with Image.open(brand.logo_path) as logo_raw:
            logo = logo_raw.convert("RGBA")
            aspect = logo.width / max(1, logo.height)
            width_ratio = 0.24 if aspect >= 2.0 else 0.145
            target_w = max(120, int(fmt.width * width_ratio))
            ratio = target_w / max(1, logo.width)
            target_h = max(1, int(logo.height * ratio))
            logo = logo.resize((target_w, target_h), Image.Resampling.LANCZOS)
            margin = max(24, int(fmt.width * 0.028))
            x, y, luma = _pick_logo_placement(canvas, target_w, target_h, margin)
            if luma >= 180:
                canvas.alpha_composite(logo, (x, y))
            else:
                pad = max(8, int(target_w * 0.06))
                badge_w, badge_h = target_w + pad * 2, target_h + pad * 2
                bx = max(margin, min(fmt.width - badge_w - margin, x - pad))
                by = max(margin, min(fmt.height - badge_h - margin, y - pad))
                badge = Image.new("RGBA", (badge_w, badge_h), (0, 0, 0, 0))
                draw = ImageDraw.Draw(badge)
                draw.rounded_rectangle(
                    (0, 0, badge_w - 1, badge_h - 1),
                    radius=max(10, int(pad * 1.1)),
                    fill=(255, 255, 255, 220),
                )
                badge.alpha_composite(logo, (pad, pad))
                canvas.alpha_composite(badge, (bx, by))
            logo_applied = True
    out = io.BytesIO()
    canvas.convert("RGB").save(out, format="PNG", optimize=True)
    return out.getvalue(), logo_applied


def render_image_bytes(
    prompt: str,
    provider: str = "openai",
    *,
    image_format: str = "square",
    brand: BrandGuidelines | None = None,
    plan: ImagePromptPlan | None = None,
) -> tuple[bytes, QualityReport]:
    fmt = resolve_linkedin_format(image_format)
    if provider == "gemini":
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise GenerationError("GEMINI_API_KEY is not set, so the image cannot be created")
        base = (
            os.getenv("GEMINI_BASE_URL", "").strip()
            or "https://generativelanguage.googleapis.com/v1beta/openai/"
        )
        client = OpenAI(api_key=key, base_url=base.rstrip("/") + "/", timeout=150, max_retries=1)
        kwargs: dict[str, Any] = {
            "model": image_model("gemini"),
            "prompt": prompt,
            "size": "1024x1024",
            "response_format": "b64_json",
            "n": 1,
        }
    else:
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if not key:
            raise GenerationError("OPENAI_API_KEY is not set, so the image cannot be created")
        # One retry only: each image retry after a server-side timeout can be billed again.
        client = OpenAI(api_key=key, timeout=150, max_retries=1)
        kwargs = {
            "model": image_model("openai"),
            "prompt": prompt,
            "size": fmt.api_size,
            "quality": "medium",
            "n": 1,
        }
    try:
        result = client.images.generate(**kwargs)
    except Exception as exc:
        raise GenerationError(f"Image error: {exc}") from exc
    item = result.data[0]
    raw = getattr(item, "b64_json", None)
    if raw:
        blob = base64.b64decode(raw)
    elif getattr(item, "url", None):
        response = httpx.get(item.url, timeout=60)
        response.raise_for_status()
        blob = response.content
    else:
        raise GenerationError("The image API returned no file")
    png_bytes, logo_applied = _postprocess_image_bytes(
        blob,
        image_format=fmt.key,
        brand=brand,
    )
    report = validate_image_bytes(
        png_bytes,
        image_format=fmt.key,
        brand=brand,
        plan=plan,
        logo_applied=logo_applied,
    )
    return png_bytes, report
