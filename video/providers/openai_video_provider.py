"""Custom AI video generator powered by OpenAI (scene images + commercial overlays + FFmpeg motion)."""

from __future__ import annotations

import base64
import io
import os
import subprocess
from pathlib import Path
from typing import Any, Callable

import httpx
from openai import OpenAI
from PIL import Image, ImageDraw

import generate
from guidelines.brand_guidelines import resolve_brand_guidelines
from video.animated.branding import load_font, load_scaled_logo, resolve_animated_brand
from video.animated.renderer import build_animated_ffmpeg_command
from video.animated.typography import draw_text_block, prepare_display_text, wrap_lines
from video.composer import ASPECT_DIMENSIONS, check_ffmpeg_available, probe_media_file
from video.intelligence import build_ai_video_plan
from video.providers.base import (
    VideoAuthError,
    VideoProviderError,
    VideoValidationError,
)

OPENAI_VIDEO_MODEL_ID = "openai/ai-scene-video-v1"

_OPENAI_SIZE_FOR_ASPECT: dict[str, str] = {
    "9:16": "1024x1536",
    "16:9": "1536x1024",
    "1:1": "1024x1024",
}


def openai_video_key() -> str:
    return os.getenv("OPENAI_API_KEY", "").strip()


def openai_video_configured() -> bool:
    return bool(openai_video_key())


def _generate_openai_scene_image(client: OpenAI, prompt: str, size: str) -> Image.Image:
    model = generate.image_model("openai")
    result = client.images.generate(
        model=model,
        prompt=prompt,
        size=size,
        quality="medium",
        n=1,
    )
    item = result.data[0]
    raw = getattr(item, "b64_json", None)
    if raw:
        blob = base64.b64decode(raw)
    elif getattr(item, "url", None):
        resp = httpx.get(item.url, timeout=60)
        resp.raise_for_status()
        blob = resp.content
    else:
        raise VideoProviderError("OpenAI image API returned no image data.")
    return Image.open(io.BytesIO(blob)).convert("RGB")


def _fit_cover(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    src_w, src_h = img.size
    scale = max(target_w / src_w, target_h / src_h)
    nw = max(1, int(round(src_w * scale)))
    nh = max(1, int(round(src_h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    left = max(0, (nw - target_w) // 2)
    top = max(0, (nh - target_h) // 2)
    return resized.crop((left, top, left + target_w, top + target_h))


def _apply_commercial_overlay(
    bg: Image.Image,
    *,
    company: dict[str, Any] | None,
    headline: str,
    badge_text: str,
    footer_text: str,
    is_closing: bool = False,
) -> Image.Image:
    """Apply clean Saudi-commercial header, logo, pill badge, and CTA footer."""
    w, h = bg.size
    brand_assets = resolve_animated_brand(company)
    canvas = bg.convert("RGBA")

    # Subtle dark top & bottom gradient scrims for crisp readable typography
    scrim = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(scrim)
    top_band = int(h * 0.24)
    bot_band = int(h * 0.16)
    for y in range(top_band):
        alpha = int(170 * (1.0 - y / max(1, top_band)))
        sdraw.line([(0, y), (w, y)], fill=(10, 18, 32, alpha))
    for i in range(bot_band):
        y = h - bot_band + i
        alpha = int(185 * (i / max(1, bot_band)))
        sdraw.line([(0, y), (w, y)], fill=(10, 18, 32, alpha))
    if is_closing:
        sdraw.rectangle([(0, 0), (w, h)], fill=(10, 20, 38, 190))

    canvas = Image.alpha_composite(canvas, scrim)
    draw = ImageDraw.Draw(canvas)

    # Top-left company logo if available
    if brand_assets.logo_path and brand_assets.logo_path.is_file():
        logo = load_scaled_logo(brand_assets.logo_path, max_width=int(w * 0.22), max_height=int(h * 0.09))
        canvas.alpha_composite(logo, (int(w * 0.05), int(h * 0.035)))

    # Top headline + pill badge
    h_font = load_font(max(26, int(min(w, h) * 0.045)))
    b_font = load_font(max(18, int(min(w, h) * 0.028)))
    f_font = load_font(max(16, int(min(w, h) * 0.024)))

    def _draw_centered(
        text: str,
        *,
        y_start: int,
        font: Any,
        fill: tuple[int, int, int],
        max_chars: int,
        max_lines: int,
    ) -> None:
        cleaned, is_rtl = prepare_display_text(text)
        lines = wrap_lines(cleaned, max_chars=max_chars, max_lines=max_lines)
        draw_text_block(
            draw,
            lines=lines,
            x_center=w // 2,
            y_start=y_start,
            font=font,
            fill=fill,
            line_spacing=10,
            is_rtl=is_rtl,
        )

    if is_closing:
        cy = int(h * 0.36)
        if brand_assets.logo_path and brand_assets.logo_path.is_file():
            big_logo = load_scaled_logo(brand_assets.logo_path, max_width=int(w * 0.50), max_height=int(h * 0.18))
            canvas.alpha_composite(big_logo, ((w - big_logo.width) // 2, int(h * 0.16)))
        _draw_centered(headline, y_start=cy, font=h_font, fill=(255, 255, 255), max_chars=28, max_lines=3)
        # Gold/accent CTA pill
        pill_y = int(h * 0.62)
        pill_box = (int(w * 0.18), pill_y, int(w * 0.82), pill_y + int(h * 0.075))
        draw.rounded_rectangle(pill_box, radius=24, fill=brand_assets.accent)
        _draw_centered(badge_text[:40], y_start=pill_y + int(h * 0.018), font=b_font, fill=(15, 23, 42), max_chars=30, max_lines=1)
    else:
        _draw_centered(headline[:80], y_start=int(h * 0.12), font=h_font, fill=(255, 255, 255), max_chars=28, max_lines=2)
        if badge_text:
            pill_y = int(h * 0.255)
            pill_box = (int(w * 0.16), pill_y, int(w * 0.84), pill_y + int(h * 0.05))
            draw.rounded_rectangle(pill_box, radius=18, fill=(15, 23, 42, 210), outline=brand_assets.accent, width=2)
            _draw_centered(badge_text[:48], y_start=pill_y + int(h * 0.01), font=b_font, fill=brand_assets.accent, max_chars=34, max_lines=1)

    # Bottom contact/brand footer bar
    if footer_text:
        foot_y = int(h * 0.88)
        foot_box = (int(w * 0.08), foot_y, int(w * 0.92), int(h * 0.95))
        draw.rounded_rectangle(foot_box, radius=16, fill=(15, 23, 42, 210), outline=(255, 255, 255, 90), width=1)
        _draw_centered(footer_text[:60], y_start=foot_y + int(h * 0.016), font=f_font, fill=(248, 250, 252), max_chars=42, max_lines=1)

    return canvas.convert("RGB")


class OpenAIVideoProvider:
    """Generates custom realistic or 3D-animated scenes via OpenAI + smooth FFmpeg motion."""

    def render_video(
        self,
        *,
        prompt: str,
        company: dict[str, Any] | None,
        video_mode: str,
        platform: str,
        duration: int,
        aspect_ratio: str,
        output_path: Path,
        work_dir: Path,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        key = openai_video_key()
        if not key:
            raise VideoAuthError("OPENAI_API_KEY is not configured in .env.")
        if aspect_ratio not in ASPECT_DIMENSIONS:
            raise VideoValidationError(f"Unsupported aspect_ratio: {aspect_ratio}")
        if not (5 <= int(duration) <= 60):
            raise VideoValidationError(f"Unsupported duration {duration}s (allowed 5-60s).")

        ff, _ = check_ffmpeg_available()
        tw, th = ASPECT_DIMENSIONS[aspect_ratio]
        img_size = _OPENAI_SIZE_FOR_ASPECT[aspect_ratio]
        brand = resolve_brand_guidelines(company)
        plan = build_ai_video_plan(
            company=company,
            prompt=prompt,
            platform=platform,
            video_mode=video_mode,
            duration=duration,
            aspect_ratio=aspect_ratio,
        )

        # Keep API calls bounded & fast: generate up to 2-3 key visual scenes and reuse/pair across plan scenes
        scenes = list(plan["scenes"])
        style_prefix = (
            "Photorealistic commercial film still, natural cinematic lighting, high-end Saudi corporate environment, no text on image: "
            if video_mode == "realistic"
            else "Modern 3D animated corporate explainer scene, clean stylized characters and motion-graphics aesthetic, brand colors, no text on image: "
        )

        client = OpenAI(api_key=key, timeout=180)
        work_dir.mkdir(parents=True, exist_ok=True)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = output_path.with_name(f"{output_path.stem}.openai.tmp.mp4")

        footer = brand.website or brand.official_name
        scene_paths: list[tuple[Path, float]] = []
        cached_raw: Image.Image | None = None

        try:
            from concurrent.futures import ThreadPoolExecutor

            if cancel_check and cancel_check():
                raise VideoProviderError("Cancelled during OpenAI scene generation.")
            # The closing card reuses an earlier image under a dark overlay, so only non-final scenes need
            # their own image. Generate them IN PARALLEL: total wait ~= one image instead of N images.
            n_images = max(1, len(scenes) - 1) if len(scenes) >= 2 else 1

            def _gen(i: int) -> Image.Image | Exception:
                sc_i = scenes[i]
                scene_prompt = (
                    f"{style_prefix}{sc_i.get('visual_instructions') or ''}. {sc_i['description']}. "
                    f"Company: {brand.official_name} ({brand.industry}). Candid moment with people in natural "
                    "motion, dynamic composition."
                )
                try:
                    return _generate_openai_scene_image(client, scene_prompt, img_size)
                except Exception as exc:  # noqa: BLE001
                    return exc

            with ThreadPoolExecutor(max_workers=min(4, n_images)) as pool:
                generated = list(pool.map(_gen, range(n_images)))
            good = [g for g in generated if isinstance(g, Image.Image)]
            if not good:
                first_err = next((g for g in generated if isinstance(g, Exception)), None)
                raise VideoProviderError(f"OpenAI scene generation failed: {first_err}")

            for idx, sc in enumerate(scenes):
                if cancel_check and cancel_check():
                    raise VideoProviderError("Cancelled during OpenAI scene generation.")
                is_last = idx == len(scenes) - 1 and len(scenes) >= 2
                if idx < n_images and isinstance(generated[idx], Image.Image):
                    raw_img = generated[idx]
                    cached_raw = raw_img
                else:
                    raw_img = cached_raw if cached_raw is not None else good[0]

                fitted = _fit_cover(raw_img, tw, th)
                framed = _apply_commercial_overlay(
                    fitted,
                    company=company,
                    headline=sc["on_screen_text"],
                    badge_text=plan["final_cta"] if is_last else brand.official_name,
                    footer_text=footer,
                    is_closing=is_last,
                )
                slide_path = work_dir / f"openai_scene_{idx + 1:02d}.png"
                framed.save(slide_path, format="PNG")
                scene_paths.append((slide_path, float(sc["duration_seconds"])))

            cmd = build_animated_ffmpeg_command(
                ffmpeg_exe=ff,
                scene_paths=scene_paths,
                output_path=tmp_out,
                width=tw,
                height=th,
                fps=25,
            )
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            if proc.returncode != 0:
                raise VideoProviderError(f"FFmpeg OpenAI video rendering failed: {proc.stderr[-300:]}")
            probe_media_file(tmp_out, expect_audio=False)
            tmp_out.replace(output_path)
            return {"plan": plan, "output_path": output_path}
        finally:
            tmp_out.unlink(missing_ok=True)
