"""Pillow slide generator + CPU-bounded FFmpeg animated video renderer."""

from __future__ import annotations

import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw

from video.animated.branding import (
    AnimatedBrandAssets,
    load_font,
    load_scaled_logo,
    resolve_animated_brand,
)
from video.animated.planner import AnimatedScene, AnimatedScenePlan
from video.animated.typography import draw_text_block, prepare_display_text, wrap_lines
from video.composer import (
    ASPECT_DIMENSIONS,
    ComposerError,
    ComposerMissingDependencyError,
    ProbeResult,
    _ffmpeg_preset,
    _ffmpeg_threads,
    _ffmpeg_timeout_seconds,
    _get_semaphore,
    check_ffmpeg_available,
    probe_media_file,
)

logger = logging.getLogger("postroom.video.animated")


class AnimatedRenderError(ComposerError):
    """Raised when animated video rendering fails."""


class AnimatedCancelledError(AnimatedRenderError):
    """Raised when animated rendering is cancelled."""


@dataclass(frozen=True)
class AnimatedRenderResult:
    output_path: Path
    probe: ProbeResult
    scene_count: int


def _draw_vertical_gradient(
    width: int,
    height: int,
    top_rgb: tuple[int, int, int],
    bottom_rgb: tuple[int, int, int],
) -> Image.Image:
    img = Image.new("RGB", (width, height), top_rgb)
    draw = ImageDraw.Draw(img)
    for y in range(height):
        t = y / max(1, height - 1)
        r = int(top_rgb[0] + (bottom_rgb[0] - top_rgb[0]) * t)
        g = int(top_rgb[1] + (bottom_rgb[1] - top_rgb[1]) * t)
        b = int(top_rgb[2] + (bottom_rgb[2] - top_rgb[2]) * t)
        draw.line([(0, y), (width, y)], fill=(r, g, b))
    return img


def render_scene_image(
    scene: AnimatedScene,
    brand_assets: AnimatedBrandAssets,
    *,
    width: int,
    height: int,
    dest_path: Path,
) -> Path:
    """Render one crisp branded scene card PNG using Pillow."""
    canvas = _draw_vertical_gradient(width, height, brand_assets.bg_top, brand_assets.bg_bottom).convert("RGBA")
    draw = ImageDraw.Draw(canvas)

    # Subtle geometric accent bar
    bar_h = max(8, int(height * 0.012))
    draw.rectangle([(0, 0), (width, bar_h)], fill=brand_assets.accent + (255,))

    margin_y = int(height * 0.10)
    y_cursor = margin_y

    if scene.show_logo and brand_assets.logo_path is not None:
        logo = load_scaled_logo(brand_assets.logo_path, int(width * 0.34), int(height * 0.16))
        lx = (width - logo.width) // 2
        if brand_assets.bg_top[0] + brand_assets.bg_top[1] + brand_assets.bg_top[2] < 360:
            pad = 14
            badge = Image.new("RGBA", (logo.width + pad * 2, logo.height + pad * 2), (255, 255, 255, 235))
            badge.alpha_composite(logo, (pad, pad))
            canvas.alpha_composite(badge, (lx - pad, y_cursor))
            y_cursor += badge.height + int(height * 0.06)
        else:
            canvas.alpha_composite(logo, (lx, y_cursor))
            y_cursor += logo.height + int(height * 0.06)
    else:
        y_cursor += int(height * 0.12)

    kicker_font = load_font(max(20, int(min(width, height) * 0.028)))
    head_font = load_font(max(32, int(min(width, height) * 0.048)))
    sub_font = load_font(max(22, int(min(width, height) * 0.030)))

    k_txt, k_rtl = prepare_display_text(scene.kicker.upper() if not any("\u0600" <= c <= "\u06FF" for c in scene.kicker) else scene.kicker)
    y_cursor = draw_text_block(
        draw,
        lines=wrap_lines(k_txt, max_chars=38, max_lines=2),
        x_center=width // 2,
        y_start=y_cursor,
        font=kicker_font,
        fill=brand_assets.accent,
        line_spacing=8,
        is_rtl=k_rtl,
    )
    y_cursor += int(height * 0.03)

    h_txt, h_rtl = prepare_display_text(scene.headline)
    y_cursor = draw_text_block(
        draw,
        lines=wrap_lines(h_txt, max_chars=28, max_lines=3),
        x_center=width // 2,
        y_start=y_cursor,
        font=head_font,
        fill=brand_assets.text_color,
        line_spacing=14,
        is_rtl=h_rtl,
    )
    y_cursor += int(height * 0.03)

    if scene.subtext:
        s_txt, s_rtl = prepare_display_text(scene.subtext)
        draw_text_block(
            draw,
            lines=wrap_lines(s_txt, max_chars=40, max_lines=3),
            x_center=width // 2,
            y_start=y_cursor,
            font=sub_font,
            fill=brand_assets.muted_color,
            line_spacing=10,
            is_rtl=s_rtl,
        )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(dest_path, format="PNG", optimize=True)
    return dest_path


def build_animated_ffmpeg_command(
    *,
    ffmpeg_exe: str,
    scene_paths: list[tuple[Path, float]],
    output_path: Path,
    width: int,
    height: int,
    fps: int = 25,
) -> list[str]:
    """Build CPU-safe FFmpeg command animating slide PNGs with zoom/fade transitions."""
    cmd: list[str] = [ffmpeg_exe, "-y"]
    for path, dur in scene_paths:
        cmd.extend(["-loop", "1", "-t", f"{dur:.2f}", "-i", str(path)])

    filter_parts: list[str] = []
    concat_inputs: list[str] = []
    for idx, (_path, dur) in enumerate(scene_paths):
        frames = max(25, int(round(dur * fps)))
        fade_out_st = max(0.1, dur - 0.35)
        filter_parts.append(
            f"[{idx}:v]scale={width}:{height},setsar=1,"
            f"zoompan=z='min(zoom+0.0008,1.06)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={width}x{height}:fps={fps},"
            f"fade=t=in:st=0:d=0.35,fade=t=out:st={fade_out_st:.2f}:d=0.35[v{idx}]"
        )
        concat_inputs.append(f"[v{idx}]")

    filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(scene_paths)}:v=1:a=0[vout]")
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            _ffmpeg_preset(),
            "-threads",
            str(_ffmpeg_threads()),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return cmd


def render_animated_video(
    *,
    company: dict | None,
    plan: AnimatedScenePlan,
    output_path: Path,
    work_dir: Path,
    cancel_check: Callable[[], bool] | None = None,
) -> AnimatedRenderResult:
    """Render scene slides and animate them into a validated MP4 via local FFmpeg."""
    ff, _ = check_ffmpeg_available()
    width, height = ASPECT_DIMENSIONS[plan.aspect_ratio]
    brand_assets = resolve_animated_brand(company, theme=plan.visual_theme)

    work_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_name(f"{output_path.stem}.anim.tmp{output_path.suffix}")
    created_slides: list[Path] = []

    try:
        scene_inputs: list[tuple[Path, float]] = []
        for scene in plan.scenes:
            if cancel_check and cancel_check():
                raise AnimatedCancelledError("Animated rendering cancelled before FFmpeg.")
            slide_path = work_dir / f"scene_{scene.index:02d}.png"
            render_scene_image(scene, brand_assets, width=width, height=height, dest_path=slide_path)
            created_slides.append(slide_path)
            scene_inputs.append((slide_path, scene.duration_seconds))

        cmd = build_animated_ffmpeg_command(
            ffmpeg_exe=ff,
            scene_paths=scene_inputs,
            output_path=tmp_output,
            width=width,
            height=height,
        )

        sem = _get_semaphore()
        timeout_s = _ffmpeg_timeout_seconds()
        if not sem.acquire(timeout=timeout_s):
            raise AnimatedRenderError("Timed out waiting for FFmpeg rendering slot.")
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            deadline = time.monotonic() + timeout_s
            while proc.poll() is None:
                if cancel_check and cancel_check():
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise AnimatedCancelledError("Animated rendering cancelled during FFmpeg.")
                if time.monotonic() > deadline:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise AnimatedRenderError(f"Animated FFmpeg timed out after {timeout_s}s.")
                time.sleep(0.1)

            _, stderr_bytes = proc.communicate()
            if proc.returncode != 0:
                err_msg = (stderr_bytes or b"").decode("utf-8", errors="replace")[-400:]
                raise AnimatedRenderError(f"Animated FFmpeg failed ({proc.returncode}): {err_msg}")

            probe = probe_media_file(tmp_output, expect_audio=False)
            tmp_output.replace(output_path)
            return AnimatedRenderResult(
                output_path=output_path,
                probe=probe,
                scene_count=len(plan.scenes),
            )
        finally:
            sem.release()
    finally:
        for slide in created_slides:
            try:
                if slide.exists():
                    slide.unlink()
            except OSError:
                pass
        if tmp_output.exists():
            try:
                tmp_output.unlink()
            except OSError:
                pass
