"""Phase 3 Commercial Video Production Engine (CPU-only, $0 local).

Fuses:
- storyboard_director.build_commercial_storyboard() (4-beat narrative arc)
- ThreeRenderer + scene_director.py (PBR 3D multi-character environments)
- motion_graphics.py (frosted glass panels, stepper, KPI charts, brand end card)
- synthesize_voice() + ducked corporate ambient music + .srt / .ass subtitles
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from video_engine.ai_clients import synthesize_voice
from video_engine.motion_graphics import (
    draw_brand_endcard,
    draw_glass_panel,
    draw_kpi_chart_card,
    draw_progress_stepper,
    ease_out_cubic,
    has_arabic,
    load_font,
    shape_text,
    wrap_text,
)
from video_engine.renderers.glass_promo import _synthesize_ambient_music
from video_engine.renderers.render_3d import ThreeRenderer
from video_engine.storyboard_director import CommercialStoryboard, build_commercial_storyboard
from video_engine.timeline import word_timings, write_ass, write_srt


logger = logging.getLogger("postroom.video_engine.production_engine")
_REPO_ROOT = Path(__file__).resolve().parent.parent
_ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac"}


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % rgb


_wrap_text = wrap_text


def _resolve_music_track(
    music: Path | None,
    work_dir: Path,
    duration_s: float,
    allowed_roots: tuple[Path, ...],
) -> tuple[Path, str]:
    """Validate and select a custom music file within allowed roots, or fall back to ambient synthesis."""
    if music is not None:
        try:
            candidate = Path(music).resolve()
            ext_ok = candidate.suffix.lower() in _ALLOWED_AUDIO_EXTS
            in_allowed_root = any(candidate.is_relative_to(root.resolve()) for root in allowed_roots)
            if ext_ok and in_allowed_root and candidate.is_file() and candidate.stat().st_size > 0:
                return candidate, "custom"
            logger.warning(
                "Custom music rejected (ext_ok=%s, in_allowed_root=%s, exists=%s); falling back to ambient.",
                ext_ok, in_allowed_root, candidate.is_file(),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Custom music validation failed (%s); falling back to ambient.", exc)
    music_wav = work_dir / "ambient_music.wav"
    _synthesize_ambient_music(music_wav, duration_s)
    return music_wav, "ambient_fallback"


def produce_commercial_video(
    *,
    company: dict[str, Any],
    brief: str,
    output_path: Path,
    work_dir: Path | None = None,
    duration: float = 12.0,
    width: int = 1280,
    height: int = 720,
    fps: int = 24,
    language: str = "en",
    voice_gender: str = "male",
    locked_voiceover: str = "",
    locked_tagline: str = "",
    music: Path | None = None,
) -> dict[str, Any]:
    """Produce a complete branded 3D + Glassmorphism commercial MP4 + SRT + ASS + storyboard JSON."""
    from video.composer import ffmpeg_bin

    sb: CommercialStoryboard = build_commercial_storyboard(
        company,
        brief,
        duration=duration,
        language=language,
        locked_voiceover=locked_voiceover,
        locked_tagline=locked_tagline,
    )
    work = work_dir or output_path.with_suffix("")
    work.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save storyboard JSON for full auditability
    sb_path = output_path.with_name(f"{output_path.stem}_storyboard.json")
    sb_path.write_text(json.dumps(sb.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    # 1. Voiceover + word timings + subtitles (.srt / .ass)
    voice_wav = work / "voiceover.wav"
    voice_seconds = synthesize_voice(sb.full_script, voice_wav, language=sb.language, gender=voice_gender)
    words, _loud, _method = word_timings(voice_wav, sb.full_script, language=sb.language)
    srt_path = output_path.with_suffix(".srt")
    ass_path = output_path.with_suffix(".ass")
    write_srt(words, srt_path)
    write_ass(words, ass_path, width=width, height=height, language=sb.language, accent=sb.palette.accent)

    # 2. Custom background music (validated) or ducked ambient corporate music fallback
    allowed_roots = (_REPO_ROOT / "assets" / "music", work, output_path.parent)
    music_wav, music_source = _resolve_music_track(music, work, sb.duration, allowed_roots)

    # 3. Three.js PBR 3D renderer configured directly from storyboard beats
    scenes_cfg = [
        {
            "index": b.index,
            "env": b.environment,
            "shot": b.shot,
            "start": b.start,
            "end": b.end,
            "charX": 0.0,
            "facing": "center",
            "prop": "",
            "propT": 0.0,
            "kind": b.beat_type,
            "textBottom": 0.0,
            "gestures": [],
            "characters": b.characters,
        }
        for b in sb.beats
    ]
    cfg = {
        "portrait": height > width,
        "brand": {
            "accent": _hex(sb.palette.accent),
            "navy": _hex(sb.palette.secondary),
            "light": "#eaf2fa",
        },
        "character": {"kind": "male", "glb": None},
        "envModels": {},
        "scenes": scenes_cfg,
    }

    silent_mp4 = work / "silent_p3.mp4"
    enc = subprocess.Popen(
        [
            ffmpeg_bin(), "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
            "-threads", "2", "-movflags", "+faststart", str(silent_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    assert enc.stdin is not None

    f_title = load_font(max(20, int(height * 0.036)), bold=True)
    f_sub = load_font(max(14, int(height * 0.022)), bold=False)
    f_cap = load_font(max(16, int(height * 0.026)), bold=True)

    # Subtitle chunks for crisp bottom bar
    chunks: list[tuple[float, float, str]] = []
    if words:
        buf: list[Any] = []
        for wd in words:
            buf.append(wd)
            if len(buf) >= 7 or str(wd.text).endswith((".", "!", "?", ",")):
                chunks.append((float(buf[0].start), float(buf[-1].end) + 0.15, " ".join(str(x.text) for x in buf)))
                buf = []
        if buf:
            chunks.append((float(buf[0].start), float(buf[-1].end) + 0.25, " ".join(str(x.text) for x in buf)))

    renderer = ThreeRenderer(width, height, cfg)
    n_frames = int(round(sb.duration * fps))
    prev_last_frame: Image.Image | None = None
    last_bi = -1
    try:
        for fi in range(n_frames):
            t = fi / fps
            beat = next((b for b in sb.beats if b.start <= t < b.end), sb.beats[-1])
            bi = beat.index
            local_t = max(0.0, t - beat.start)
            local_p = min(1.0, local_t / max(0.2, beat.duration))

            base = renderer.frame(bi, t, 0.56).convert("RGBA")

            # Smooth 0.35s crossfade transition between scenes
            if bi != last_bi and fi > 0:
                last_bi = bi
            if bi > 0 and local_t < 0.35 and prev_last_frame is not None:
                alpha = local_t / 0.35
                base = Image.blend(prev_last_frame, base, alpha)
            if local_t >= beat.duration - (1.2 / fps):
                prev_last_frame = base.copy()

            if beat.beat_type == "cta":
                draw_brand_endcard(base, sb.palette, reveal=min(1.0, local_t / 0.55))
            else:
                # Top horizontal progress stepper (01 — 02 — 03)
                overall_step_p = min(1.0, t / max(0.1, sb.beats[-1].start))
                draw_progress_stepper(base, width, height, min(2, bi), 3, overall_step_p, sb.palette)

                # Bottom-left frosted glass title card (keeps main characters unobstructed!)
                is_ar = sb.language == "ar" or has_arabic(beat.headline) or has_arabic(beat.subtext)
                k_in = ease_out_cubic(local_t / 0.45)
                dx = int((1.0 - k_in) * (32 if is_ar else -32))
                card_right = 0.54 if height > width else (0.48 if abs(width - height) < 100 else 0.44)
                card = (int(width * 0.04) + dx, int(height * 0.66), int(width * card_right) + dx, int(height * 0.84))
                draw_glass_panel(base, card, tint_rgb=sb.palette.primary, fill_alpha=110, radius=18)
                d = ImageDraw.Draw(base)
                if is_ar:
                    d.rounded_rectangle([card[2] - 24, card[1] + 20, card[2] - 18, card[3] - 20], radius=3, fill=(*sb.palette.accent, 255))
                else:
                    d.rounded_rectangle([card[0] + 18, card[1] + 20, card[0] + 24, card[3] - 20], radius=3, fill=(*sb.palette.accent, 255))
                text_max_w = max(80.0, (card[2] - card[0]) - 54.0)
                hl_lines = _wrap_text(d, beat.headline, f_title, text_max_w, max_lines=1)
                if hl_lines:
                    hx = (card[2] - 36 - d.textlength(hl_lines[0], font=f_title)) if is_ar else (card[0] + 36)
                    d.text((hx, card[1] + 18), hl_lines[0], font=f_title, fill=(255, 255, 255, 255))
                sub_lines = _wrap_text(d, beat.subtext, f_sub, text_max_w, max_lines=2)
                sub_y0 = card[1] + (78 if is_ar else 62)
                for li, ln in enumerate(sub_lines):
                    sx = (card[2] - 36 - d.textlength(ln, font=f_sub)) if is_ar else (card[0] + 36)
                    d.text((sx, sub_y0 + li * max(22, int(height * 0.032))), ln, font=f_sub, fill=(215, 234, 242, 240))

                # Right-side floating animated KPI chart card on context/solution beats
                if beat.beat_type in ("context", "solution"):
                    kpi_box = (int(width * 0.75), int(height * 0.62), int(width * 0.96), int(height * 0.84))
                    draw_kpi_chart_card(base, kpi_box, beat.kpi_bars, local_p, sb.palette,
                                        title="GROWTH" if beat.beat_type == "context" else "IMPACT")

            # Clean bottom subtitle bar (Arabic-shaped and wrapped safely inside frame width)
            active_cap = next((txt for s, e, txt in chunks if s <= t <= e), "")
            if active_cap:
                dc = ImageDraw.Draw(base)
                shaped_cap = shape_text(active_cap)
                max_cap_w = width * 0.86
                tw = dc.textlength(shaped_cap, font=f_cap)
                if tw > max_cap_w:
                    cap_lines = wrap_text(dc, active_cap, f_cap, max_cap_w, max_lines=2)
                    shaped_cap = cap_lines[0] if cap_lines else shaped_cap
                    tw = dc.textlength(shaped_cap, font=f_cap)
                px0, px1 = int(width / 2 - tw / 2 - 20), int(width / 2 + tw / 2 + 20)
                py0, py1 = int(height * 0.885), int(height * 0.955)
                dc.rounded_rectangle([px0, py0, px1, py1], radius=12, fill=(6, 18, 26, 205))
                dc.text((width / 2 - tw / 2, py0 + 10), shaped_cap, font=f_cap, fill=(255, 255, 255, 255))

            enc.stdin.write(base.convert("RGB").tobytes())
        enc.stdin.close()
        enc.wait(timeout=180)
    finally:
        renderer.close()

    # 4. Mix voiceover + ducked background music (looping custom tracks if shorter), exact target duration
    music_inputs = ["-stream_loop", "-1", "-i", str(music_wav)] if music_source == "custom" else ["-i", str(music_wav)]
    mix_cmd = [
        ffmpeg_bin(), "-y",
        "-i", str(silent_mp4),
        "-i", str(voice_wav),
        *music_inputs,
        "-filter_complex",
        (
            f"[1:a]apad=whole_dur={sb.duration:.2f},atrim=0:{sb.duration:.2f},asetpts=PTS-STARTPTS[vo];"
            f"[2:a]volume=0.14,atrim=0:{sb.duration:.2f},asetpts=PTS-STARTPTS[bg];"
            f"[vo][bg]amix=inputs=2:duration=first:dropout_transition=2[aout]"
        ),
        "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-ar", "24000",
        "-t", f"{sb.duration:.2f}",
        "-movflags", "+faststart",
        str(output_path),
    ]
    try:
        res = subprocess.run(mix_cmd, capture_output=True, text=True, timeout=120)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg audio mix failed: {res.stderr[-300:]}")
    finally:
        try:
            silent_mp4.unlink(missing_ok=True)
        except OSError:
            pass

    return {
        "output_path": str(output_path),
        "storyboard_path": str(sb_path),
        "srt_path": str(srt_path),
        "ass_path": str(ass_path),
        "duration": sb.duration,
        "voice_seconds": round(voice_seconds, 2),
        "environment": sb.beats[0].environment,
        "culture": sb.culture,
        "script": sb.full_script,
        "tagline": sb.palette.tagline,
        "logo_path": sb.palette.logo_path,
        "music_source": music_source,
        "music_path": str(music_wav),
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 2),
    }
