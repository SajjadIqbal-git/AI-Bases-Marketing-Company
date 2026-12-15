"""Phase 3 Commercial Video Production Engine (CPU-only, $0 local).

Fuses:
- storyboard_director.build_commercial_storyboard() (4-beat narrative arc)
- ThreeRenderer + scene_director.py (PBR 3D multi-character environments)
- motion_graphics.py (frosted glass panels, stepper, KPI charts, brand end card)
- synthesize_voice() + ducked corporate ambient music + .srt / .ass subtitles
"""

from __future__ import annotations

import json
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
    load_font,
)
from video_engine.renderers.glass_promo import _synthesize_ambient_music
from video_engine.renderers.render_3d import ThreeRenderer
from video_engine.storyboard_director import CommercialStoryboard, build_commercial_storyboard
from video_engine.timeline import word_timings, write_ass, write_srt


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % rgb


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
) -> dict[str, Any]:
    """Produce a complete branded 3D + Glassmorphism commercial MP4 + SRT + ASS + storyboard JSON."""
    from video.composer import ffmpeg_bin

    sb: CommercialStoryboard = build_commercial_storyboard(
        company, brief, duration=duration, language=language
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

    # 2. Ducked ambient corporate music
    music_wav = work / "ambient_music.wav"
    _synthesize_ambient_music(music_wav, sb.duration)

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
                k_in = ease_out_cubic(local_t / 0.45)
                dx = int((1.0 - k_in) * -32)
                card = (int(width * 0.04) + dx, int(height * 0.66), int(width * 0.44) + dx, int(height * 0.84))
                draw_glass_panel(base, card, tint_rgb=sb.palette.primary, fill_alpha=110, radius=18)
                d = ImageDraw.Draw(base)
                d.rounded_rectangle([card[0] + 18, card[1] + 20, card[0] + 24, card[3] - 20], radius=3, fill=(*sb.palette.accent, 255))
                d.text((card[0] + 36, card[1] + 20), beat.headline[:34], font=f_title, fill=(255, 255, 255, 255))
                d.text((card[0] + 36, card[1] + 68), beat.subtext[:50], font=f_sub, fill=(215, 234, 242, 240))

                # Right-side floating animated KPI chart card on context/solution beats
                if beat.beat_type in ("context", "solution"):
                    kpi_box = (int(width * 0.75), int(height * 0.62), int(width * 0.96), int(height * 0.84))
                    draw_kpi_chart_card(base, kpi_box, beat.kpi_bars, local_p, sb.palette,
                                        title="GROWTH" if beat.beat_type == "context" else "IMPACT")

            # Clean bottom subtitle bar
            active_cap = next((txt for s, e, txt in chunks if s <= t <= e), "")
            if active_cap:
                dc = ImageDraw.Draw(base)
                tw = dc.textlength(active_cap, font=f_cap)
                px0, px1 = int(width / 2 - tw / 2 - 20), int(width / 2 + tw / 2 + 20)
                py0, py1 = int(height * 0.885), int(height * 0.955)
                dc.rounded_rectangle([px0, py0, px1, py1], radius=12, fill=(6, 18, 26, 205))
                dc.text((width / 2 - tw / 2, py0 + 10), active_cap, font=f_cap, fill=(255, 255, 255, 255))

            enc.stdin.write(base.convert("RGB").tobytes())
        enc.stdin.close()
        enc.wait(timeout=180)
    finally:
        renderer.close()

    # 4. Mix voiceover + ducked corporate ambient music, exact target duration
    mix_cmd = [
        ffmpeg_bin(), "-y",
        "-i", str(silent_mp4),
        "-i", str(voice_wav),
        "-i", str(music_wav),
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
    res = subprocess.run(mix_cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg audio mix failed: {res.stderr[-300:]}")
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
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 2),
    }
