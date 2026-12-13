"""CPU-safe FFmpeg video composition, audio mixing/ducking, subtitle burn-in, and FFprobe validation."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from video.storage import validate_video_file

logger = logging.getLogger("postroom.video.composer")

ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "1:1": (1080, 1080),
}

# Audio mastering targets (social platforms normalise to roughly -14 LUFS integrated).
MASTER_LUFS = -14.0
MASTER_TRUE_PEAK = -1.5
MASTER_LRA = 11.0
STEM_REF_LUFS = -16.0  # voice and music are each normalised here before mixing
BED_UNDER_VOICE_DB = 18.0  # music bed level relative to the voice at the default music_volume
DEFAULT_MUSIC_VOLUME = 0.20
_AUDIO_FMT = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"


def _loudnorm(i: float, tp: float, lra: float = MASTER_LRA) -> str:
    # loudnorm resamples to 192 kHz internally; bring it back to 48 kHz for the rest of the graph.
    return f"loudnorm=I={i:.1f}:TP={tp:.1f}:LRA={lra:.0f},aresample=48000"


# Gentle broadcast-style voice compression: lowers the crest factor of TTS narration so the master
# stage can reach -14 LUFS without the true-peak ceiling forcing the level down.
_VOICE_COMP = "acompressor=threshold=0.06:ratio=4:attack=4:release=150:makeup=3"

# Final mix: EBU R128 normalisation to -14 LUFS / -1.5 dBTP, then a brick-wall safety limiter so the
# AAC encode can never clip.
_MASTER_CHAIN = f"{_loudnorm(MASTER_LUFS, MASTER_TRUE_PEAK)},alimiter=limit=0.84:level=0"
# Single-pass (dynamic) loudnorm lands ~0.7 LU short on speech when the -1.5 dBTP ceiling binds;
# measured with ebur128 on composed reels, so voice-bearing mixes aim slightly higher to deliver -14.
_VOICE_MASTER_OFFSET_LU = 0.7
_MASTER_CHAIN_VOICE = (
    f"{_loudnorm(MASTER_LUFS + _VOICE_MASTER_OFFSET_LU, MASTER_TRUE_PEAK)},alimiter=limit=0.84:level=0"
)

_CONCURRENCY_LOCK = threading.Lock()
_FFMPEG_SEMAPHORE: threading.Semaphore | None = None
_SEMAPHORE_SIZE: int = 0


class ComposerError(Exception):
    """Base error for video composition failures."""


class ComposerMissingDependencyError(ComposerError):
    """Raised when ffmpeg or ffprobe is not installed or configured."""


class CompositionCancelledError(ComposerError):
    """Raised when composition is cancelled while running."""


@dataclass(frozen=True)
class ProbeResult:
    duration_seconds: float
    width: int
    height: int
    fps: float
    video_codec: str
    audio_codec: str | None
    has_audio: bool
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ComposeOptions:
    aspect_ratio: str = "16:9"
    music_volume: float = 0.20
    voiceover_volume: float = 1.0
    duck_music: bool = True
    fade_seconds: float = 0.5
    burn_subtitles: bool = True
    subtitle_fonts_dir: Path | None = None
    logo_path: Path | None = None


@dataclass(frozen=True)
class ComposeResult:
    output_path: Path
    probe: ProbeResult
    used_voiceover: bool
    used_music: bool
    used_subtitles: bool
    used_ducking: bool


def ffmpeg_bin() -> str:
    env = os.getenv("FFMPEG_BIN", "").strip()
    if env:
        return env
    return shutil.which("ffmpeg") or "ffmpeg"


def ffprobe_bin() -> str:
    env = os.getenv("FFPROBE_BIN", "").strip()
    if env:
        return env
    return shutil.which("ffprobe") or "ffprobe"


def _ffmpeg_threads() -> int:
    raw = os.getenv("FFMPEG_THREADS", "2").strip()
    try:
        return max(1, min(4, int(raw)))
    except ValueError:
        return 2


def _ffmpeg_preset() -> str:
    preset = os.getenv("FFMPEG_PRESET", "veryfast").strip()
    return preset if preset in ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium") else "veryfast"


def _ffmpeg_timeout_seconds() -> float:
    raw = os.getenv("FFMPEG_TIMEOUT_SECONDS", "300").strip()
    try:
        return max(10.0, float(raw))
    except ValueError:
        return 300.0


def _get_semaphore() -> threading.Semaphore:
    global _FFMPEG_SEMAPHORE, _SEMAPHORE_SIZE
    raw = os.getenv("FFMPEG_MAX_CONCURRENCY", "1").strip()
    try:
        desired = max(1, min(2, int(raw)))
    except ValueError:
        desired = 1
    with _CONCURRENCY_LOCK:
        if _FFMPEG_SEMAPHORE is None or _SEMAPHORE_SIZE != desired:
            _FFMPEG_SEMAPHORE = threading.Semaphore(desired)
            _SEMAPHORE_SIZE = desired
        return _FFMPEG_SEMAPHORE


def check_ffmpeg_available() -> tuple[str, str]:
    """Verify both ffmpeg and ffprobe binaries are executable; raise actionable error if missing."""
    ff = ffmpeg_bin()
    fp = ffprobe_bin()
    if not Path(ff).is_file() and shutil.which(ff) is None:
        raise ComposerMissingDependencyError(
            "FFmpeg executable not found. Install FFmpeg and set FFMPEG_BIN in .env "
            "(e.g., FFMPEG_BIN=C:\\ffmpeg\\bin\\ffmpeg.exe)."
        )
    if not Path(fp).is_file() and shutil.which(fp) is None:
        raise ComposerMissingDependencyError(
            "FFprobe executable not found. Install FFmpeg (includes ffprobe) and set FFPROBE_BIN in .env "
            "(e.g., FFPROBE_BIN=C:\\ffmpeg\\bin\\ffprobe.exe)."
        )
    return ff, fp


def _parse_fps(raw_fps: str | None) -> float:
    if not raw_fps or "/" not in raw_fps:
        try:
            return float(raw_fps or 0.0)
        except ValueError:
            return 0.0
    num, den = raw_fps.split("/", 1)
    try:
        d = float(den)
        return round(float(num) / d, 3) if d > 0 else 0.0
    except ValueError:
        return 0.0


def probe_media_file(path: Path, *, expect_audio: bool = False) -> ProbeResult:
    """Validate final MP4 streams, duration, resolution, fps, and codecs via ffprobe."""
    size_bytes, _ = validate_video_file(path)
    _, fp = check_ffmpeg_available()
    try:
        proc = subprocess.run(
            [
                fp,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except OSError as exc:
        raise ComposerMissingDependencyError(f"Could not execute ffprobe: {exc}") from exc

    if proc.returncode != 0:
        raise ComposerError(f"ffprobe failed ({proc.returncode}): {proc.stderr[:300]}")

    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise ComposerError(f"ffprobe returned invalid JSON: {exc}") from exc

    streams = data.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not v_stream:
        raise ComposerError("Final MP4 contains no video stream.")

    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ComposerError("Final MP4 has invalid video dimensions.")

    fmt = data.get("format") or {}
    duration = float(fmt.get("duration") or v_stream.get("duration") or 0.0)
    if duration <= 0:
        raise ComposerError("Final MP4 has invalid or zero duration.")

    fps = _parse_fps(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate"))
    if expect_audio and not a_stream:
        raise ComposerError("Final MP4 is missing the expected audio stream.")

    return ProbeResult(
        duration_seconds=round(duration, 3),
        width=width,
        height=height,
        fps=fps,
        video_codec=str(v_stream.get("codec_name") or "unknown"),
        audio_codec=str(a_stream.get("codec_name")) if a_stream else None,
        has_audio=a_stream is not None,
        size_bytes=size_bytes,
    )


def _escape_filter_path(path: Path) -> str:
    # FFmpeg filtergraph escaping for Windows drive colons and backslashes.
    return str(path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def build_ffmpeg_command(
    *,
    ffmpeg_exe: str,
    video_path: Path,
    output_path: Path,
    voiceover_path: Path | None = None,
    music_path: Path | None = None,
    subtitle_path: Path | None = None,
    options: ComposeOptions | None = None,
    target_duration: float | None = None,
    pad_video_seconds: float = 0.0,
) -> tuple[list[str], bool]:
    """
    Build a safe, list-based FFmpeg command (no shell=True) for composition.
    Returns (cmd_args, expect_audio).

    pad_video_seconds holds the final frame for that long so narration that runs slightly past the
    picture is not cut mid-word by -shortest.
    """
    opts = options or ComposeOptions()
    if opts.aspect_ratio not in ASPECT_DIMENSIONS:
        raise ComposerError(f"Unsupported aspect ratio: {opts.aspect_ratio}")
    tw, th = ASPECT_DIMENSIONS[opts.aspect_ratio]

    cmd: list[str] = [ffmpeg_exe, "-y", "-i", str(video_path)]
    vo_idx: int | None = None
    music_idx: int | None = None
    logo_idx: int | None = None
    next_idx = 1

    if voiceover_path is not None:
        cmd.extend(["-i", str(voiceover_path)])
        vo_idx = next_idx
        next_idx += 1

    if music_path is not None:
        cmd.extend(["-stream_loop", "-1", "-i", str(music_path)])
        music_idx = next_idx
        next_idx += 1

    if opts.logo_path is not None and opts.logo_path.is_file():
        cmd.extend(["-i", str(opts.logo_path)])
        logo_idx = next_idx
        next_idx += 1

    # Video filter chain: aspect fit over a blurred fill of the same footage (no black bars when the
    # source aspect differs, e.g. a square avatar in a 9:16 reel) + optional freeze-pad + logo + subs.
    pad_s = max(0.0, min(30.0, float(pad_video_seconds or 0.0)))
    tpad = f",tpad=stop_mode=clone:stop_duration={pad_s:.2f}" if pad_s > 0.05 else ""
    base_chain = (
        "[0:v]split=2[bgsrc][fgsrc];"
        f"[bgsrc]scale={tw}:{th}:force_original_aspect_ratio=increase,crop={tw}:{th},boxblur=20:2[bgblur];"
        f"[fgsrc]scale={tw}:{th}:force_original_aspect_ratio=decrease[fgfit];"
        f"[bgblur][fgfit]overlay=(W-w)/2:(H-h)/2,setsar=1{tpad}[vbase]"
    )
    sub_filter: str | None = None
    if subtitle_path is not None and opts.burn_subtitles:
        esc = _escape_filter_path(subtitle_path)
        if subtitle_path.suffix.lower() == ".ass":
            if opts.subtitle_fonts_dir and opts.subtitle_fonts_dir.is_dir():
                fdir = _escape_filter_path(opts.subtitle_fonts_dir)
                sub_filter = f"ass='{esc}':fontsdir='{fdir}'"
            else:
                sub_filter = f"ass='{esc}'"
        else:
            sub_filter = f"subtitles='{esc}'"

    if logo_idx is not None:
        logo_w = max(84, int(round(tw * 0.13)))
        filter_chains = [
            base_chain,
            f"[{logo_idx}:v]scale={logo_w}:-1[vlogo]",
            (
                f"[vbase][vlogo]overlay=W-w-28:24,{sub_filter}[vout]"
                if sub_filter
                else "[vbase][vlogo]overlay=W-w-28:24[vout]"
            ),
        ]
    else:
        filter_chains = [
            base_chain,
            f"[vbase]{sub_filter}[vout]" if sub_filter else "[vbase]null[vout]",
        ]
    expect_audio = vo_idx is not None or music_idx is not None

    fade_s = max(0.0, min(2.0, float(opts.fade_seconds)))
    vol = max(0.0, min(1.0, float(opts.music_volume)))
    vo_vol = max(0.0, min(2.0, float(opts.voiceover_volume)))

    fades = ""
    if fade_s > 0:
        fades += f",afade=t=in:st=0:d={fade_s:.2f}"
    if target_duration and fade_s > 0 and target_duration > fade_s:
        fade_out_st = max(0.0, target_duration - fade_s)
        fades += f",afade=t=out:st={fade_out_st:.2f}:d={fade_s:.2f}"

    if vo_idx is not None and music_idx is not None:
        # Both stems are first normalised to the same reference loudness, so the bed sits a predictable
        # BED_UNDER_VOICE_DB below the voice (scaled by the user's music_volume, 0.2 = default) before
        # sidechain ducking pulls it down further while the narrator speaks.
        bed_gain = (10 ** (-BED_UNDER_VOICE_DB / 20.0)) * (vol / DEFAULT_MUSIC_VOLUME)
        bed_gain = max(0.0, min(1.0, bed_gain))
        filter_chains.append(
            f"[{music_idx}:a]{_AUDIO_FMT},{_loudnorm(STEM_REF_LUFS, -2.0)},volume={bed_gain:.3f}{fades}[mus]"
        )
        vo_trim = f",volume={vo_vol:.2f}" if abs(vo_vol - 1.0) > 1e-3 else ""
        filter_chains.append(
            f"[{vo_idx}:a]{_AUDIO_FMT},{_VOICE_COMP},{_loudnorm(STEM_REF_LUFS, -2.0)}{vo_trim},apad[vovol]"
        )
        vo_src = "[vovol]"
        if opts.duck_music:
            filter_chains.append(
                f"{vo_src}asplit=2[vo_sc][vo_mix];"
                "[mus][vo_sc]sidechaincompress=threshold=0.03:ratio=6:attack=20:release=250[ducked];"
                "[vo_mix][ducked]amix=inputs=2:duration=first:normalize=0[premix]"
            )
        else:
            filter_chains.append(f"{vo_src}[mus]amix=inputs=2:duration=first:normalize=0[premix]")
        filter_chains.append(f"[premix]{_MASTER_CHAIN_VOICE}[aout]")
    elif vo_idx is not None:
        vo_trim = f"volume={vo_vol:.2f}," if abs(vo_vol - 1.0) > 1e-3 else ""
        filter_chains.append(f"[{vo_idx}:a]{_AUDIO_FMT},{_VOICE_COMP},{vo_trim}{_MASTER_CHAIN_VOICE},apad[aout]")
    elif music_idx is not None:
        # Music-only: the master stage brings the bed to social loudness; fades are applied after it so
        # loudnorm cannot undo them.
        filter_chains.append(f"[{music_idx}:a]volume={vol:.2f},{_AUDIO_FMT},{_MASTER_CHAIN}{fades}[aout]")

    cmd.extend(["-filter_complex", ";".join(filter_chains), "-map", "[vout]"])
    if expect_audio:
        cmd.extend(["-map", "[aout]", "-c:a", "aac", "-b:a", "128k"])
    else:
        cmd.append("-an")

    cmd.extend(
        [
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
            "-shortest",
            str(output_path),
        ]
    )
    return cmd, expect_audio


def compose_video(
    *,
    video_path: Path,
    output_path: Path,
    voiceover_path: Path | None = None,
    music_path: Path | None = None,
    subtitle_path: Path | None = None,
    options: ComposeOptions | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> ComposeResult:
    """
    Compose final MP4 safely using local FFmpeg without mutating source files.
    Validates output via FFprobe before returning.
    """
    if not video_path.is_file():
        raise ComposerError("Source video file does not exist.")
    validate_video_file(video_path)
    if voiceover_path is not None and not voiceover_path.is_file():
        raise ComposerError("Voiceover WAV file does not exist.")
    if music_path is not None and not music_path.is_file():
        raise ComposerError("Background music file does not exist.")
    if subtitle_path is not None and not subtitle_path.is_file():
        raise ComposerError("Subtitle file does not exist.")
    if output_path.resolve() == video_path.resolve():
        raise ComposerError("Output path must not overwrite the original source video.")

    ff, _ = check_ffmpeg_available()
    src_probe = probe_media_file(video_path, expect_audio=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_name(f"{output_path.stem}.compose.tmp{output_path.suffix}")
    if tmp_output.exists():
        tmp_output.unlink()

    pad_s = 0.0
    if voiceover_path is not None and voiceover_path.suffix.lower() == ".wav":
        import wave

        try:
            with wave.open(str(voiceover_path), "rb") as wf:
                vo_s = wf.getnframes() / float(wf.getframerate() or 1)
            # Hold the last frame (end card) just long enough for the narration to finish naturally.
            if vo_s + 0.4 > src_probe.duration_seconds:
                pad_s = vo_s + 0.4 - src_probe.duration_seconds
        except (wave.Error, OSError):
            pad_s = 0.0

    # Retarget ASS captions to the real output frame (PlayRes, font size, outline, margins) so they are
    # sized relative to the video they are burned into, whatever aspect they were generated for.
    burn_sub_path = subtitle_path
    retargeted_ass: Path | None = None
    opts_for_dims = options or ComposeOptions()
    if subtitle_path is not None and subtitle_path.suffix.lower() == ".ass" and opts_for_dims.aspect_ratio in ASPECT_DIMENSIONS:
        try:
            from video.subtitles import retarget_ass

            tw, th = ASPECT_DIMENSIONS[opts_for_dims.aspect_ratio]
            retargeted_ass = output_path.with_name(f"{output_path.stem}.burn.ass")
            retargeted_ass.write_text(
                retarget_ass(subtitle_path.read_text(encoding="utf-8-sig"), tw, th), encoding="utf-8"
            )
            burn_sub_path = retargeted_ass
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Could not retarget subtitles; burning as-is: %s", exc)
            retargeted_ass = None

    cmd, expect_audio = build_ffmpeg_command(
        ffmpeg_exe=ff,
        video_path=video_path,
        output_path=tmp_output,
        voiceover_path=voiceover_path,
        music_path=music_path,
        subtitle_path=burn_sub_path,
        options=options,
        target_duration=src_probe.duration_seconds + pad_s,
        pad_video_seconds=pad_s,
    )

    sem = _get_semaphore()
    timeout_s = _ffmpeg_timeout_seconds()
    acquired = sem.acquire(timeout=timeout_s)
    if not acquired:
        if retargeted_ass is not None:
            retargeted_ass.unlink(missing_ok=True)
        raise ComposerError("FFmpeg worker slot busy; timed out waiting for composition slot.")

    import tempfile

    try:
        if cancel_check and cancel_check():
            raise CompositionCancelledError("Composition cancelled before FFmpeg started.")

        with tempfile.TemporaryFile() as stderr_file:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
            )
            deadline = time.monotonic() + timeout_s
            while proc.poll() is None:
                if cancel_check and cancel_check():
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise CompositionCancelledError("Composition cancelled during FFmpeg execution.")
                if time.monotonic() > deadline:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise ComposerError(f"FFmpeg timed out after {timeout_s}s.")
                time.sleep(0.1)

            stderr_file.seek(0)
            stderr_bytes = stderr_file.read()
        if proc.returncode != 0:
            err_msg = (stderr_bytes or b"").decode("utf-8", errors="replace")[-400:]
            raise ComposerError(f"FFmpeg failed ({proc.returncode}): {err_msg}")

        final_probe = probe_media_file(tmp_output, expect_audio=expect_audio)
        tmp_output.replace(output_path)
        opts = options or ComposeOptions()
        return ComposeResult(
            output_path=output_path,
            probe=final_probe,
            used_voiceover=voiceover_path is not None,
            used_music=music_path is not None,
            used_subtitles=subtitle_path is not None and opts.burn_subtitles,
            used_ducking=bool(voiceover_path is not None and music_path is not None and opts.duck_music),
        )
    finally:
        sem.release()
        for leftover in (tmp_output, retargeted_ass):
            if leftover is not None and leftover.exists():
                try:
                    leftover.unlink()
                except OSError:
                    pass


def concat_video_clips(
    first_clip: Path,
    second_clip: Path,
    output_path: Path,
    *,
    aspect_ratio: str = "16:9",
) -> Path:
    """Normalize and concatenate two silent/video-only MP4 clips into output_path."""
    if aspect_ratio not in ASPECT_DIMENSIONS:
        raise ComposerError(f"Unsupported aspect ratio: {aspect_ratio}")
    tw, th = ASPECT_DIMENSIONS[aspect_ratio]
    ff, _ = check_ffmpeg_available()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_name(f"{output_path.stem}.concat.tmp{output_path.suffix}")
    if tmp_out.exists():
        tmp_out.unlink()

    norm = f"scale={tw}:{th}:force_original_aspect_ratio=decrease,pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps=24,format=yuv420p"
    fc = f"[0:v]{norm}[v0];[1:v]{norm}[v1];[v0][v1]concat=n=2:v=1:a=0[vout]"
    cmd = [
        ff, "-y",
        "-i", str(first_clip),
        "-i", str(second_clip),
        "-filter_complex", fc,
        "-map", "[vout]",
        "-an",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "20",
        "-threads", str(_ffmpeg_threads()),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(tmp_out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=_ffmpeg_timeout_seconds(), check=False)
    if res.returncode != 0:
        raise ComposerError(f"FFmpeg concat failed ({res.returncode}): {(res.stderr or '')[-300:]}")
    probe_media_file(tmp_out, expect_audio=False)
    tmp_out.replace(output_path)
    return output_path


def render_scene_banner_png(
    *,
    headline: str,
    subtext: str,
    width: int,
    dest_path: Path,
    primary_rgb: tuple[int, int, int] = (15, 76, 129),
    accent_rgb: tuple[int, int, int] = (212, 175, 55),
    height: int | None = None,
    logo_path: Path | None = None,
) -> Path:
    """Render a mobile-readable brand headline banner PNG for a multi-scene video.

    Everything scales with the output frame (the old banner was a fixed 136 px with 32/22 px text at
    every width). Text is wrapped and shrunk to fit inside the panel (never overflowing), Arabic is
    shaped and laid out right-to-left with the accent bar on the right, and the optional logo sits on
    a white rounded badge. The panel hugs its content (max 90% of the frame width).
    """
    from PIL import Image, ImageDraw, ImageFilter

    from video.animated.branding import load_scaled_logo, load_weighted_font
    from video.animated.typography import balance_lines, contains_arabic, shape_for_pillow, text_width

    W = int(width)
    H = int(height) if height else next((h for (w, h) in ASPECT_DIMENSIONS.values() if w == W), int(round(W * 9 / 16)))
    unit = min(W * 0.06, H * 0.05)  # 9:16 -> 43 px, 16:9 -> 36 px, 1:1 -> 54 px
    head_txt = " ".join((headline or "").split())
    sub_txt = " ".join((subtext or "").split())
    rtl = contains_arabic(head_txt) or (not head_txt and contains_arabic(sub_txt))

    pad = int(round(unit * 0.55))
    bar_w = max(6, int(round(unit * 0.14)))
    max_panel_w = int(W * 0.9)

    badge: Image.Image | None = None
    if logo_path is not None and Path(logo_path).is_file():
        try:
            bh = int(unit * 1.7)
            logo = load_scaled_logo(Path(logo_path), int(bh * 2.6), bh - int(unit * 0.5))
            bpad = int(unit * 0.25)
            badge = Image.new("RGBA", (logo.width + bpad * 2, logo.height + bpad * 2), (0, 0, 0, 0))
            ImageDraw.Draw(badge).rounded_rectangle([0, 0, badge.width - 1, badge.height - 1],
                                                    radius=int(badge.height * 0.25), fill=(255, 255, 255, 255))
            badge.alpha_composite(logo, (bpad, bpad))
        except OSError:
            badge = None

    text_max_w = max_panel_w - pad * 3 - bar_w - ((badge.width + pad) if badge is not None else 0)

    def _fit(text: str, base: float, weight: str, max_lines: int) -> tuple[Any, list[str]]:
        if not text:
            return None, []
        size = base
        while True:
            font = load_weighted_font(int(size), weight=weight, arabic=True)
            lines = balance_lines(text, font, text_max_w)
            if (len(lines) <= max_lines and all(text_width(font, ln) <= text_max_w for ln in lines)) or size <= base * 0.62:
                break
            size *= 0.92
        if len(lines) > max_lines:  # still too long at the minimum size: keep max_lines, ellipsize the last
            lines = lines[:max_lines]
            last = lines[-1]
            while last and text_width(font, last + "…") > text_max_w:
                last = last.rsplit(" ", 1)[0] if " " in last else last[:-1]
            lines[-1] = last + "…"
        return font, lines

    f_head, head_lines = _fit(head_txt, unit * 0.95, "bold", 2)
    f_sub, sub_lines = _fit(sub_txt, unit * 0.62, "semibold", 2)

    def _lh(font: Any) -> int:
        asc, desc = font.getmetrics()
        return int(asc + desc)

    block_h = sum(_lh(f_head) for _ in head_lines) + (int(unit * 0.15) if sub_lines and head_lines else 0)
    block_h += sum(_lh(f_sub) for _ in sub_lines)
    text_w = max([text_width(f_head, ln) for ln in head_lines] + [text_width(f_sub, ln) for ln in sub_lines] + [1])
    inner_h = max(block_h, badge.height if badge is not None else 0)
    panel_h = int(inner_h + pad * 2)
    panel_w = int(min(max_panel_w, text_w + pad * 3 + bar_w + ((badge.width + pad) if badge is not None else 0)))

    shadow_pad = int(unit * 0.35)
    img = Image.new("RGBA", (panel_w + shadow_pad * 2, panel_h + shadow_pad * 2), (0, 0, 0, 0))
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        [shadow_pad, shadow_pad + shadow_pad // 3, shadow_pad + panel_w, shadow_pad + panel_h + shadow_pad // 3],
        radius=int(unit * 0.45), fill=(0, 0, 0, 110),
    )
    img = shadow.filter(ImageFilter.GaussianBlur(shadow_pad / 2.5))
    draw = ImageDraw.Draw(img)
    x0, y0 = shadow_pad, shadow_pad
    draw.rounded_rectangle([x0, y0, x0 + panel_w - 1, y0 + panel_h - 1], radius=int(unit * 0.45),
                           fill=(primary_rgb[0], primary_rgb[1], primary_rgb[2], 235), outline=(255, 255, 255, 60), width=2)
    bar_inset = int(unit * 0.35)
    bar_x = x0 + panel_w - pad // 2 - bar_w if rtl else x0 + pad // 2
    draw.rounded_rectangle([bar_x, y0 + bar_inset, bar_x + bar_w, y0 + panel_h - bar_inset], radius=bar_w // 2,
                           fill=(*accent_rgb, 255))

    if badge is not None:
        bx = x0 + pad if rtl else x0 + panel_w - pad - badge.width
        img.alpha_composite(badge, (bx, y0 + (panel_h - badge.height) // 2))

    # Text column: left-aligned after the accent bar (LTR) or right-aligned before it (RTL).
    col_left = x0 + pad // 2 + bar_w + pad if not rtl else x0 + pad + ((badge.width + pad) if badge is not None else 0)
    col_right = x0 + panel_w - pad // 2 - bar_w - pad if rtl else x0 + panel_w - pad - (
        (badge.width + pad) if badge is not None else 0)
    y = y0 + (panel_h - block_h) // 2
    for font, lines, fill in ((f_head, head_lines, (255, 255, 255, 255)), (f_sub, sub_lines, (226, 236, 248, 245))):
        for ln in lines:
            shaped = shape_for_pillow(ln)
            lw = text_width(font, ln)
            x = col_right - lw if rtl else col_left
            draw.text((x, y), shaped, font=font, fill=fill)
            y += _lh(font)
        if lines and font is f_head:
            y += int(unit * 0.15) if sub_lines else 0

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest_path, format="PNG")
    return dest_path


def apply_banner_to_clip(
    clip_path: Path,
    banner_png: Path,
    output_path: Path,
    *,
    aspect_ratio: str = "16:9",
    trim_seconds: float | None = None,
) -> Path:
    """Scale/pad clip, optionally trim duration, and overlay a crisp brand headline banner."""
    if aspect_ratio not in ASPECT_DIMENSIONS:
        raise ComposerError(f"Unsupported aspect ratio: {aspect_ratio}")
    tw, th = ASPECT_DIMENSIONS[aspect_ratio]
    ff, _ = check_ffmpeg_available()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_name(f"{output_path.stem}.ban.tmp{output_path.suffix}")
    if tmp_out.exists():
        tmp_out.unlink()

    y_pos = int(round(th * (0.07 if th > tw else 0.06)))
    slide = int(round(th * 0.04))
    # Banner animates in like an edited lower-third: fades up while sliding down into place (eased).
    ease = "pow(1-min(1,max(0,(t-0.2)/0.5)),3)"
    fc = (
        f"[0:v]scale={tw}:{th}:force_original_aspect_ratio=decrease,"
        f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps=24,format=yuv420p[vb];"
        f"[1:v]format=rgba,fade=t=in:st=0.2:d=0.45:alpha=1[ban];"
        f"[vb][ban]overlay=x='(W-w)/2':y='{y_pos}-{slide}*{ease}':eval=frame:shortest=1,format=yuv420p[vout]"
    )
    cmd = [ff, "-y", "-i", str(clip_path), "-loop", "1", "-framerate", "24", "-i", str(banner_png)]
    if trim_seconds and trim_seconds > 1.0:
        cmd.extend(["-t", f"{trim_seconds:.2f}"])
    cmd.extend([
        "-filter_complex", fc,
        "-map", "[vout]",
        "-an",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "20",
        "-threads", str(_ffmpeg_threads()),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(tmp_out),
    ])
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=_ffmpeg_timeout_seconds(), check=False)
    if res.returncode != 0:
        raise ComposerError(f"FFmpeg banner overlay failed ({res.returncode}): {(res.stderr or '')[-300:]}")
    probe_media_file(tmp_out, expect_audio=False)
    tmp_out.replace(output_path)
    return output_path


def concat_many_clips(
    clips: list[Path],
    output_path: Path,
    *,
    aspect_ratio: str = "16:9",
) -> Path:
    """Normalize and concatenate 2+ MP4 clips into output_path."""
    if not clips:
        raise ComposerError("At least one clip is required for concat.")
    if len(clips) == 1:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(clips[0].read_bytes())
        return output_path
    if aspect_ratio not in ASPECT_DIMENSIONS:
        raise ComposerError(f"Unsupported aspect ratio: {aspect_ratio}")
    tw, th = ASPECT_DIMENSIONS[aspect_ratio]
    ff, _ = check_ffmpeg_available()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_name(f"{output_path.stem}.mcat.tmp{output_path.suffix}")
    if tmp_out.exists():
        tmp_out.unlink()

    norm = f"scale={tw}:{th}:force_original_aspect_ratio=decrease,pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps=24,format=yuv420p"
    cmd = [ff, "-y"]
    fc_parts = []
    v_labels = []
    for idx, clip in enumerate(clips):
        cmd.extend(["-i", str(clip)])
        fc_parts.append(f"[{idx}:v]{norm}[v{idx}]")
        v_labels.append(f"[v{idx}]")
    fc_parts.append(f"{''.join(v_labels)}concat=n={len(clips)}:v=1:a=0[vout]")

    cmd.extend([
        "-filter_complex", ";".join(fc_parts),
        "-map", "[vout]",
        "-an",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "20",
        "-threads", str(_ffmpeg_threads()),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(tmp_out),
    ])
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=_ffmpeg_timeout_seconds(), check=False)
    if res.returncode != 0:
        raise ComposerError(f"FFmpeg multi-concat failed ({res.returncode}): {(res.stderr or '')[-300:]}")
    probe_media_file(tmp_out, expect_audio=False)
    tmp_out.replace(output_path)
    return output_path
