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
    duck_music: bool = True
    fade_seconds: float = 0.5
    burn_subtitles: bool = True
    subtitle_fonts_dir: Path | None = None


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
) -> tuple[list[str], bool]:
    """
    Build a safe, list-based FFmpeg command (no shell=True) for composition.
    Returns (cmd_args, expect_audio).
    """
    opts = options or ComposeOptions()
    if opts.aspect_ratio not in ASPECT_DIMENSIONS:
        raise ComposerError(f"Unsupported aspect ratio: {opts.aspect_ratio}")
    tw, th = ASPECT_DIMENSIONS[opts.aspect_ratio]

    cmd: list[str] = [ffmpeg_exe, "-y", "-i", str(video_path)]
    vo_idx: int | None = None
    music_idx: int | None = None
    next_idx = 1

    if voiceover_path is not None:
        cmd.extend(["-i", str(voiceover_path)])
        vo_idx = next_idx
        next_idx += 1

    if music_path is not None:
        cmd.extend(["-stream_loop", "-1", "-i", str(music_path)])
        music_idx = next_idx
        next_idx += 1

    # Video filter chain: aspect scale/pad + optional ASS/SRT subtitle burn-in
    vf_parts = [
        f"scale={tw}:{th}:force_original_aspect_ratio=decrease",
        f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2:color=black",
        "setsar=1",
    ]
    if subtitle_path is not None and opts.burn_subtitles:
        esc = _escape_filter_path(subtitle_path)
        if subtitle_path.suffix.lower() == ".ass":
            if opts.subtitle_fonts_dir and opts.subtitle_fonts_dir.is_dir():
                fdir = _escape_filter_path(opts.subtitle_fonts_dir)
                vf_parts.append(f"ass='{esc}':fontsdir='{fdir}'")
            else:
                vf_parts.append(f"ass='{esc}'")
        else:
            vf_parts.append(f"subtitles='{esc}'")

    filter_chains = [f"[0:v]{','.join(vf_parts)}[vout]"]
    expect_audio = vo_idx is not None or music_idx is not None

    fade_s = max(0.0, min(2.0, float(opts.fade_seconds)))
    vol = max(0.0, min(1.0, float(opts.music_volume)))

    if vo_idx is not None and music_idx is not None:
        music_filter = f"[{music_idx}:a]volume={vol:.2f}"
        if fade_s > 0:
            music_filter += f",afade=t=in:st=0:d={fade_s:.2f}"
        music_filter += "[mus]"
        filter_chains.append(music_filter)
        if opts.duck_music:
            filter_chains.append(
                f"[{vo_idx}:a]asplit=2[vo_sc][vo_mix];"
                "[mus][vo_sc]sidechaincompress=threshold=0.03:ratio=6:attack=20:release=250[ducked];"
                "[vo_mix][ducked]amix=inputs=2:duration=first:normalize=0[aout]"
            )
        else:
            filter_chains.append(f"[{vo_idx}:a][mus]amix=inputs=2:duration=first:normalize=0[aout]")
    elif vo_idx is not None:
        filter_chains.append(f"[{vo_idx}:a]anull[aout]")
    elif music_idx is not None:
        music_filter = f"[{music_idx}:a]volume={vol:.2f}"
        if fade_s > 0:
            music_filter += f",afade=t=in:st=0:d={fade_s:.2f}"
        if target_duration and fade_s > 0 and target_duration > fade_s:
            fade_out_st = max(0.0, target_duration - fade_s)
            music_filter += f",afade=t=out:st={fade_out_st:.2f}:d={fade_s:.2f}"
        music_filter += "[aout]"
        filter_chains.append(music_filter)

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

    cmd, expect_audio = build_ffmpeg_command(
        ffmpeg_exe=ff,
        video_path=video_path,
        output_path=tmp_output,
        voiceover_path=voiceover_path,
        music_path=music_path,
        subtitle_path=subtitle_path,
        options=options,
        target_duration=src_probe.duration_seconds,
    )

    sem = _get_semaphore()
    timeout_s = _ffmpeg_timeout_seconds()
    acquired = sem.acquire(timeout=timeout_s)
    if not acquired:
        raise ComposerError("FFmpeg worker slot busy; timed out waiting for composition slot.")

    try:
        if cancel_check and cancel_check():
            raise CompositionCancelledError("Composition cancelled before FFmpeg started.")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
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

        _, stderr_bytes = proc.communicate()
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
        if tmp_output.exists():
            try:
                tmp_output.unlink()
            except OSError:
                pass
