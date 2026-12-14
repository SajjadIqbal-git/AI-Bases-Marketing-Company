"""Final assembly with local FFmpeg: encode the rendered frames, mix voice + music, resize for each platform,
check the printed invoice's QR code, and clean up temporary files.

The invoice (ZATCA phase-1 TLV QR) is drawn into the frames by the timeline when the script talks about
invoices; :func:`verify_invoice_qr` decodes it back from the finished video. All FFmpeg calls are capped at
``FFMPEG_THREADS`` (default 2) and only one video renders at a time.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from video_engine.config import MUSIC_FILE, limits

logger = logging.getLogger("postroom.video_engine.compositor")


def ffmpeg_exe() -> str:
    """The FFmpeg binary (FFMPEG_PATH, else the one on PATH)."""
    from video.composer import ffmpeg_bin

    return ffmpeg_bin()


def encode(tl: Any, output_path: Path, *, feeder: Any = None, cancel_check: Callable[[], bool] | None = None) -> Path:
    """Render every frame of timeline ``tl`` (backgrounds streamed by ``feeder``) into a silent H.264 MP4.
    The feeder is always closed afterwards (this also shuts down the 3D browser)."""
    from video.animated.studio3d import encode_timeline

    try:
        return encode_timeline(tl, output_path, feeder=feeder, cancel_check=cancel_check).output_path
    finally:
        if feeder is not None:
            feeder.close()


def mix_audio(silent: Path, voice: Path, output_path: Path, *, voice_seconds: float, music: Path | None = None,
              music_volume: float = 0.13) -> Path:
    """Voice + looped background music, ducked under the voice (sidechain) and faded out after the last
    word; video stream copied. Without a music file the voice alone is used."""
    music = music or MUSIC_FILE
    fade_at = max(0.0, float(voice_seconds) + 0.9)
    cmd = [ffmpeg_exe(), "-v", "error", "-y", "-i", str(silent), "-i", str(voice)]
    if music.is_file():
        cmd += ["-stream_loop", "-1", "-i", str(music), "-filter_complex",
                f"[2:a]volume={music_volume}[m];[1:a]apad,asplit=2[v1][v2];"
                "[m][v1]sidechaincompress=threshold=0.05:ratio=6:attack=20:release=300[md];"
                f"[v2][md]amix=inputs=2:duration=first:normalize=0,afade=t=out:st={fade_at:.2f}:d=1.2[a]",
                "-map", "0:v", "-map", "[a]"]
    else:
        cmd += ["-filter_complex", "[1:a]apad[a]", "-map", "0:v", "-map", "[a]"]
    cmd += ["-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-threads", str(limits().ffmpeg_threads), "-shortest",
            "-movflags", "+faststart", str(output_path)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True, timeout=600)
    return output_path


def export_platform_versions(src: Path, out_dir: Path, *, platforms: list[str] | None = None) -> dict[str, Path]:
    """Re-encode ``src`` at each platform's recommended size (same picture, no letterbox): a 9:16 source makes
    the vertical versions, a 16:9 source the LinkedIn / X ones. Platforms sharing a size share one file."""
    from video.composer import ffprobe_bin
    from video_engine.captions import PLATFORMS

    out_dir.mkdir(parents=True, exist_ok=True)
    probe = subprocess.run([ffprobe_bin(), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(src)], capture_output=True, text=True, check=True).stdout.strip()
    w, h = (int(v) for v in probe.split(",")[:2])
    src_portrait = h > w
    done: dict[str, Path] = {}
    sizes_done: dict[tuple[int, int], Path] = {}
    for p in platforms or list(PLATFORMS):
        tw, th = PLATFORMS[p]["size"]
        if (th > tw) != src_portrait:
            continue  # wrong orientation for this source
        if (tw, th) in sizes_done:
            done[p] = sizes_done[(tw, th)]
            continue
        dest = out_dir / f"{src.stem}_{tw}x{th}.mp4"
        subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-i", str(src), "-vf",
                        f"scale={tw}:{th}:flags=lanczos,setsar=1", "-c:v", "libx264", "-preset", limits().ffmpeg_preset, "-crf", "20",
                        "-threads", str(limits().ffmpeg_threads), "-profile:v", "high", "-pix_fmt", "yuv420p", "-r", "30",
                        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(dest)],
                       check=True, timeout=900)
        sizes_done[(tw, th)] = dest
        done[p] = dest
    return done


def verify_invoice_qr(video: Path, *, every: float = 0.5) -> list[dict[int, str]]:
    """Decode every distinct invoice QR code visible in ``video`` (one frame per ``every`` seconds). Returns the
    ZATCA TLV fields of each (1 seller, 2 VAT number, 3 time, 4 total, 5 VAT); [] when none is found or FFmpeg
    lacks the QR decoder."""
    from PIL import Image

    from video.animated.invoice_card import decode_qr, parse_zatca_tlv

    found: list[str] = []
    with tempfile.TemporaryDirectory(prefix="qrcheck-") as tmp:
        subprocess.run([ffmpeg_exe(), "-v", "error", "-i", str(video), "-vf", f"fps={1 / every:.3f}",
                        str(Path(tmp) / "f%04d.png")], check=True, timeout=300)
        for f in sorted(Path(tmp).glob("f*.png")):
            with Image.open(f) as im:
                for q in decode_qr(im.convert("RGB")):
                    if q not in found:
                        found.append(q)
    return [parse_zatca_tlv(q) for q in found]


def prune_cache(max_age_days: float | None = None) -> int:
    """Delete cached downloads older than FREE_MEDIA_MAX_DAYS (default 14). Returns the number removed."""
    from video_engine import ai_clients

    days = limits().media_max_days if max_age_days is None else max_age_days
    root = ai_clients.CACHE_DIR
    if not root.is_dir() or days <= 0:
        return 0
    cutoff = time.time() - days * 86400
    n = 0
    for p in root.rglob("*"):
        try:
            if p.is_file() and p.stat().st_mtime < cutoff:
                p.unlink()
                n += 1
        except OSError:
            pass
    return n


def cleanup(*paths: Path) -> None:
    """Delete temporary files and folders (missing ones are ignored)."""
    for p in paths:
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)


__all__ = ["cleanup", "encode", "export_platform_versions", "ffmpeg_exe", "mix_audio", "prune_cache", "verify_invoice_qr"]
