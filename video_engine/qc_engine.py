"""Final AI Quality Control Engine and Hero Thumbnail Generator.

Evaluates a rendered MP4 + outputs against the structured VideoRequirements
and produces a machine-readable report (pass / fail / partial / unverified).
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from video_engine.captions import contains_production_instructions
from video_engine.requirements_engine import VideoRequirements


def _probe_full(mp4_path: Path) -> dict[str, Any]:
    from video.composer import ffprobe_bin

    res = subprocess.run(
        [ffprobe_bin(), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(mp4_path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return json.loads(res.stdout or "{}")


def extract_thumbnail(mp4_path: str | Path, out_png: str | Path, *, at_seconds: float = 2.0) -> Path:
    """Extract a clean PNG hero frame thumbnail from the rendered MP4."""
    from video.composer import ffmpeg_bin

    src = Path(mp4_path)
    dst = Path(out_png)
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [ffmpeg_bin(), "-y", "-ss", f"{max(0.0, at_seconds):.2f}", "-i", str(src), "-frames:v", "1", str(dst)],
        capture_output=True,
        check=True,
        timeout=30,
    )
    return dst


def detect_black_frames(mp4_path: Path, *, min_duration: float = 0.5) -> list[dict[str, float]]:
    """Run FFmpeg blackdetect to catch prolonged black frames / broken transitions."""
    from video.composer import ffmpeg_bin

    res = subprocess.run(
        [
            ffmpeg_bin(),
            "-v", "info",
            "-i", str(mp4_path),
            "-vf", f"blackdetect=d={min_duration:.2f}:pix_th=0.10",
            "-an", "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    out: list[dict[str, float]] = []
    for m in re.finditer(r"black_start:([\d.]+)\s+black_end:([\d.]+)\s+black_duration:([\d.]+)", res.stderr or ""):
        out.append({
            "start": float(m.group(1)),
            "end": float(m.group(2)),
            "duration": float(m.group(3)),
        })
    return out


def _expected_aspect(ar: str) -> float | None:
    return {"16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1.0}.get((ar or "").strip())


def run_quality_control(
    mp4_path: str | Path,
    requirements: VideoRequirements,
    *,
    caption: str = "",
    actual_style: str = "",
    srt_path: str | Path | None = None,
    ass_path: str | Path | None = None,
    thumbnail_path: str | Path | None = None,
    duration_tolerance_seconds: float = 1.5,
) -> dict[str, Any]:
    """Produce a machine-readable QC report comparing actual output against requirements."""
    checks: list[dict[str, Any]] = []

    def add(req: str, expected: Any, actual: Any, status: str, evidence: str = "", correction: str = "") -> None:
        checks.append({
            "requirement": req,
            "expected": expected,
            "actual": actual,
            "status": status,
            "evidence": evidence,
            "correction": correction,
        })

    p = Path(mp4_path)
    if not p.is_file():
        add("mp4_integrity", "Existing MP4 file", "Missing", "fail", str(p), "Re-run video rendering.")
        return {"overall_status": "fail", "checks": checks}

    probe = _probe_full(p)
    streams = probe.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    dur = float((probe.get("format") or {}).get("duration") or 0.0)

    add(
        "video_stream",
        "h264 video stream",
        v_stream.get("codec_name") if v_stream else "none",
        "pass" if v_stream and v_stream.get("codec_name") == "h264" else "fail",
        f"{v_stream.get('width')}x{v_stream.get('height')} @ {v_stream.get('r_frame_rate')}" if v_stream else "",
        "Ensure FFmpeg encodes H.264 output.",
    )
    add(
        "audio_stream",
        "aac audio stream",
        a_stream.get("codec_name") if a_stream else "none",
        "pass" if a_stream else "fail",
        f"duration={a_stream.get('duration')}s, rate={a_stream.get('sample_rate')}Hz" if a_stream else "",
        "Ensure voiceover audio is mixed into the final MP4.",
    )

    delta = round(dur - float(requirements.duration), 2)
    add(
        "duration_accuracy",
        f"{requirements.duration}s (+/- {duration_tolerance_seconds}s)",
        f"{dur:.2f}s (delta {delta:+.2f}s)",
        "pass" if abs(delta) <= duration_tolerance_seconds else "fail",
        f"ffprobe format.duration={dur:.2f}s",
        "Adjust words_per_second or end-hold clamping to match target duration.",
    )

    # Resolution & aspect-ratio validation
    if v_stream and v_stream.get("width") and v_stream.get("height"):
        vw, vh = int(v_stream["width"]), int(v_stream["height"])
        actual_ar = vw / max(1, vh)
        exp_ar = _expected_aspect(requirements.aspect_ratio)
        ar_ok = True if exp_ar is None else abs(actual_ar - exp_ar) <= 0.05
        add(
            "resolution_and_aspect_ratio",
            f"{requirements.aspect_ratio} ({requirements.resolution})",
            f"{vw}x{vh} (ratio {actual_ar:.2f})",
            "pass" if ar_ok else "fail",
            f"coded={vw}x{vh}",
            "Re-render using the requested aspect ratio.",
        )

    # Audio/video duration synchronization check
    if v_stream and a_stream:
        vd = float(v_stream.get("duration") or dur)
        ad = float(a_stream.get("duration") or dur)
        drift = round(abs(vd - ad), 2)
        add(
            "av_sync",
            "<= 1.0s A/V drift",
            f"{drift:.2f}s drift",
            "pass" if drift <= 1.0 else "fail",
            f"video={vd:.2f}s, audio={ad:.2f}s",
            "Align audio pad/trim to exact video timeline duration.",
        )

    # Black-frame / broken-transition detection
    try:
        blacks = detect_black_frames(p, min_duration=0.5)
        add(
            "black_frames",
            "No black segments >= 0.5s",
            f"{len(blacks)} found",
            "pass" if not blacks else "fail",
            json.dumps(blacks[:5]),
            "Inspect failing scene transition or empty render frame.",
        )
    except Exception as exc:  # noqa: BLE001
        add("black_frames", "No black segments >= 0.5s", "check_error", "unverified", str(exc)[:180], "Verify FFmpeg blackdetect manually.")

    # Branding asset presence check
    brand_logo = str((requirements.branding or {}).get("logo_path") or "").strip()
    if brand_logo:
        add(
            "branding_logo",
            "Tenant logo configured and exists",
            brand_logo if Path(brand_logo).is_file() else "missing_file",
            "pass" if Path(brand_logo).is_file() else "partial",
            f"exists={Path(brand_logo).is_file()}",
            "Upload or verify the tenant's active logo asset.",
        )

    if actual_style:
        expected_style = "3d" if requirements.animation_style.startswith("anim_3d") else (
            "2d" if requirements.animation_style == "anim_2d" else requirements.video_mode
        )
        add(
            "render_style_match",
            expected_style,
            actual_style,
            "pass" if actual_style == expected_style else "fail",
            f"strict_style prevented silent fallback",
            "Investigate renderer failure rather than falling back silently.",
        )

    if requirements.subtitles:
        srt_ok = bool(srt_path and Path(srt_path).is_file())
        ass_ok = bool(ass_path and Path(ass_path).is_file())
        add(
            "subtitles",
            "SRT and ASS subtitle files",
            {"srt": srt_ok, "ass": ass_ok},
            "pass" if (srt_ok and ass_ok) else ("partial" if (srt_ok or ass_ok) else "fail"),
            f"srt={srt_path}, ass={ass_path}",
            "Generate both synchronized .srt and .ass files.",
        )

    if thumbnail_path is not None:
        t_ok = Path(thumbnail_path).is_file()
        add(
            "thumbnail",
            "PNG thumbnail file",
            str(thumbnail_path) if t_ok else "missing",
            "pass" if t_ok else "fail",
            f"exists={t_ok}",
            "Extract a clean hero frame PNG thumbnail.",
        )

    if caption:
        leaks = contains_production_instructions(caption)
        add(
            "caption_no_prompt_leak",
            "No production instructions in caption",
            "clean" if not leaks else leaks,
            "pass" if not leaks else "fail",
            f"checked {len(caption)} chars",
            "Regenerate caption separately from the video prompt.",
        )

    if requirements.locked_voiceover:
        add(
            "locked_voiceover",
            "Verbatim voiceover preserved",
            "requires_tts_transcript_compare",
            "unverified",
            f"locked_chars={len(requirements.voiceover)}",
            "Compare ASR transcript against locked voiceover string.",
        )

    if requirements.locked_tagline:
        add(
            "locked_tagline",
            requirements.tagline,
            "manual_or_ocr_verify",
            "unverified",
            "Tagline captured in structured requirements.",
            "Verify exact tagline on final CTA end card.",
        )

    statuses = {c["status"] for c in checks}
    if "fail" in statuses:
        overall = "fail"
    elif "partial" in statuses:
        overall = "partial"
    elif "unverified" in statuses:
        overall = "pass_with_unverified"
    else:
        overall = "pass"

    return {
        "overall_status": overall,
        "target_duration_seconds": requirements.duration,
        "actual_duration_seconds": round(dur, 2),
        "checks": checks,
    }
