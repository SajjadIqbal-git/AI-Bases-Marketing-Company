"""Timing: script -> voice-locked scene timeline, word timestamps, timeline JSON, subtitles, Arabic shaping.

* :func:`word_timings` - every spoken word's start / end (local whisper, aligned to the script).
* :func:`build_scene_timeline` - the scene-video timeline (:class:`video.animated.studio3d.Studio3DTimeline`
  without a presenter): scene N starts when its first word is spoken; titles, chips, captions and the
  printed invoice are laid out on it.
* :func:`scene_timeline_json` / :func:`write_timeline_json` - ``<name>_timeline.json``.
* :func:`shape_rtl` - Arabic shaping + right-to-left ordering for text drawn with Pillow.

Word-synced subtitle files:

* ``.ass`` (Advanced SubStation Alpha): karaoke highlighting - each word turns the brand accent colour at the
  moment it is spoken (``\\k`` tags) - bold font, outline + drop shadow, and margins that keep the text out
  of the platform UI (portrait: above the bottom ~22% where TikTok / Reels / Shorts put captions and buttons,
  and clear of the right-hand action buttons).
* ``.srt``: plain timed chunks, for platforms that take an uploaded caption file (YouTube, LinkedIn,
  Facebook) and for editing.

The videos already have the same captions burned in by the renderer; these files are for upload / editing,
or to burn instead with ``ffmpeg -vf subtitles=video.ass``. Arabic text is written as plain Unicode: libass
shapes and orders right-to-left text itself (pre-reshaping, as Pillow needs, would break it here).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from video_engine.config import brand_for, frame_size


def word_timings(voice: Path, script: str, *, language: str = "en") -> tuple[list[Any], np.ndarray, str]:
    """(timed words, per-frame voice loudness, method) for a voiceover WAV and the script it reads."""
    from video.animated.visemes import word_timings as _word_timings

    return _word_timings(voice, script, language=language)


def build_scene_timeline(*, plan: Any, words: list[Any], loudness: np.ndarray, audio_seconds: float,
                         company: dict[str, Any] | None, aspect_ratio: str, backdrops: dict[str, Path] | None = None,
                         style: str = "realistic", target_seconds: float | None = None) -> Any:
    """Voice-locked timeline of a scene video (no presenter). ``style`` "2d" / "3d" reserves room for the
    drawn character (the printed invoice moves aside for it)."""
    from video.animated.studio3d import Studio3DTimeline

    width, height = frame_size(aspect_ratio)
    tl = Studio3DTimeline(plan=plan, words=words, loudness=loudness, pack=None, backdrops=dict(backdrops or {}),
                          brand=brand_for(company), width=width, height=height, audio_seconds=audio_seconds,
                          bg_character=style in ("2d", "3d"), target_seconds=target_seconds)
    tl.scene_style = style
    return tl


def scene_timeline_json(tl: Any) -> dict[str, Any]:
    """Scene-by-scene timing of a built timeline (plus setting / shot / gestures for 2D and 3D)."""
    from video.animated.studio3d import scene_timeline

    return scene_timeline(tl)


def write_timeline_json(tl: Any, path: Path) -> Path:
    """Write :func:`scene_timeline_json` to ``path`` (UTF-8, Arabic kept readable)."""
    path.write_text(json.dumps(scene_timeline_json(tl), ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def shape_rtl(text: str) -> str:
    """Arabic text shaped and reordered for Pillow (arabic-reshaper + python-bidi); other text unchanged.
    Do not use for ``.ass`` files: libass shapes Arabic itself."""
    from video.animated.typography import shape_for_pillow

    return shape_for_pillow(text)


_END = re.compile(r"[.!?؟،,:;]$")


def chunk_words(words: Sequence[Any], *, max_words: int = 7, max_gap: float = 0.55) -> list[list[Any]]:
    """Group timed words into caption chunks: break on sentence ends, pauses and a word limit."""
    chunks: list[list[Any]] = []
    cur: list[Any] = []
    for w in words:
        if cur and (len(cur) >= max_words or w.start - cur[-1].end > max_gap):
            chunks.append(cur)
            cur = []
        cur.append(w)
        if _END.search(w.text) and len(cur) >= 3:
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def _ts_ass(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ts_srt(t: float) -> str:
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ass_colour(rgb: tuple[int, int, int], alpha: int = 0) -> str:
    r, g, b = rgb
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def _clean(text: str) -> str:
    return re.sub(r"[{}\\]", "", text).strip()


def ass_document(words: Sequence[Any], *, width: int, height: int, language: str = "en",
                 accent: tuple[int, int, int] | None = None, navy: tuple[int, int, int] = (20, 43, 74)) -> str:
    """``.ass`` karaoke subtitles: each word turns ``accent`` as it is spoken; bold, outlined, drop shadow;
    margins keep the text clear of the platform UI (portrait: above the bottom 22%, left of the right 17%)."""
    accent = accent or (21, 154, 156)
    portrait = height > width
    unit = min(width, height)
    size = int(unit * (0.062 if portrait else 0.052))
    margin_v = int(height * (0.22 if portrait else 0.08))
    margin_l = int(width * 0.08)
    margin_r = int(width * (0.17 if portrait else 0.08))  # TikTok / Reels action buttons sit on the right
    font = "Segoe UI Semibold" if language != "ar" else "Segoe UI"
    head = [
        "[Script Info]",
        "; Postroom word-synced captions",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
        # Karaoke: SecondaryColour = not yet spoken (white), PrimaryColour = spoken (accent).
        f"Style: Word,{font},{size},{_ass_colour(accent)},{_ass_colour((255, 255, 255))},{_ass_colour(navy)},"
        f"{_ass_colour((0, 0, 0), 0x70)},-1,0,0,0,100,100,0,0,1,{max(2, size // 12)},{max(1, size // 20)},2,"
        f"{margin_l},{margin_r},{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    lines = []
    chunks = chunk_words(words)
    for i, ch in enumerate(chunks):
        start = ch[0].start - 0.05
        nxt = chunks[i + 1][0].start - 0.05 if i + 1 < len(chunks) else ch[-1].end + 0.8
        end = min(nxt, ch[-1].end + 0.5)
        parts = [r"{\fad(80,60)}"]
        lead = int(round((ch[0].start - start) * 100))
        if lead > 0:
            parts.append(rf"{{\k{lead}}}")
        for j, w in enumerate(ch):
            until = ch[j + 1].start if j + 1 < len(ch) else w.end
            k = max(1, int(round((until - w.start) * 100)))
            parts.append(rf"{{\k{k}}}{_clean(w.text)}" + (" " if j + 1 < len(ch) else ""))
        lines.append(f"Dialogue: 0,{_ts_ass(start)},{_ts_ass(end)},Word,,0,0,0,,{''.join(parts)}")
    return "\n".join(head + lines) + "\n"


def write_ass(words: Sequence[Any], path: Path, *, width: int, height: int, language: str = "en",
              accent: tuple[int, int, int] | None = None) -> Path:
    """Write :func:`ass_document` to ``path`` (UTF-8 with BOM, as most subtitle tools expect)."""
    path.write_text(ass_document(words, width=width, height=height, language=language, accent=accent),
                    encoding="utf-8-sig")
    return path


def srt_document(words: Sequence[Any]) -> str:
    """Plain timed ``.srt`` chunks (up to 9 words) for platforms that take a caption file."""
    out = []
    chunks = chunk_words(words, max_words=9)
    for i, ch in enumerate(chunks, 1):
        nxt = chunks[i][0].start if i < len(chunks) else ch[-1].end + 0.8
        end = min(nxt - 0.02, ch[-1].end + 0.5)
        out.append(f"{i}\n{_ts_srt(ch[0].start)} --> {_ts_srt(end)}\n{' '.join(_clean(w.text) for w in ch)}\n")
    return "\n".join(out)


def write_srt(words: Sequence[Any], path: Path) -> Path:
    """Write :func:`srt_document` to ``path``."""
    path.write_text(srt_document(words), encoding="utf-8")
    return path


__all__ = ["ass_document", "build_scene_timeline", "chunk_words", "scene_timeline_json", "shape_rtl", "srt_document",
           "word_timings", "write_ass", "write_srt", "write_timeline_json"]
