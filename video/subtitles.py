"""Independent subtitle engine supporting EN, AR, Both, or None with RTL Arabic shaping."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import generate

logger = logging.getLogger("postroom.video.subtitles")

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
RLE = "\u202B"
PDF = "\u202C"
RLM = "\u200F"


class SubtitleError(Exception):
    """Raised when subtitle generation or alignment fails."""


@dataclass(frozen=True)
class SubtitleStyle:
    font_name: str = "Tahoma"
    font_size: int = 20
    position: str = "bottom"  # "bottom" | "top" | "center"
    background_opacity: float = 0.6

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SubtitleSegment:
    index: int
    start_seconds: float
    end_seconds: float
    text_en: str = ""
    text_ar: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def format_arabic_rtl(text: str) -> str:
    """Wrap Arabic text with RTL embedding and marker so punctuation and bidi render cleanly."""
    clean = " ".join((text or "").split())
    if not clean:
        return ""
    if _ARABIC_RE.search(clean):
        return f"{RLE}{RLM}{clean}{PDF}"
    return clean


def wrap_caption_lines(text: str, *, max_chars_per_line: int = 42) -> str:
    words = (text or "").split()
    if not words:
        return ""
    lines: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for word in words:
        add = len(word) + (1 if cur else 0)
        if cur and cur_len + add > max_chars_per_line:
            lines.append(" ".join(cur))
            cur = [word]
            cur_len = len(word)
        else:
            cur.append(word)
            cur_len += add
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines[:2])


def _split_clauses(script: str) -> list[str]:
    clean = " ".join((script or "").split())
    if not clean:
        return []
    parts = re.split(r"(?<=[.!؟?،,;:])\s+", clean)
    clauses = [p.strip() for p in parts if p.strip()]
    return clauses or [clean]


def align_script_to_duration(script: str, total_duration_seconds: float) -> list[tuple[float, float, str]]:
    """Distribute script clauses across actual audio/video duration proportionally by word weight."""
    clauses = _split_clauses(script)
    if not clauses:
        return []
    dur = max(0.5, float(total_duration_seconds))
    weights = [max(1, len(c.split())) for c in clauses]
    total_w = sum(weights)
    cursor = 0.0
    out: list[tuple[float, float, str]] = []
    for idx, (clause, w) in enumerate(zip(clauses, weights)):
        slice_len = dur * (w / total_w) if idx < len(clauses) - 1 else max(0.2, dur - cursor)
        start = round(cursor, 3)
        end = round(min(dur, cursor + slice_len), 3)
        if end <= start:
            end = round(start + 0.2, 3)
        out.append((start, end, clause))
        cursor = end
    return out


def align_audio_with_faster_whisper(
    audio_path: Path,
    *,
    language: str | None = None,
) -> list[tuple[float, float, str]]:
    """Align spoken audio segments using local faster-whisper (CPU int8)."""
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SubtitleError("faster-whisper is not installed.") from exc

    model_size = os.getenv("WHISPER_MODEL_SIZE", "tiny").strip() or "tiny"
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments_iter, _info = model.transcribe(
        str(audio_path),
        language=language if language in ("en", "ar") else None,
        word_timestamps=False,
    )
    results: list[tuple[float, float, str]] = []
    for seg in segments_iter:
        txt = (seg.text or "").strip()
        if txt:
            results.append((round(float(seg.start), 3), round(float(seg.end), 3), txt))
    if not results:
        raise SubtitleError("faster-whisper produced no speech segments.")
    return results


def translate_script(
    script: str,
    *,
    source_lang: str,
    target_lang: str,
    provider: str = "openai",
) -> str:
    """Translate an approved script between English and Arabic using the configured LLM client."""
    clean = (script or "").strip()
    if not clean or source_lang == target_lang:
        return clean
    client = generate.chat_client(provider)
    model = generate.default_model(provider)
    target_name = "Modern Standard Arabic" if target_lang == "ar" else "English"
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    f"Translate the marketing voiceover script accurately into {target_name}. "
                    "Return only the translated text with proper punctuation and no commentary."
                ),
            },
            {"role": "user", "content": clean},
        ],
        temperature=0.2,
    )
    translated = (resp.choices[0].message.content or "").strip()
    if not translated:
        raise SubtitleError("Translation returned empty text.")
    return translated


def _fmt_srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    hh, rem = divmod(ms, 3600000)
    mm, rem = divmod(rem, 60000)
    ss, millis = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{millis:03d}"


def _fmt_ass_time(seconds: float) -> str:
    cs = max(0, int(round(seconds * 100)))
    hh, rem = divmod(cs, 360000)
    mm, rem = divmod(rem, 6000)
    ss, centis = divmod(rem, 100)
    return f"{hh:d}:{mm:02d}:{ss:02d}.{centis:02d}"


def render_srt(segments: list[SubtitleSegment], *, subtitle_language: str) -> str:
    lines: list[str] = []
    for seg in segments:
        blocks: list[str] = []
        if subtitle_language in ("en", "both") and seg.text_en:
            blocks.append(wrap_caption_lines(seg.text_en))
        if subtitle_language in ("ar", "both") and seg.text_ar:
            blocks.append(format_arabic_rtl(wrap_caption_lines(seg.text_ar)))
        if not blocks:
            continue
        lines.append(str(seg.index))
        lines.append(f"{_fmt_srt_time(seg.start_seconds)} --> {_fmt_srt_time(seg.end_seconds)}")
        lines.extend(blocks)
        lines.append("")
    return "\n".join(lines)


def render_ass(
    segments: list[SubtitleSegment],
    *,
    subtitle_language: str,
    style: SubtitleStyle | None = None,
) -> str:
    st = style or SubtitleStyle()
    align_code = {"bottom": 2, "center": 5, "top": 8}.get(st.position, 2)
    alpha = max(0, min(255, int(round((1.0 - max(0.0, min(1.0, st.background_opacity))) * 255))))
    back_color = f"&H{alpha:02X}000000"
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1080\n"
        "PlayResY: 1080\n"
        "WrapStyle: 1\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{st.font_name},{st.font_size},&H00FFFFFF,&H000000FF,&H00000000,{back_color},"
        f"0,0,0,0,100,100,0,0,3,1,0,{align_code},36,36,42,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    events: list[str] = []
    for seg in segments:
        blocks: list[str] = []
        if subtitle_language in ("en", "both") and seg.text_en:
            blocks.append(wrap_caption_lines(seg.text_en).replace("\n", r"\N"))
        if subtitle_language in ("ar", "both") and seg.text_ar:
            blocks.append(format_arabic_rtl(wrap_caption_lines(seg.text_ar)).replace("\n", r"\N"))
        if not blocks:
            continue
        text = r"\N".join(blocks)
        events.append(
            f"Dialogue: 0,{_fmt_ass_time(seg.start_seconds)},{_fmt_ass_time(seg.end_seconds)},Default,,0,0,0,,{text}"
        )
    return header + "\n".join(events) + "\n"


def build_subtitles(
    *,
    subtitle_language: str,
    script_en: str = "",
    script_ar: str = "",
    audio_path: Path | None = None,
    audio_language: str = "none",
    duration_seconds: float = 5.0,
    style: SubtitleStyle | None = None,
    use_whisper: bool = True,
) -> dict[str, Any]:
    """
    Build independent EN/AR/Both subtitle segments aligned to actual audio (when present)
    or target duration, and render SRT + ASS outputs.
    """
    sub_lang = (subtitle_language or "none").strip().lower()
    if sub_lang not in ("none", "en", "ar", "both"):
        raise SubtitleError(f"Unsupported subtitle_language: {subtitle_language}")
    if sub_lang == "none":
        return {"subtitle_language": "none", "alignment_method": "none", "segments": [], "srt": "", "ass": ""}

    if sub_lang in ("en", "both") and not (script_en or "").strip():
        raise SubtitleError("English script text is required for English subtitles.")
    if sub_lang in ("ar", "both") and not (script_ar or "").strip():
        raise SubtitleError("Arabic script text is required for Arabic subtitles.")

    alignment_method = "proportional_duration"
    timed_primary: list[tuple[float, float, str]] = []

    if use_whisper and audio_path is not None and audio_path.is_file() and audio_language in ("en", "ar"):
        try:
            timed_primary = align_audio_with_faster_whisper(audio_path, language=audio_language)
            alignment_method = "faster_whisper"
        except Exception as exc:  # noqa: BLE001
            logger.info("faster-whisper alignment unavailable, falling back to duration alignment: %s", exc)

    if not timed_primary:
        primary_text = script_ar if (audio_language == "ar" and script_ar.strip()) else (script_en or script_ar)
        timed_primary = align_script_to_duration(primary_text, duration_seconds)

    en_clauses = _split_clauses(script_en) if sub_lang in ("en", "both") else []
    ar_clauses = _split_clauses(script_ar) if sub_lang in ("ar", "both") else []

    segments: list[SubtitleSegment] = []
    for idx, (start, end, txt) in enumerate(timed_primary, start=1):
        en_txt = ""
        ar_txt = ""
        if sub_lang in ("en", "both"):
            if audio_language == "en" and alignment_method == "faster_whisper":
                en_txt = txt
            elif en_clauses:
                en_txt = en_clauses[min(idx - 1, len(en_clauses) - 1)] if idx <= len(en_clauses) else ""
        if sub_lang in ("ar", "both"):
            if audio_language == "ar" and alignment_method == "faster_whisper":
                ar_txt = txt
            elif ar_clauses:
                ar_txt = ar_clauses[min(idx - 1, len(ar_clauses) - 1)] if idx <= len(ar_clauses) else ""
        if en_txt or ar_txt:
            segments.append(
                SubtitleSegment(
                    index=len(segments) + 1,
                    start_seconds=start,
                    end_seconds=end,
                    text_en=en_txt,
                    text_ar=ar_txt,
                )
            )

    return {
        "subtitle_language": sub_lang,
        "alignment_method": alignment_method,
        "segments": [s.to_dict() for s in segments],
        "srt": render_srt(segments, subtitle_language=sub_lang),
        "ass": render_ass(segments, subtitle_language=sub_lang, style=style),
    }
