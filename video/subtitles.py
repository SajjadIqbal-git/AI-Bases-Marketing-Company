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
    text_color: str = "#FFFFFF"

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


# Burn-in geometry. Sizes are expressed relative to the real output frame so captions read the same on
# 9:16, 16:9 and 1:1. The user's subtitle_font_size (12-48, default 20) is a relative scale: 20 = 100%.
DEFAULT_FONT_SIZE_SETTING = 20
MAX_CAPTION_LINES = 2
MAX_CAPTION_CHARS = 32
_AVG_CHAR_EM = 0.56  # average advance of a bold sans glyph, in em (Tahoma/Arial/Segoe Bold)
_DEFAULT_ASPECT_FOR_WRAP = "9:16"  # narrowest layout: safe line length when the target is unknown
_ASPECT_DIMS: dict[str, tuple[int, int]] = {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (1080, 1080)}
_SCALE_MARKER = "; PostroomFontScale:"


def _font_scale(font_size_setting: int | float | None) -> float:
    try:
        v = float(font_size_setting or DEFAULT_FONT_SIZE_SETTING)
    except (TypeError, ValueError):
        v = DEFAULT_FONT_SIZE_SETTING
    return max(0.5, min(2.5, v / DEFAULT_FONT_SIZE_SETTING))


def subtitle_metrics(width: int, height: int, *, font_scale: float = 1.0, position: str = "bottom") -> dict[str, int]:
    """Caption geometry for a WxH frame: bold ~6% of width / 5% of height, outline ~3px, lifted 18% off the bottom."""
    base = min(width * 0.06, height * 0.05)
    fontsize = max(14, int(round(base * font_scale)))
    unit = min(width, height) / 720.0
    margin_lr = int(round(width * 0.05))
    margin_v = int(round(height * (0.18 if position == "bottom" else 0.1 if position == "top" else 0.0)))
    avail_em = (width - 2 * margin_lr) / float(fontsize)
    max_chars = max(14, min(MAX_CAPTION_CHARS, int(avail_em / _AVG_CHAR_EM)))
    return {
        "fontsize": fontsize,
        "outline": max(2, int(round(3 * unit * min(1.6, font_scale)))),
        "shadow": max(1, int(round(2 * unit))),
        "margin_lr": margin_lr,
        "margin_v": margin_v,
        "max_chars": max_chars,
    }


def wrap_caption_lines(text: str, *, max_chars_per_line: int = MAX_CAPTION_CHARS) -> str:
    """Wrap caption text into lines; never drops words (long text is split into timed chunks upstream)."""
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
    if len(lines) > 1:
        # Balance the lines (same line count, narrowest width) so a chunk never ends on a lone orphan word.
        k = len(lines)
        lo = max(max(len(w) for w in words), -(-len(" ".join(words)) // k))
        for width in range(lo, max_chars_per_line + 1):
            trial = _greedy_wrap(words, width)
            if len(trial) <= k:
                return "\n".join(trial)
    return "\n".join(lines)


def _greedy_wrap(words: list[str], width: int) -> list[str]:
    lines: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for word in words:
        add = len(word) + (1 if cur else 0)
        if cur and cur_len + add > width:
            lines.append(" ".join(cur))
            cur, cur_len = [word], len(word)
        else:
            cur.append(word)
            cur_len += add
    if cur:
        lines.append(" ".join(cur))
    return lines


_SENTENCE_END = re.compile(r"[.!?؟۔]['\"”’)]*$")


def _split_sentences(seg: "SubtitleSegment", lang: str) -> list["SubtitleSegment"]:
    """Split one single-language segment at sentence ends, timing each sentence by its share of characters.

    Keeps a new sentence from starting at the tail of the previous caption (e.g. "...audits? Our").
    """
    use_en = lang == "en"
    words = (seg.text_en if use_en else seg.text_ar or "").split()
    groups: list[list[str]] = [[]]
    for w in words:
        groups[-1].append(w)
        if _SENTENCE_END.search(w):
            groups.append([])
    groups = [g for g in groups if g]
    if len(groups) <= 1:
        return [seg]
    total = sum(len(" ".join(g)) for g in groups)
    span = max(0.2, seg.end_seconds - seg.start_seconds)
    out: list[SubtitleSegment] = []
    cursor = seg.start_seconds
    for i, g in enumerate(groups):
        text = " ".join(g)
        end = seg.end_seconds if i == len(groups) - 1 else round(cursor + span * len(text) / total, 3)
        out.append(SubtitleSegment(
            index=0, start_seconds=round(cursor, 3), end_seconds=round(end, 3),
            text_en=text if use_en else "", text_ar="" if use_en else text,
        ))
        cursor = end
    return out


def split_caption_chunks(text: str, *, max_chars: int = MAX_CAPTION_CHARS, max_lines: int = MAX_CAPTION_LINES) -> list[str]:
    """Split text into on-screen chunks of at most max_lines x max_chars, balancing chunk sizes."""
    words = (text or "").split()
    if not words:
        return []
    greedy = wrap_caption_lines(" ".join(words), max_chars_per_line=max_chars).split("\n")
    n_chunks = max(1, -(-len(greedy) // max_lines))
    return _distribute_words(words, n_chunks, max_chars=max_chars, max_lines=max_lines)


def _fits(words: list[str], max_chars: int, max_lines: int) -> bool:
    return len(wrap_caption_lines(" ".join(words), max_chars_per_line=max_chars).split("\n")) <= max_lines


def _distribute_words(words: list[str], n_chunks: int, *, max_chars: int, max_lines: int) -> list[str]:
    """Evenly split words into n_chunks (by characters) such that each chunk fits; grow n if needed."""
    n = max(1, n_chunks)
    while True:
        total = sum(len(w) + 1 for w in words)
        target = total / n
        chunks: list[list[str]] = [[]]
        acc = 0.0
        for w in words:
            if chunks[-1] and acc + len(w) / 2 > target * len(chunks) and len(chunks) < n:
                chunks.append([])
            chunks[-1].append(w)
            acc += len(w) + 1
        if all(_fits(c, max_chars, max_lines) for c in chunks) or n >= len(words):
            return [" ".join(c) for c in chunks if c]
        n += 1


def _chunk_segments(
    segments: list["SubtitleSegment"],
    *,
    subtitle_language: str,
    max_chars: int,
) -> list["SubtitleSegment"]:
    """Expand segments whose text exceeds 2 lines into several timed events (no truncation)."""
    out: list[SubtitleSegment] = []
    both = subtitle_language == "both"
    lines_each = 1 if both else MAX_CAPTION_LINES
    if subtitle_language in ("en", "ar"):
        # Single-language captions: never let a chunk straddle two sentences.
        segments = [part for seg in segments for part in _split_sentences(seg, subtitle_language)]
    for seg in segments:
        en_words = seg.text_en.split() if seg.text_en else []
        ar_words = seg.text_ar.split() if seg.text_ar else []

        def _need(words: list[str]) -> int:
            if not words:
                return 0
            return len(split_caption_chunks(" ".join(words), max_chars=max_chars, max_lines=lines_each))

        n = max(1, _need(en_words), _need(ar_words))
        while True:
            en_chunks = _distribute_words(en_words, n, max_chars=max_chars, max_lines=lines_each) if en_words else []
            ar_chunks = _distribute_words(ar_words, n, max_chars=max_chars, max_lines=lines_each) if ar_words else []
            if len(en_chunks) <= n and len(ar_chunks) <= n:
                break
            n = max(len(en_chunks), len(ar_chunks))
        n = max(len(en_chunks), len(ar_chunks), 1)
        primary = en_chunks or ar_chunks
        weights = [max(1, len(primary[i])) if i < len(primary) else 1 for i in range(n)]
        span = max(0.2, seg.end_seconds - seg.start_seconds)
        cursor = seg.start_seconds
        for i in range(n):
            end = seg.end_seconds if i == n - 1 else round(cursor + span * weights[i] / sum(weights), 3)
            out.append(
                SubtitleSegment(
                    index=len(out) + 1,
                    start_seconds=round(cursor, 3),
                    end_seconds=round(end, 3),
                    text_en=en_chunks[i] if i < len(en_chunks) else "",
                    text_ar=ar_chunks[i] if i < len(ar_chunks) else "",
                )
            )
            cursor = end
    return out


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




def retext_segments_with_script(
    timed: list[tuple[float, float, str]],
    script: str,
) -> list[tuple[float, float, str]]:
    """Keep Whisper's timing but show the exact approved script words.

    Whisper (especially the tiny model) mishears brand names and numbers; the subtitles must match the
    script that was actually synthesised. Script words are distributed over the timed segments in
    proportion to how many words Whisper heard in each.
    """
    words = (script or "").split()
    if not timed or not words:
        return timed
    heard = [max(1, len(t[2].split())) for t in timed]
    total_heard = sum(heard)
    out: list[tuple[float, float, str]] = []
    cursor = 0
    for idx, ((start, end, _txt), h) in enumerate(zip(timed, heard)):
        if idx == len(timed) - 1:
            take = len(words) - cursor
        else:
            take = max(1, int(round(len(words) * h / total_heard)))
            take = min(take, len(words) - cursor - (len(timed) - idx - 1))
        chunk = words[cursor : cursor + max(0, take)]
        cursor += max(0, take)
        if chunk:
            out.append((start, end, " ".join(chunk)))
    return out or timed


def align_audio_with_faster_whisper(
    audio_path: Path,
    *,
    language: str | None = None,
) -> list[tuple[float, float, str]]:
    """Align spoken audio segments using local faster-whisper (CPU int8)."""
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise SubtitleError("faster-whisper is not installed.") from exc
    except (ImportError, OSError) as exc:
        raise SubtitleError(f"faster-whisper native runtime failed: {exc}") from exc

    # Share the reel editor's model cache (one model per process) and its FFmpeg decoder: faster-whisper's
    # bundled PyAV decoder breaks on mismatched PyAV versions ("metadata_errors"), which silently disabled
    # real caption timing for every non-presenter video.
    from video import reel as _reel

    model_size = os.getenv("WHISPER_MODEL_SIZE", "tiny").strip() or "tiny"
    try:
        with _reel._WHISPER_LOCK:
            model = _reel._WHISPER_MODELS.get(model_size)
            if model is None:
                model = WhisperModel(model_size, device="cpu", compute_type="int8")
                _reel._WHISPER_MODELS[model_size] = model
        audio = _reel._decode_audio_16k(Path(audio_path))
        segments_iter, _info = model.transcribe(
            audio,
            language=language if language in ("en", "ar") else None,
            word_timestamps=False,
            beam_size=1,
        )
    except (OSError, RuntimeError) as exc:
        raise SubtitleError(f"faster-whisper execution failed: {exc}") from exc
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


def render_srt(segments: list[SubtitleSegment], *, subtitle_language: str, max_chars: int = MAX_CAPTION_CHARS) -> str:
    lines: list[str] = []
    for seg in segments:
        blocks: list[str] = []
        if subtitle_language in ("en", "both") and seg.text_en:
            blocks.append(wrap_caption_lines(seg.text_en, max_chars_per_line=max_chars))
        if subtitle_language in ("ar", "both") and seg.text_ar:
            blocks.append(format_arabic_rtl(wrap_caption_lines(seg.text_ar, max_chars_per_line=max_chars)))
        if not blocks:
            continue
        lines.append(str(seg.index))
        lines.append(f"{_fmt_srt_time(seg.start_seconds)} --> {_fmt_srt_time(seg.end_seconds)}")
        lines.extend(blocks)
        lines.append("")
    return "\n".join(lines)


def _resolve_dims(width: int | None, height: int | None, aspect_ratio: str | None) -> tuple[int, int]:
    if width and height:
        return int(width), int(height)
    if aspect_ratio in _ASPECT_DIMS:
        return _ASPECT_DIMS[str(aspect_ratio)]
    return 1080, 1080


def _ass_header(st: SubtitleStyle, width: int, height: int) -> str:
    scale = _font_scale(st.font_size)
    mt = subtitle_metrics(width, height, font_scale=scale, position=st.position)
    align_code = {"bottom": 2, "center": 5, "top": 8}.get(st.position, 2)
    opacity = max(0.0, min(1.0, float(st.background_opacity)))
    hex_col = (st.text_color or "#FFFFFF").strip().lstrip("#")
    if len(hex_col) == 6 and all(c in "0123456789abcdefABCDEF" for c in hex_col):
        primary_color = f"&H00{hex_col[4:6].upper()}{hex_col[2:4].upper()}{hex_col[0:2].upper()}"
    else:
        primary_color = "&H00FFFFFF"
    if opacity >= 0.75:
        # Opaque caption box (libass BorderStyle 3 paints the box with OutlineColour).
        box_alpha = int(round((1.0 - opacity) * 255))
        border_style, outline, shadow = 3, max(4, int(mt["fontsize"] * 0.22)), 0
        outline_color, back_color = f"&H{box_alpha:02X}000000", "&H00000000"
    else:
        # Social-reel style: bold white text, ~3px black outline and a soft drop shadow whose strength
        # follows the user's background-opacity setting.
        shadow_alpha = int(round((1.0 - max(0.25, opacity)) * 255))
        border_style, outline, shadow = 1, mt["outline"], mt["shadow"]
        outline_color, back_color = "&H00000000", f"&H{shadow_alpha:02X}000000"
    return (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n"
        f"{_SCALE_MARKER} {scale:.3f}\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{st.font_name},{mt['fontsize']},{primary_color},&H000000FF,{outline_color},{back_color},"
        f"-1,0,0,0,100,100,0,0,{border_style},{outline},{shadow},{align_code},"
        f"{mt['margin_lr']},{mt['margin_lr']},{mt['margin_v']},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )


def render_ass(
    segments: list[SubtitleSegment],
    *,
    subtitle_language: str,
    style: SubtitleStyle | None = None,
    width: int | None = None,
    height: int | None = None,
    aspect_ratio: str | None = None,
) -> str:
    """Render ASS with PlayRes equal to the real output frame (default 1080x1080 when unknown).

    compose_video() retargets the file to the actual output size before burning, so captions are
    always sized relative to the frame they are burned into.
    """
    st = style or SubtitleStyle()
    w, h = _resolve_dims(width, height, aspect_ratio)
    max_chars = subtitle_metrics(w, h, font_scale=_font_scale(st.font_size))["max_chars"]
    header = _ass_header(st, w, h)
    events: list[str] = []
    for seg in segments:
        blocks: list[str] = []
        if subtitle_language in ("en", "both") and seg.text_en:
            blocks.append(wrap_caption_lines(seg.text_en, max_chars_per_line=max_chars).replace("\n", r"\N"))
        if subtitle_language in ("ar", "both") and seg.text_ar:
            blocks.append(
                format_arabic_rtl(wrap_caption_lines(seg.text_ar, max_chars_per_line=max_chars)).replace("\n", r"\N")
            )
        if not blocks:
            continue
        text = r"\N".join(blocks)
        events.append(
            f"Dialogue: 0,{_fmt_ass_time(seg.start_seconds)},{_fmt_ass_time(seg.end_seconds)},Default,,0,0,0,,{text}"
        )
    return header + "\n".join(events) + "\n"


def retarget_ass(ass_text: str, width: int, height: int) -> str:
    """Rewrite an ASS file's PlayRes + Default style metrics for a WxH output frame.

    Keeps the relative font scale recorded by render_ass (legacy files without the marker are treated
    as 100%), so a file rendered for one aspect ratio burns at the right size on another.
    """
    scale = 1.0
    lines = (ass_text or "").splitlines()
    for ln in lines:
        if ln.startswith(_SCALE_MARKER):
            try:
                scale = float(ln[len(_SCALE_MARKER):].strip())
            except ValueError:
                scale = 1.0
    fmt: list[str] = []
    out: list[str] = []
    for ln in lines:
        low = ln.strip().lower()
        if low.startswith("playresx:"):
            out.append(f"PlayResX: {int(width)}")
            continue
        if low.startswith("playresy:"):
            out.append(f"PlayResY: {int(height)}")
            continue
        if low.startswith("format:") and "fontsize" in low:
            fmt = [f.strip().lower() for f in ln.split(":", 1)[1].split(",")]
        if low.startswith("style:") and fmt:
            name, rest = ln.split(":", 1)
            vals = [v.strip() for v in rest.split(",")]
            if len(vals) == len(fmt):
                pos_code = vals[fmt.index("alignment")] if "alignment" in fmt else "2"
                position = {"8": "top", "5": "center"}.get(pos_code, "bottom")
                mt = subtitle_metrics(int(width), int(height), font_scale=scale, position=position)
                border3 = "borderstyle" in fmt and vals[fmt.index("borderstyle")] == "3"
                updates = {
                    "fontsize": mt["fontsize"],
                    "bold": -1,
                    "outline": max(4, int(mt["fontsize"] * 0.22)) if border3 else mt["outline"],
                    "shadow": 0 if border3 else mt["shadow"],
                    "marginl": mt["margin_lr"],
                    "marginr": mt["margin_lr"],
                    "marginv": mt["margin_v"],
                }
                for key, val in updates.items():
                    if key in fmt:
                        vals[fmt.index(key)] = str(val)
                out.append(f"{name}: " + ",".join(vals))
                continue
        out.append(ln)
    text = "\n".join(out) + "\n"
    if "scaledborderandshadow" not in text.lower():
        text = text.replace("[Script Info]\n", "[Script Info]\nScaledBorderAndShadow: yes\n", 1)
    return text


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
    aspect_ratio: str | None = None,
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
            approved = script_ar if audio_language == "ar" else script_en
            if (approved or "").strip():
                timed_primary = retext_segments_with_script(timed_primary, approved)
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

    # Long clauses become several timed caption events (<= 2 lines each) instead of being truncated.
    st = style or SubtitleStyle()
    wrap_w, wrap_h = _ASPECT_DIMS.get(str(aspect_ratio), _ASPECT_DIMS[_DEFAULT_ASPECT_FOR_WRAP])
    max_chars = subtitle_metrics(wrap_w, wrap_h, font_scale=_font_scale(st.font_size))["max_chars"]
    segments = _chunk_segments(segments, subtitle_language=sub_lang, max_chars=max_chars)
    ass_w, ass_h = _resolve_dims(None, None, aspect_ratio)

    return {
        "subtitle_language": sub_lang,
        "alignment_method": alignment_method,
        "segments": [s.to_dict() for s in segments],
        # SRT is a sidecar file (players wrap it themselves): standard 42-char lines, chunk timing as above.
        "srt": render_srt(segments, subtitle_language=sub_lang, max_chars=42),
        "ass": render_ass(segments, subtitle_language=sub_lang, style=st, width=ass_w, height=ass_h),
    }
