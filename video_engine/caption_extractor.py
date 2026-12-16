"""Centralized, zero-rewrite LinkedIn & social caption extraction service.

Checks explicit user-supplied captions in strict documented precedence order:
1. Dedicated ``explicit_caption`` field  -> ``explicit_user_caption``
2. Main post description section         -> ``main_description``
3. Image generation description section  -> ``image_description``
4. Video generation description section  -> ``video_description``
5. None supplied                         -> ``ai_generated_fallback``

Preserves exact wording, paragraph breaks, punctuation, Unicode/Arabic, emojis,
and hashtags verbatim. Never merges multiple captions and never rewrites them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

SOURCE_EXPLICIT_FIELD = "explicit_user_caption"
SOURCE_MAIN_DESC = "main_description"
SOURCE_IMAGE_DESC = "image_description"
SOURCE_VIDEO_DESC = "video_description"
SOURCE_AI_FALLBACK = "ai_generated_fallback"

# Caption section header labels (supports Markdown #/##/###, bold **...**, and plain-text "Label:")
_CAPTION_LABEL_RE = re.compile(
    r"^(?P<hashes>#{1,6}\s+)?(?:\*\*)?\s*(?P<label>"
    r"linkedin\s+(?:(?:post|video)\s+)?caption|"
    r"post\s+caption|"
    r"social\s+(?:media\s+)?caption|"
    r"caption(?:\s+text)?"
    r")\s*(?:\*\*)?\s*(?::\s*(?P<inline>.*)|(?:\s*[-–—]\s*(?P<dash>.*))|\s*)$",
    re.IGNORECASE,
)

# Section boundaries that terminate a multiline caption block (keeps hashtag lines & blank lines intact!)
_NEXT_SECTION_RE = re.compile(
    r"^(?:"
    r"#{1,6}\s+\S|"
    r"---+|\*\*\*+|___+|"
    r"(?:\*\*)?\s*(?:"
    r"image\s+(?:description|prompt|brief|generation|instructions?)|"
    r"video\s+(?:description|prompt|brief|generation|instructions?|script)|"
    r"visual(?:\s+(?:description|prompt|style|direction|brief))?|"
    r"scene\s+\d+|"
    r"storyboard|"
    r"voiceover|narration|script|tagline|"
    r"on[- ]screen\s+(?:copy|text)|"
    r"production\s+note|design\s+brief|developer\s+brief|"
    r"alt\s+text|color\s+palette|palette|camera|lighting|music|subtitles|"
    r"duration|aspect\s+ratio|resolution|style|format|notes?|avoid|requirements?"
    r")\s*(?:\([^)]*\))?\s*(?:\*\*)?\s*:"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractedCaption:
    text: str
    source: str
    label: str = ""
    matched_sources: tuple[str, ...] = field(default_factory=tuple)
    stripped_description: str = ""

    @property
    def is_explicit(self) -> bool:
        return self.source != SOURCE_AI_FALLBACK and bool(self.text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source": self.source,
            "label": self.label,
            "is_explicit": self.is_explicit,
            "matched_sources": list(self.matched_sources),
        }


_HASHTAG_LINE_RE = re.compile(r"^(?:#[A-Za-z0-9_\u0600-\u06FF]+(?:\s+|$)){2,}$")
_PRODUCTION_NOISE_RE = re.compile(
    r"\b(?:scene\s+\d+|ffmpeg|aspect\s+ratio\s*:|duration\s*:|resolution\s*:|frame\s+rate\s*:|"
    r"voiceover\s*:|subtitles?\s*:|storyboard|pipeline\s+execution)\b",
    re.IGNORECASE,
)


def _extract_unlabeled_trailing_caption(raw: str) -> tuple[str, str, str]:
    """Conservative detector for an unlabeled trailing social caption ending in 2+ hashtags."""
    if not raw:
        return "", "", raw
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    end = len(lines) - 1
    while end >= 0 and not lines[end].strip():
        end -= 1
    if end < 1 or not _HASHTAG_LINE_RE.match(lines[end].strip()):
        return "", "", raw
    # Walk backwards up to 16 lines to find the start of the social caption block (stop at headings or dividers).
    start = end
    blank_count = 0
    for i in range(end - 1, -1, -1):
        s = lines[i].strip()
        if not s:
            blank_count += 1
            if blank_count >= 3:
                break
            start = i
            continue
        blank_count = 0
        if re.match(r"^#{1,6}\s+\S", s) or re.match(r"^(?:---+|\*\*\*+|___+)$", s):
            start = i + 1
            break
        if _PRODUCTION_NOISE_RE.search(s):
            return "", "", raw
        start = i
        if end - start >= 18:
            break
    block_lines = lines[start : end + 1]
    while block_lines and not block_lines[0].strip():
        block_lines.pop(0)
        start += 1
    # Must contain actual prose before the hashtag line.
    if len([ln for ln in block_lines if ln.strip()]) < 2:
        return "", "", raw
    caption_text = "\n".join(block_lines)
    if _PRODUCTION_NOISE_RE.search(caption_text):
        return "", "", raw
    remaining = "\n".join(lines[:start] + lines[end + 1 :]).strip()
    return caption_text, "trailing_hashtag_caption", remaining


def _extract_from_text(raw: str) -> tuple[str, str, str]:
    """Extract (caption_text, matched_label, remaining_visual_text) from a description block.

    Preserves internal newlines, blank lines, punctuation, Unicode, emojis, and hashtags verbatim.
    """
    if not raw:
        return "", "", ""
    # Normalize CRLF -> LF only; never strip inner spaces, punctuation, or emojis.
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    start_idx = -1
    matched_label = ""
    inline_first = ""
    header_level = 0

    for i, ln in enumerate(lines):
        m = _CAPTION_LABEL_RE.match(ln.strip())
        if m:
            start_idx = i
            matched_label = " ".join(m.group("label").split())
            inline_first = (m.group("inline") or m.group("dash") or "")
            hashes = (m.group("hashes") or "").strip()
            header_level = len(hashes)
            break

    if start_idx < 0:
        return _extract_unlabeled_trailing_caption(raw)

    body_lines: list[str] = []
    if inline_first:
        # Remove only balanced surrounding quotes if the whole inline value was wrapped in quotes.
        cleaned_inline = inline_first
        if (
            len(cleaned_inline) >= 2
            and cleaned_inline[0] == cleaned_inline[-1]
            and cleaned_inline[0] in ('"', "'")
        ):
            cleaned_inline = cleaned_inline[1:-1]
        body_lines.append(cleaned_inline)

    end_idx = len(lines)
    for j in range(start_idx + 1, len(lines)):
        cur = lines[j]
        stripped = cur.strip()
        # A blank line or hashtag line is ALWAYS part of the caption until a new section heading appears.
        if stripped and not stripped.startswith("#") or (stripped.startswith("#") and stripped.startswith("# ")):
            # Distinguish Markdown heading ("# Heading") from hashtag ("#SaudiBusiness")
            is_md_heading = bool(re.match(r"^#{1,6}\s+\S", stripped))
            if is_md_heading:
                if header_level > 0:
                    cur_level = len(stripped.split(" ", 1)[0])
                    if cur_level <= header_level:
                        end_idx = j
                        break
                else:
                    end_idx = j
                    break
            elif _NEXT_SECTION_RE.match(stripped):
                end_idx = j
                break
        body_lines.append(cur)

    # Trim only leading/trailing blank lines around the block — preserve inner blank lines & formatting!
    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    while body_lines and not body_lines[-1].strip():
        body_lines.pop()

    caption_text = "\n".join(body_lines)
    if not caption_text.strip():
        return "", "", raw

    remaining = "\n".join(lines[:start_idx] + lines[end_idx:]).strip()
    return caption_text, matched_label, remaining


def extract_explicit_caption(
    *,
    explicit_caption: str = "",
    main_description: str = "",
    image_description: str = "",
    video_description: str = "",
) -> ExtractedCaption:
    """Resolve explicit user caption by strict precedence without merging or rewriting."""
    candidates: list[tuple[str, str, str, str]] = []

    exp = (explicit_caption or "").replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if exp.strip():
        candidates.append((SOURCE_EXPLICIT_FIELD, exp, "explicit_caption", main_description or ""))

    for src_key, raw in (
        (SOURCE_MAIN_DESC, main_description),
        (SOURCE_IMAGE_DESC, image_description),
        (SOURCE_VIDEO_DESC, video_description),
    ):
        text, label, remaining = _extract_from_text(raw or "")
        if text.strip():
            candidates.append((src_key, text, label, remaining))

    if not candidates:
        return ExtractedCaption(
            text="",
            source=SOURCE_AI_FALLBACK,
            label="",
            matched_sources=(),
            stripped_description=main_description or image_description or video_description or "",
        )

    chosen_src, chosen_text, chosen_label, chosen_remaining = candidates[0]
    matched_sources = tuple(src for src, _t, _l, _r in candidates)
    return ExtractedCaption(
        text=chosen_text,
        source=chosen_src,
        label=chosen_label,
        matched_sources=matched_sources,
        stripped_description=chosen_remaining,
    )


def strip_caption_section(description: str) -> str:
    """Return description with any explicit LinkedIn/Social caption section removed for visual prompts."""
    _cap, _lbl, remaining = _extract_from_text(description or "")
    return remaining if remaining.strip() else (description or "")


__all__ = [
    "SOURCE_AI_FALLBACK",
    "SOURCE_EXPLICIT_FIELD",
    "SOURCE_IMAGE_DESC",
    "SOURCE_MAIN_DESC",
    "SOURCE_VIDEO_DESC",
    "ExtractedCaption",
    "extract_explicit_caption",
    "strip_caption_section",
]
