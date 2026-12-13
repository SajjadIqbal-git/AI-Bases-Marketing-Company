"""Typography and RTL Arabic text layout helpers for animated scenes.

Pillow here is built without libraqm, so it cannot shape Arabic or apply the bidi algorithm itself:
drawing raw Arabic produces isolated, left-to-right letters, and Unicode bidi control characters
(RLE/RLM/PDF) are drawn as stray glyphs. Every string that reaches ``ImageDraw.text`` must therefore go
through :func:`shape_for_pillow`, which strips bidi controls, joins letters with ``arabic_reshaper``
and reorders the line visually with ``python-bidi``. Wrapping always happens on the *logical* text
first; each finished line is shaped separately.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from PIL import ImageDraw

logger = logging.getLogger("postroom.video.animated.typography")

_ARABIC_RE = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
RLE = "‫"
RLM = "‏"
PDF = "‬"
# Explicit bidi formatting characters that Pillow (without raqm) renders as visible boxes.
_BIDI_CONTROLS_RE = re.compile("[‎‏‪-‮⁦-⁩؜]")

try:  # pragma: no cover - import guard
    import arabic_reshaper as _arabic_reshaper
except ImportError:  # pragma: no cover
    _arabic_reshaper = None  # type: ignore[assignment]

try:  # pragma: no cover - import guard (python-bidi >= 0.5 exposes get_display at top level)
    from bidi import get_display as _get_display
except ImportError:  # pragma: no cover
    try:
        from bidi.algorithm import get_display as _get_display  # type: ignore[no-redef]
    except ImportError:
        _get_display = None  # type: ignore[assignment]

_WARNED_NO_SHAPER = False


def contains_arabic(text: str) -> bool:
    return bool(_ARABIC_RE.search(text or ""))


def strip_bidi_controls(text: str) -> str:
    return _BIDI_CONTROLS_RE.sub("", text or "")


def prepare_display_text(text: str) -> tuple[str, bool]:
    """Return (logical_text, is_rtl).

    The RTL framing characters are kept on the logical string for callers that hand the text to a
    bidi-aware renderer (libass, browsers). Pillow drawing helpers in this module strip them and
    shape the text before drawing, so they never show up as glyphs.
    """
    clean = " ".join(strip_bidi_controls(text).split())
    if not clean:
        return "", False
    if contains_arabic(clean):
        return f"{RLE}{RLM}{clean}{PDF}", True
    return clean, False


def shape_for_pillow(text: str) -> str:
    """Return a visually ordered, letter-joined string safe to draw with Pillow (no raqm)."""
    global _WARNED_NO_SHAPER
    clean = strip_bidi_controls(text or "")
    if not contains_arabic(clean):
        return clean
    if _arabic_reshaper is None or _get_display is None:
        if not _WARNED_NO_SHAPER:
            logger.warning("arabic-reshaper/python-bidi missing: Arabic text will render unshaped.")
            _WARNED_NO_SHAPER = True
        return clean
    return _get_display(_arabic_reshaper.reshape(clean))


def wrap_lines(text: str, *, max_chars: int = 34, max_lines: int = 4) -> list[str]:
    """Character-count wrap on logical text (kept for callers without font metrics)."""
    words = strip_bidi_controls(text).split()
    if not words:
        return []
    lines: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for word in words:
        add = len(word) + (1 if cur else 0)
        if cur and cur_len + add > max_chars:
            lines.append(" ".join(cur))
            cur = [word]
            cur_len = len(word)
            if len(lines) >= max_lines:
                break
        else:
            cur.append(word)
            cur_len += add
    if cur and len(lines) < max_lines:
        lines.append(" ".join(cur))
    return lines


def text_width(font: Any, text: str) -> float:
    """Pixel advance width of a logical string as it will be drawn (shaped when Arabic)."""
    shaped = shape_for_pillow(text)
    if not shaped:
        return 0.0
    try:
        return float(font.getlength(shaped))
    except AttributeError:  # bitmap default font
        bbox = font.getbbox(shaped)
        return float(bbox[2] - bbox[0])


def wrap_to_width(text: str, font: Any, max_width: float) -> list[str]:
    """Greedy pixel-width wrap of logical text. Never drops words; a single over-long word gets its own line."""
    words = strip_bidi_controls(text).split()
    lines: list[str] = []
    cur: list[str] = []
    for word in words:
        trial = " ".join(cur + [word])
        if cur and text_width(font, trial) > max_width:
            lines.append(" ".join(cur))
            cur = [word]
        else:
            cur.append(word)
    if cur:
        lines.append(" ".join(cur))
    return lines


def balance_lines(text: str, font: Any, max_width: float) -> list[str]:
    """Wrap to the minimum line count, then even out line lengths (avoids a lonely last word)."""
    lines = wrap_to_width(text, font, max_width)
    if len(lines) <= 1:
        return lines
    n = len(lines)
    lo, hi = max_width * 0.45, max_width
    best = lines
    for _ in range(12):
        mid = (lo + hi) / 2
        trial = wrap_to_width(text, font, mid)
        if len(trial) <= n:
            best, hi = trial, mid
        else:
            lo = mid
    return best


def draw_text_block(
    draw: ImageDraw.ImageDraw,
    *,
    lines: list[str],
    x_center: int,
    y_start: int,
    font: Any,
    fill: tuple[int, ...],
    line_spacing: int = 12,
    is_rtl: bool = False,
) -> int:
    """Draw centered multi-line text (Arabic shaped + RTL-ordered) and return the final y coordinate."""
    del is_rtl  # direction is detected per line from its content
    y = y_start
    for line in lines:
        shaped = shape_for_pillow(line)
        if not shaped:
            continue
        bbox = draw.textbbox((0, 0), shaped, font=font)
        w = bbox[2] - bbox[0]
        h = max(20, bbox[3] - bbox[1])
        x = x_center - (w // 2) - bbox[0]
        draw.text((x, y), shaped, font=font, fill=fill)
        y += h + line_spacing
    return y
