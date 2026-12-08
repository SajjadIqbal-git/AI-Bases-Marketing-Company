"""Typography and RTL Arabic text layout helpers for animated scenes."""

from __future__ import annotations

import re
from typing import Any

from PIL import ImageDraw

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
RLE = "\u202B"
RLM = "\u200F"
PDF = "\u202C"


def contains_arabic(text: str) -> bool:
    return bool(_ARABIC_RE.search(text or ""))


def prepare_display_text(text: str) -> tuple[str, bool]:
    """Return (formatted_text, is_rtl) with Unicode RTL framing for Arabic text."""
    clean = " ".join((text or "").split())
    if not clean:
        return "", False
    if contains_arabic(clean):
        return f"{RLE}{RLM}{clean}{PDF}", True
    return clean, False


def wrap_lines(text: str, *, max_chars: int = 34, max_lines: int = 4) -> list[str]:
    words = (text or "").split()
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


def draw_text_block(
    draw: ImageDraw.ImageDraw,
    *,
    lines: list[str],
    x_center: int,
    y_start: int,
    font: Any,
    fill: tuple[int, int, int],
    line_spacing: int = 12,
    is_rtl: bool = False,
) -> int:
    """Draw centered multi-line text and return the final y coordinate."""
    y = y_start
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        h = max(20, bbox[3] - bbox[1])
        x = x_center - (w // 2)
        kwargs: dict[str, Any] = {"font": font, "fill": fill}
        if is_rtl:
            # Try libraqm direction='rtl' if available; gracefully fall back if not.
            try:
                draw.text((x, y), line, direction="rtl", **kwargs)
            except (KeyError, ValueError, OSError):
                draw.text((x, y), line, **kwargs)
        else:
            draw.text((x, y), line, **kwargs)
        y += h + line_spacing
    return y
