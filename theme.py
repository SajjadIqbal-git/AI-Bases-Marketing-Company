"""Per-workspace UI theme derived from a company's brand colours.

``companies.brand_colors`` is free text such as
``"Navy Blue: #142B4A  Teal: #159A9C  White: #FFFFFF  Light Gray: #F3F5F7"``.
This module pulls the hex codes out of it, takes the first saturated colour as
the primary and the second as the accent, and derives every variant the
stylesheet needs (hover, tints, a dark sidebar shade, text-safe shades and a
readable ink for each fill). Every text pairing is checked against WCAG AA
(4.5:1); a brand colour that is too light or too dark is shifted in lightness
until it passes, so any company's palette produces a legible interface.

The output is a ``:root{...}`` CSS block built only from computed hex/rgba
values, so it is safe to inline in the page.
"""
from __future__ import annotations

import colorsys
import re
from functools import lru_cache
from typing import Any, Mapping

Rgb = tuple[int, int, int]

# Tasteful fallback for workspaces without usable colours and for logged-out pages.
DEFAULT_PRIMARY = "#16325C"  # deep navy
DEFAULT_ACCENT = "#0F8B8D"  # teal
DEFAULT_CANVAS = "#F3F5F8"

WHITE: Rgb = (255, 255, 255)
DARK_INK: Rgb = (15, 23, 38)
AA_TEXT = 4.5
AA_UI = 3.0

_HEX_RE = re.compile(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})(?![0-9a-fA-F])")


# ---------- colour primitives ----------

def parse_hex(value: str) -> Rgb:
    """'#abc' or '#aabbcc' (case-insensitive) -> (r, g, b)."""
    h = value.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    if len(h) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in h):
        raise ValueError(f"Not a hex colour: {value!r}")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def to_hex(rgb: Rgb) -> str:
    return "#{:02X}{:02X}{:02X}".format(*(max(0, min(255, round(c))) for c in rgb))


def extract_hex_colors(text: str | None) -> list[str]:
    """All well-formed hex codes in free text, normalised to #RRGGBB, in order, without duplicates."""
    seen: list[str] = []
    for match in _HEX_RE.finditer(text or ""):
        code = to_hex(parse_hex(match.group(0)))
        if code not in seen:
            seen.append(code)
    return seen


def relative_luminance(rgb: Rgb) -> float:
    def channel(c: float) -> float:
        c = c / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(a: Rgb, b: Rgb) -> float:
    la, lb = relative_luminance(a), relative_luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _to_hls(rgb: Rgb) -> tuple[float, float, float]:
    return colorsys.rgb_to_hls(*(c / 255 for c in rgb))


def _from_hls(h: float, l: float, s: float) -> Rgb:
    r, g, b = colorsys.hls_to_rgb(h, max(0.0, min(1.0, l)), max(0.0, min(1.0, s)))
    return round(r * 255), round(g * 255), round(b * 255)


def with_lightness(rgb: Rgb, lightness: float, saturation: float | None = None) -> Rgb:
    h, _l, s = _to_hls(rgb)
    return _from_hls(h, lightness, s if saturation is None else saturation)


def shift_lightness(rgb: Rgb, delta: float) -> Rgb:
    h, l, s = _to_hls(rgb)
    return _from_hls(h, l + delta, s)


def mix(a: Rgb, b: Rgb, weight_a: float) -> Rgb:
    """Linear sRGB-space mix: weight_a of a, the rest b."""
    return tuple(round(x * weight_a + y * (1 - weight_a)) for x, y in zip(a, b))  # type: ignore[return-value]


def is_neutral(rgb: Rgb) -> bool:
    """Whites, greys and near-blacks: no use as a primary/accent identity colour."""
    _h, l, s = _to_hls(rgb)
    return s < 0.12 or l > 0.94 or l < 0.04


# ---------- contrast enforcement ----------

def ensure_contrast(fg: Rgb, bg: Rgb, minimum: float = AA_TEXT, *, direction: str = "auto") -> Rgb:
    """Shift fg's lightness (keeping hue) until it reaches `minimum` contrast against bg.

    direction: "darker", "lighter" or "auto" (away from bg). Falls back to black/white
    if the hue cannot reach the target.
    """
    if contrast_ratio(fg, bg) >= minimum:
        return fg
    if direction == "auto":
        direction = "darker" if relative_luminance(bg) > 0.18 else "lighter"
    h, l, s = _to_hls(fg)
    step = -0.01 if direction == "darker" else 0.01
    while 0.0 <= l <= 1.0:
        l += step
        candidate = _from_hls(h, l, s)
        if contrast_ratio(candidate, bg) >= minimum:
            return candidate
    return (0, 0, 0) if direction == "darker" else WHITE


def readable_ink(bg: Rgb, minimum: float = AA_TEXT) -> Rgb:
    """White or dark ink, whichever reads on bg (prefers white for brand fills)."""
    for ink in (WHITE, DARK_INK, (0, 0, 0)):
        if contrast_ratio(ink, bg) >= minimum:
            return ink
    return (0, 0, 0)


def fill_for_white_text(rgb: Rgb, minimum: float = AA_TEXT) -> Rgb:
    """The colour itself if white text passes on it, else the nearest darker shade where it does."""
    return ensure_contrast(rgb, WHITE, minimum, direction="darker")


def hover_of(fill: Rgb, ink: Rgb) -> Rgb:
    """A visibly different hover shade that keeps the ink readable."""
    _h, l, _s = _to_hls(fill)
    first = -0.07 if l > 0.22 else 0.07
    for delta in (first, -first):
        candidate = shift_lightness(fill, delta)
        if contrast_ratio(ink, candidate) >= AA_TEXT:
            return candidate
    return fill


def _rgba(rgb: Rgb, alpha: float) -> str:
    return f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, {alpha:g})"


# ---------- palette ----------

def pick_brand_colors(text: str | None) -> tuple[str, str, str | None]:
    """(primary, accent, light canvas or None) chosen from the free-text field.

    The first two non-neutral hex codes become primary and accent, matching the order the
    client listed them in. A listed light grey (not pure white) is used as the page canvas.
    """
    codes = extract_hex_colors(text)
    chromatic = [c for c in codes if not is_neutral(parse_hex(c))]
    canvas = None
    for c in codes:
        _h, l, _s = _to_hls(parse_hex(c))
        if 0.9 <= l <= 0.975:
            canvas = c
            break
    if not chromatic:
        return DEFAULT_PRIMARY, DEFAULT_ACCENT, canvas
    primary = chromatic[0]
    if len(chromatic) > 1:
        accent = chromatic[1]
    else:
        # One brand colour: pair it with the default teal unless that clashes (same hue family),
        # in which case use a lighter, brighter shade of the primary itself.
        ph, _pl, _ps = _to_hls(parse_hex(primary))
        dh, _dl, _ds = _to_hls(parse_hex(DEFAULT_ACCENT))
        hue_gap = min(abs(ph - dh), 1 - abs(ph - dh))
        accent = DEFAULT_ACCENT if hue_gap > 0.08 else to_hex(with_lightness(parse_hex(primary), 0.42, 0.65))
    return primary, accent, canvas


def build_palette(primary_hex: str, accent_hex: str, canvas_hex: str | None = None) -> dict[str, str]:
    """All CSS custom properties for one workspace. Every text pairing meets WCAG AA."""
    primary = parse_hex(primary_hex)
    accent = parse_hex(accent_hex)

    # Canvas: the client's own light grey, else a faint cool tint of the primary hue.
    if canvas_hex:
        canvas = parse_hex(canvas_hex)
    else:
        canvas = with_lightness(primary, 0.962, min(0.28, _to_hls(primary)[2]))
    canvas_2 = mix(canvas, primary, 0.94)  # a step darker, for sunken wells
    surface_2 = mix(WHITE, canvas, 0.55)

    # Primary fill (buttons, selected states).
    brand = primary
    brand_ink = readable_ink(brand)
    brand_hover = hover_of(brand, brand_ink)
    brand_soft = with_lightness(primary, 0.955, min(0.6, _to_hls(primary)[2] + 0.1))
    brand_line = with_lightness(primary, 0.85, min(0.5, _to_hls(primary)[2]))
    # Primary as text/links on white, canvas and soft tints.
    brand_text = ensure_contrast(primary, canvas, AA_TEXT, direction="darker")
    brand_text = ensure_contrast(brand_text, brand_soft, AA_TEXT, direction="darker")

    # Sidebar: the primary deepened so light text sits comfortably on it.
    deep = primary
    if contrast_ratio(WHITE, deep) < 9.0:
        deep = ensure_contrast(deep, WHITE, 9.0, direction="darker")
    deep_2 = shift_lightness(deep, 0.06)  # hover/chip surface on the sidebar
    deep_3 = shift_lightness(deep, -0.04)  # gradient end
    side_ink = ensure_contrast(mix(WHITE, deep, 0.94), deep_2, AA_TEXT, direction="lighter")
    side_muted = ensure_contrast(mix(WHITE, deep, 0.66), deep_2, AA_TEXT, direction="lighter")
    side_line = mix(WHITE, deep, 0.14)

    # Accent: decorative use as given; text/fill-with-white use a darkened shade.
    accent_strong = fill_for_white_text(accent)
    accent_strong = ensure_contrast(accent_strong, canvas, AA_TEXT, direction="darker")
    accent_ink = readable_ink(accent_strong)
    accent_hover = hover_of(accent_strong, accent_ink)
    accent_soft = with_lightness(accent, 0.945, min(0.55, _to_hls(accent)[2]))
    accent_line = with_lightness(accent, 0.8, min(0.5, _to_hls(accent)[2]))
    accent_text_soft = ensure_contrast(accent_strong, accent_soft, AA_TEXT, direction="darker")
    # Accent on the dark sidebar: indicator (3:1 UI) and text (4.5:1).
    accent_on_dark = ensure_contrast(accent, deep_2, AA_TEXT, direction="lighter")
    accent_mark = ensure_contrast(accent, deep, AA_UI, direction="lighter")

    # Focus: must show on white (3:1) and on the sidebar.
    focus = ensure_contrast(accent, WHITE, AA_UI, direction="darker")
    focus = ensure_contrast(focus, canvas, AA_UI, direction="darker")

    return {
        "--canvas": to_hex(canvas),
        "--sunken": to_hex(canvas_2),
        "--surface-2": to_hex(surface_2),
        "--brand": to_hex(brand),
        "--brand-hover": to_hex(brand_hover),
        "--brand-ink": to_hex(brand_ink),
        "--brand-soft": to_hex(brand_soft),
        "--brand-line": to_hex(brand_line),
        "--brand-text": to_hex(brand_text),
        "--brand-deep": to_hex(deep),
        "--brand-deep-2": to_hex(deep_2),
        "--brand-deep-3": to_hex(deep_3),
        "--side-ink": to_hex(side_ink),
        "--side-muted": to_hex(side_muted),
        "--side-line": to_hex(side_line),
        "--accent": to_hex(accent),
        "--accent-strong": to_hex(accent_strong),
        "--accent-hover": to_hex(accent_hover),
        "--accent-ink": to_hex(accent_ink),
        "--accent-soft": to_hex(accent_soft),
        "--accent-line": to_hex(accent_line),
        "--accent-text": to_hex(accent_text_soft),
        "--accent-on-dark": to_hex(accent_on_dark),
        "--accent-mark": to_hex(accent_mark),
        "--focus": to_hex(focus),
        "--focus-ring": _rgba(focus, 0.28),
        "--brand-ring": _rgba(brand, 0.16),
        "--accent-glow": _rgba(accent, 0.16),
    }


@lru_cache(maxsize=256)
def _css_for(brand_colors: str) -> str:
    primary, accent, canvas = pick_brand_colors(brand_colors)
    palette = build_palette(primary, accent, canvas or (None if brand_colors else DEFAULT_CANVAS))
    return ":root{" + "".join(f"{k}:{v};" for k, v in palette.items()) + "}"


def theme_css(company: Mapping[str, Any] | None = None) -> str:
    """The `:root{...}` block for a workspace (or the product default when company is None)."""
    text = ""
    if company:
        try:
            text = str(company.get("brand_colors") or "")
        except AttributeError:
            text = ""
    return _css_for(text.strip())


def theme_color(company: Mapping[str, Any] | None = None) -> str:
    """The sidebar colour, for <meta name="theme-color">."""
    css = theme_css(company)
    match = re.search(r"--brand-deep:(#[0-9A-F]{6});", css)
    return match.group(1) if match else DEFAULT_PRIMARY
