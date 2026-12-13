"""Brand palette, logo loading, and font resolution for animated video scenes."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageFont

from guidelines.brand_guidelines import BrandGuidelines, resolve_brand_guidelines

_HEX_RE = re.compile(r"#([0-9a-fA-F]{6})")

THEME_PALETTES: dict[str, dict[str, tuple[int, int, int]]] = {
    "executive_navy": {
        "bg_top": (18, 59, 115),      # #123B73
        "bg_bottom": (12, 32, 66),    # #0C2042
        "accent": (73, 165, 232),     # #49A5E8
        "text": (255, 255, 255),
        "muted": (210, 226, 245),
    },
    "saudi_sand": {
        "bg_top": (244, 239, 230),    # #F4EFE6
        "bg_bottom": (228, 217, 200),
        "accent": (31, 107, 69),      # #1F6B45
        "text": (28, 25, 21),
        "muted": (95, 86, 76),
    },
    "clean_light": {
        "bg_top": (255, 255, 255),
        "bg_bottom": (237, 243, 250),
        "accent": (23, 105, 170),     # #1769AA
        "text": (18, 35, 62),
        "muted": (82, 99, 125),
    },
    "dark_slate": {
        "bg_top": (26, 31, 41),
        "bg_bottom": (15, 18, 25),
        "accent": (184, 67, 47),
        "text": (248, 246, 242),
        "muted": (176, 184, 198),
    },
}


@dataclass(frozen=True)
class AnimatedBrandAssets:
    brand: BrandGuidelines
    bg_top: tuple[int, int, int]
    bg_bottom: tuple[int, int, int]
    accent: tuple[int, int, int]
    text_color: tuple[int, int, int]
    muted_color: tuple[int, int, int]
    logo_path: Path | None


def _parse_brand_hexes(brand: BrandGuidelines) -> list[tuple[int, int, int]]:
    colors: list[tuple[int, int, int]] = []
    for entry in brand.primary_colors:
        m = _HEX_RE.search(entry)
        if m:
            hx = m.group(1)
            colors.append((int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)))
    return colors


RGB = tuple[int, int, int]
DARK_TEXT: RGB = (17, 24, 39)
LIGHT_TEXT: RGB = (255, 255, 255)
MIN_TEXT_CONTRAST = 4.5
MIN_ACCENT_CONTRAST = 3.0  # WCAG large-text / UI-component threshold for accent words and chips


def relative_luminance(rgb: RGB) -> float:
    def _ch(c: int) -> float:
        v = c / 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = (_ch(int(c)) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(a: RGB, b: RGB) -> float:
    la, lb = relative_luminance(a), relative_luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def scale_rgb(rgb: RGB, factor: float) -> RGB:
    return tuple(max(0, min(255, int(round(c * factor)))) for c in rgb)  # type: ignore[return-value]


def mix_rgb(a: RGB, b: RGB, t: float) -> RGB:
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))  # type: ignore[return-value]


def _min_contrast(text: RGB, *bgs: RGB) -> float:
    return min(contrast_ratio(text, bg) for bg in bgs)


def _ensure_accent_contrast(accent: RGB, bg_top: RGB, bg_bottom: RGB, text: RGB) -> RGB:
    """Push the accent toward the text colour until it is legible on both gradient stops."""
    if _min_contrast(accent, bg_top, bg_bottom) >= MIN_ACCENT_CONTRAST:
        return accent
    for step in range(1, 11):
        cand = mix_rgb(accent, text, step / 10.0)
        if _min_contrast(cand, bg_top, bg_bottom) >= MIN_ACCENT_CONTRAST:
            return cand
    return text


def enforce_palette_contrast(palette: dict[str, RGB]) -> dict[str, RGB]:
    """Guarantee WCAG >= 4.5:1 for body text on both gradient stops.

    Order of preference: keep the theme's text colour; otherwise switch to dark/white text if that
    passes on both stops; otherwise darken the background (keeping its hue) until white text passes.
    """
    out = dict(palette)
    top, bottom = out["bg_top"], out["bg_bottom"]
    text = out["text"]
    if _min_contrast(text, top, bottom) < MIN_TEXT_CONTRAST:
        if _min_contrast(LIGHT_TEXT, top, bottom) >= MIN_TEXT_CONTRAST:
            text = LIGHT_TEXT
        elif _min_contrast(DARK_TEXT, top, bottom) >= MIN_TEXT_CONTRAST:
            text = DARK_TEXT
        else:
            text = LIGHT_TEXT
            for _ in range(40):
                if _min_contrast(text, top, bottom) >= MIN_TEXT_CONTRAST:
                    break
                top, bottom = scale_rgb(top, 0.92), scale_rgb(bottom, 0.92)
    out["bg_top"], out["bg_bottom"], out["text"] = top, bottom, text
    # Muted copy: blend of text toward background, but never below the body-text threshold.
    muted = out.get("muted", text)
    if _min_contrast(muted, top, bottom) < MIN_TEXT_CONTRAST:
        muted = text
        for step in (0.35, 0.3, 0.25, 0.2, 0.15, 0.1):
            cand = mix_rgb(text, mix_rgb(top, bottom, 0.5), step)
            if _min_contrast(cand, top, bottom) >= MIN_TEXT_CONTRAST:
                muted = cand
                break
    out["muted"] = muted
    out["accent"] = _ensure_accent_contrast(out["accent"], top, bottom, text)
    return out


def resolve_animated_brand(
    company: dict[str, Any] | None,
    *,
    theme: str = "executive_navy",
) -> AnimatedBrandAssets:
    brand = resolve_brand_guidelines(company)
    palette = dict(THEME_PALETTES.get(theme, THEME_PALETTES["executive_navy"]))
    # Colours the client typed on their own profile win over a registered brand's defaults (the registry
    # entry may predate a rebrand); free text like "Navy: #142B4A  Teal: #159A9C" is accepted.
    own = [(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
           for h in _HEX_RE.findall(str((company or {}).get("brand_colors") or ""))]
    hexes = own or _parse_brand_hexes(brand)
    if theme == "executive_navy" and hexes:
        # Background = the first brand colour that carries white text; a light brand colour (gold,
        # sky blue...) makes a far better accent than a darkened, muddy background.
        usable = [h for h in hexes if relative_luminance(h) < 0.9]  # ignore white/near-white entries
        dark = [h for h in usable if contrast_ratio(LIGHT_TEXT, h) >= MIN_TEXT_CONTRAST]
        primary = dark[0] if dark else (usable[0] if usable else hexes[0])
        palette["bg_top"] = primary
        # Derive the bottom stop from the brand primary (a deeper shade of the same hue) instead of a
        # fixed navy, which turned light brand colours into a muddy two-hue gradient.
        palette["bg_bottom"] = scale_rgb(primary, 0.45)
        others = [h for h in usable if h != primary]
        if len(hexes) >= 3 and hexes[2] in others:
            palette["accent"] = hexes[2]
        elif others:
            # Most legible remaining brand colour on the background.
            palette["accent"] = max(others, key=lambda h: contrast_ratio(h, primary))
    palette = enforce_palette_contrast(palette)
    return AnimatedBrandAssets(
        brand=brand,
        bg_top=palette["bg_top"],
        bg_bottom=palette["bg_bottom"],
        accent=palette["accent"],
        text_color=palette["text"],
        muted_color=palette["muted"],
        logo_path=brand.logo_path if brand.logo_available else None,
    )


_FONT_DIRS = (Path(r"C:\Windows\Fonts"), Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/truetype"))

# Each list is in preference order. Every "arabic" capable entry carries Arabic presentation forms
# (needed because Pillow draws pre-shaped text). Segoe UI Black is Latin-only, so it is display-only.
_FONT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "regular": ("segoeui.ttf", "tahoma.ttf", "arial.ttf", "DejaVuSans.ttf"),
    "semibold": ("seguisb.ttf", "segoeuib.ttf", "tahomabd.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"),
    "bold": ("segoeuib.ttf", "tahomabd.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"),
    "display": ("seguibl.ttf", "ariblk.ttf", "segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"),
}
_ARABIC_SAFE = {"segoeui.ttf", "seguisb.ttf", "segoeuib.ttf", "tahoma.ttf", "tahomabd.ttf", "arial.ttf", "arialbd.ttf",
                "DejaVuSans.ttf", "DejaVuSans-Bold.ttf"}
_FONT_CACHE: dict[tuple[str, bool, int], Any] = {}


def _find_font_file(weight: str, *, arabic: bool) -> Path | None:
    for name in _FONT_CANDIDATES.get(weight, _FONT_CANDIDATES["regular"]):
        if arabic and name not in _ARABIC_SAFE:
            continue
        for d in _FONT_DIRS:
            p = d / name
            if p.is_file():
                return p
    return None


def load_weighted_font(size: int, *, weight: str = "regular", arabic: bool = False) -> Any:
    """Cached TrueType font of a given weight; Arabic requests only return fonts with Arabic glyphs."""
    size = max(8, int(size))
    key = (weight, bool(arabic), size)
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached
    env_font = os.getenv("ANIMATED_FONT_PATH", "").strip()
    path = Path(env_font) if env_font and Path(env_font).is_file() else _find_font_file(weight, arabic=arabic)
    font: Any
    try:
        font = ImageFont.truetype(str(path), size=size) if path else ImageFont.load_default(size=size)
    except OSError:
        font = ImageFont.load_default(size=size)
    _FONT_CACHE[key] = font
    return font


def find_system_font() -> Path | None:
    """Locate a reliable TrueType font supporting both Latin and Arabic glyphs."""
    env_font = os.getenv("ANIMATED_FONT_PATH", "").strip()
    if env_font and Path(env_font).is_file():
        return Path(env_font)
    return _find_font_file("regular", arabic=True)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return load_weighted_font(size, weight="regular", arabic=True)


def load_scaled_logo(logo_path: Path, max_width: int, max_height: int) -> Image.Image:
    with Image.open(logo_path) as raw:
        img = raw.convert("RGBA")
        scale = min(max_width / max(1, img.width), max_height / max(1, img.height))
        new_w = max(1, int(img.width * scale))
        new_h = max(1, int(img.height * scale))
        return img.resize((new_w, new_h), Image.Resampling.LANCZOS)
