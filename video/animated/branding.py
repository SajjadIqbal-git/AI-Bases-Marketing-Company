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


def resolve_animated_brand(
    company: dict[str, Any] | None,
    *,
    theme: str = "executive_navy",
) -> AnimatedBrandAssets:
    brand = resolve_brand_guidelines(company)
    palette = dict(THEME_PALETTES.get(theme, THEME_PALETTES["executive_navy"]))
    hexes = _parse_brand_hexes(brand)
    if theme == "executive_navy" and len(hexes) >= 2:
        palette["bg_top"] = hexes[0]
        if len(hexes) >= 3:
            palette["accent"] = hexes[2]
    return AnimatedBrandAssets(
        brand=brand,
        bg_top=palette["bg_top"],
        bg_bottom=palette["bg_bottom"],
        accent=palette["accent"],
        text_color=palette["text"],
        muted_color=palette["muted"],
        logo_path=brand.logo_path if brand.logo_available else None,
    )


def find_system_font() -> Path | None:
    """Locate a reliable TrueType font supporting both Latin and Arabic glyphs on Windows."""
    env_font = os.getenv("ANIMATED_FONT_PATH", "").strip()
    if env_font and Path(env_font).is_file():
        return Path(env_font)
    candidates = [
        Path(r"C:\Windows\Fonts\tahoma.ttf"),
        Path(r"C:\Windows\Fonts\tahomabd.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = find_system_font()
    if font_path is not None:
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def load_scaled_logo(logo_path: Path, max_width: int, max_height: int) -> Image.Image:
    with Image.open(logo_path) as raw:
        img = raw.convert("RGBA")
        scale = min(max_width / max(1, img.width), max_height / max(1, img.height))
        new_w = max(1, int(img.width * scale))
        new_h = max(1, int(img.height * scale))
        return img.resize((new_w, new_h), Image.Resampling.LANCZOS)
