"""Realistic 3D-rendered sets for the 3D character studio, generated once per company and cached.

Each set is an empty, softly defocused CGI environment in the same render style as the character packs
(so the composite reads as one shot), with the company's brand colours worked into the decor.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFilter

from video.animated.character_images import IMAGE_COST_ESTIMATE_USD, CharacterImageError, generate_image

logger = logging.getLogger("postroom.video.backdrops")

BACKDROP_ROOT = Path(__file__).resolve().parents[2] / "assets" / "backdrops"
SETS: tuple[str, ...] = ("office", "meeting", "lobby")

_SET_DESC = {
    "office": (
        "a modern executive office in Riyadh with floor-to-ceiling windows overlooking the city skyline with the "
        "Kingdom Centre tower in the distance, warm late-afternoon sunlight, a walnut desk with a laptop and "
        "neat documents, green plants"
    ),
    "meeting": (
        "a bright glass-walled meeting room with a large wall screen showing clean upward business charts, a long "
        "table with leather chairs, the Riyadh skyline behind the glass"
    ),
    "lobby": (
        "an elegant corporate reception lobby with warm beige marble, soft cove lighting, tall plants and an "
        "abstract geometric wall feature with subtle Arabic patterns"
    ),
}
_LOCK = threading.Lock()


def orientation_for(aspect_ratio: str) -> str:
    return "portrait" if aspect_ratio == "9:16" else "landscape"


def backdrop_path(company_id: int | str, set_name: str, orientation: str) -> Path:
    return BACKDROP_ROOT / f"company_{company_id}" / f"{set_name}_{orientation}.png"


def missing_backdrops(company_id: int | str, orientation: str, sets: tuple[str, ...] = SETS) -> list[str]:
    return [s for s in sets if not backdrop_path(company_id, s, orientation).is_file()]


def estimate_backdrop_cost(company_id: int | str, aspect_ratio: str) -> float:
    return round(len(missing_backdrops(company_id, orientation_for(aspect_ratio))) * IMAGE_COST_ESTIMATE_USD, 3)


def _colour_words(company: dict[str, Any] | None) -> str:
    hexes = re.findall(r"#[0-9a-fA-F]{6}", str((company or {}).get("brand_colors") or ""))
    if not hexes:
        return "deep navy and teal"
    return " and ".join(hexes[:2])


def backdrop_prompt(set_name: str, company: dict[str, Any] | None, orientation: str) -> str:
    what = re.sub(r"\s+", " ", str((company or {}).get("what_they_do") or "")).strip()[:80]
    firm = f" for a firm that does {what}" if what else ""
    framing = (
        "Vertical 9:16-friendly composition, eye-level camera" if orientation == "portrait" else "Wide eye-level camera"
    )
    return (
        "Premium 3D CGI environment render in the style of a modern high-end animated feature film, physically "
        f"based lighting and materials. {_SET_DESC[set_name]}{firm}. Subtle brand accents in {_colour_words(company)} "
        f"in the decor. {framing}; the centre of the frame is open space where a presenter will stand. Shallow depth "
        "of field: the background is softly out of focus. Empty scene: no people, no characters, no text, no "
        "letters, no logos, no watermarks."
    )


def ensure_backdrops(
    company: dict[str, Any] | None,
    aspect_ratio: str,
    *,
    sets: tuple[str, ...] = SETS,
    max_spend_usd: float | None = None,
    on_cost: Callable[[str, float], None] | None = None,
) -> tuple[dict[str, Path], float]:
    """Return {set: path} for this company/orientation, generating missing sets. Returns (paths, spent)."""
    company_id = (company or {}).get("id") or "default"
    orient = orientation_for(aspect_ratio)
    todo = missing_backdrops(company_id, orient, sets)
    spent = 0.0
    if todo:
        if os.getenv("VIDEO_TEST_MODE", "false").strip().lower() in ("1", "true", "yes", "on"):
            todo = []  # test mode: never pay; missing sets fall back to the procedural studio below
        elif max_spend_usd is not None:
            affordable = int(max(0.0, max_spend_usd) // IMAGE_COST_ESTIMATE_USD)
            todo = todo[:affordable]

    def _gen(set_name: str) -> float:
        res = generate_image(
            backdrop_prompt(set_name, company, orient), aspect_ratio="2:3" if orient == "portrait" else "3:2"
        )
        dest = backdrop_path(company_id, set_name, orient)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".png.tmp")
        with Image.open(__import__("io").BytesIO(res.data)) as im:
            im.convert("RGB").save(tmp, format="PNG")
        tmp.replace(dest)
        if on_cost:
            on_cost(f"backdrop:{set_name}", res.cost_usd)
        logger.info("Backdrop %s/%s generated ($%.4f)", set_name, orient, res.cost_usd)
        return res.cost_usd

    if todo:
        with _LOCK, ThreadPoolExecutor(max_workers=3, thread_name_prefix="backdrop") as pool:
            for fut in [pool.submit(_gen, s) for s in todo]:
                try:
                    spent += fut.result()
                except CharacterImageError as exc:
                    logger.warning("Backdrop generation failed: %s", exc)
    out: dict[str, Path] = {}
    for s in sets:
        p = backdrop_path(company_id, s, orient)
        out[s] = p if p.is_file() else procedural_backdrop(company, s, orient)
    return out, round(spent, 5)


def procedural_backdrop(company: dict[str, Any] | None, set_name: str, orientation: str) -> Path:
    """Free fallback set: a soft, defocused studio gradient with bokeh in the brand colours."""
    from video.animated.branding import resolve_animated_brand

    brand = resolve_animated_brand(company)
    W, H = (1024, 1536) if orientation == "portrait" else (1536, 1024)
    dest = BACKDROP_ROOT / "procedural" / f"{(company or {}).get('id') or 'default'}_{set_name}_{orientation}.png"
    if dest.is_file():
        return dest
    img = Image.new("RGB", (W, H), brand.bg_bottom)
    d = ImageDraw.Draw(img)
    top, bot = brand.bg_top, brand.bg_bottom
    for y in range(H):
        t = y / H
        d.line([(0, y), (W, y)], fill=tuple(int(top[i] * (1 - t) + bot[i] * t) for i in range(3)))
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    import random

    rnd = random.Random(hash((set_name, orientation)) & 0xFFFF)
    for _ in range(26):
        r = rnd.randint(int(W * 0.03), int(W * 0.09))
        x, y = rnd.randint(0, W), rnd.randint(0, int(H * 0.7))
        col = brand.accent if rnd.random() < 0.5 else (255, 255, 255)
        gd.ellipse((x - r, y - r, x + r, y + r), fill=(*col, rnd.randint(18, 50)))
    glow = glow.filter(ImageFilter.GaussianBlur(W * 0.01))
    img = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest)
    return dest


__all__ = [
    "BACKDROP_ROOT",
    "SETS",
    "backdrop_prompt",
    "ensure_backdrops",
    "estimate_backdrop_cost",
    "missing_backdrops",
    "orientation_for",
    "procedural_backdrop",
]
