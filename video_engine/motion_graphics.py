"""Phase 3 Glassmorphism Motion Graphics Engine.

Renders crisp anti-aliased frosted glass panels, specular reflections, animated
KPI bar charts, floating progress indicators, and tenant-branded end cards using
Pillow RGBA (CPU-only, low RAM, zero browser required).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from video_engine.storyboard_director import BrandPalette

try:
    import arabic_reshaper as _arabic_reshaper
    from bidi.algorithm import get_display as _bidi_get_display
except Exception:  # pragma: no cover - optional fallback guard
    _arabic_reshaper = None
    _bidi_get_display = None


def has_arabic(text: str) -> bool:
    """Return True if text contains any Arabic Unicode characters."""
    return any("\u0600" <= ch <= "\u06FF" or "\u0750" <= ch <= "\u077F" or "\u08A0" <= ch <= "\u08FF" for ch in (text or ""))


def shape_text(text: str) -> str:
    """Shape Arabic glyphs and apply BiDi ordering for Pillow rendering. Preserves English unchanged."""
    s = str(text or "")
    if not s or not has_arabic(s):
        return s
    if _arabic_reshaper is not None and _bidi_get_display is not None:
        try:
            return _bidi_get_display(_arabic_reshaper.reshape(s))
        except Exception:  # noqa: BLE001
            return s
    return s


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: Any,
    max_width: float,
    max_lines: int = 2,
) -> list[str]:
    """Word-wrap logical text to fit max_width/max_lines, then shape each line for BiDi/Arabic."""
    words = " ".join(str(text or "").split()).split(" ")
    if not words or words == [""]:
        return []
    logical_lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if not cur or draw.textlength(shape_text(cand), font=font) <= max_width:
            cur = cand
            continue
        logical_lines.append(cur)
        if len(logical_lines) >= max_lines:
            last = logical_lines[-1]
            while last and draw.textlength(shape_text(f"{last}…"), font=font) > max_width:
                last = last.rsplit(" ", 1)[0] if " " in last else last[:-1]
            logical_lines[-1] = f"{last}…" if last else f"{w[:3]}…"
            return [shape_text(ln) for ln in logical_lines]
        cur = w
    if cur:
        logical_lines.append(cur)
    return [shape_text(ln) for ln in logical_lines[:max_lines]]


def load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


@lru_cache(maxsize=64)
def _cached_glass_shadow(cw: int, ch: int, radius: int) -> Image.Image:
    """Pre-blurred local drop shadow RGBA image (avoids full-canvas GaussianBlur every frame)."""
    pad = 28
    sw, sh = cw + pad * 2, ch + pad * 2
    img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle(
        [pad + 4, pad + 10, pad + cw + 4, pad + ch + 12],
        radius=radius,
        fill=(0, 8, 16, 110),
    )
    return img.filter(ImageFilter.GaussianBlur(radius=12))


@lru_cache(maxsize=64)
def _cached_glass_mask(cw: int, ch: int, radius: int) -> Image.Image:
    mask = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, cw, ch], radius=radius, fill=255)
    return mask


@lru_cache(maxsize=64)
def _cached_glass_reflection(cw: int, ch: int) -> Image.Image:
    refl = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(refl).polygon(
        [(0, 0), (int(cw * 0.48), 0), (int(cw * 0.18), ch), (0, ch)],
        fill=(255, 255, 255, 20),
    )
    return refl


@lru_cache(maxsize=64)
def _cached_glass_edge(cw: int, ch: int, radius: int, border_alpha: int) -> Image.Image:
    edge = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(edge).rounded_rectangle(
        [0, 0, cw - 1, ch - 1],
        radius=radius,
        outline=(220, 245, 255, border_alpha),
        width=2,
    )
    return edge


@lru_cache(maxsize=64)
def _cached_glass_tint(cw: int, ch: int, tint_rgb: tuple[int, int, int], fill_alpha: int) -> Image.Image:
    return Image.new("RGBA", (cw, ch), (*tint_rgb, fill_alpha))


def draw_glass_panel(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    *,
    tint_rgb: tuple[int, int, int] = (14, 52, 66),
    fill_alpha: int = 86,
    blur_radius: int = 14,
    radius: int = 24,
    border_alpha: int = 145,
) -> None:
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(canvas.width, box[2]), min(canvas.height, box[3])
    cw, ch = x1 - x0, y1 - y0
    if cw <= 6 or ch <= 6:
        return

    # 1. Cached local drop shadow (composited only over panel+pad region, clipped safely at canvas edges)
    pad = 28
    shadow = _cached_glass_shadow(cw, ch, radius)
    sx0, sy0 = x0 - pad, y0 - pad
    crop_l, crop_t = max(0, -sx0), max(0, -sy0)
    crop_r = min(shadow.width, canvas.width - sx0)
    crop_b = min(shadow.height, canvas.height - sy0)
    if crop_r > crop_l and crop_b > crop_t:
        sh_slice = shadow if (crop_l == 0 and crop_t == 0 and crop_r == shadow.width and crop_b == shadow.height) else shadow.crop((crop_l, crop_t, crop_r, crop_b))
        canvas.alpha_composite(sh_slice, dest=(sx0 + crop_l, sy0 + crop_t))

    # 2. Local frosted background blur + cached tint + cached specular reflection
    crop = canvas.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(radius=blur_radius))
    frosted = Image.alpha_composite(crop, _cached_glass_tint(cw, ch, tint_rgb, fill_alpha))
    frosted = Image.alpha_composite(frosted, _cached_glass_reflection(cw, ch))

    # 3. Cached rounded-rectangle mask paste + cached local border overlay
    canvas.paste(frosted, (x0, y0), _cached_glass_mask(cw, ch, radius))
    canvas.alpha_composite(_cached_glass_edge(cw, ch, radius, border_alpha), dest=(x0, y0))


def draw_kpi_chart_card(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    bars: tuple[float, ...],
    progress: float,
    palette: BrandPalette,
    *,
    title: str = "PERFORMANCE INDEX",
) -> None:
    draw_glass_panel(canvas, box, tint_rgb=palette.secondary, fill_alpha=95, radius=20)
    d = ImageDraw.Draw(canvas)
    f_lbl = load_font(max(12, int((box[3] - box[1]) * 0.085)), bold=True)
    d.text((box[0] + 22, box[1] + 18), title, font=f_lbl, fill=(*palette.accent, 245))

    inner_w = max(40, box[2] - box[0] - 48)
    bw = max(14, int(inner_w / max(1, len(bars) * 1.45)))
    gap = max(10, int(bw * 0.42))
    bx0 = box[0] + 24
    by_base = box[3] - 24
    max_h = max(30, int((box[3] - box[1]) * 0.58))
    k = ease_out_cubic(progress)
    for i, val in enumerate(bars):
        bh = int(max_h * val * k)
        x0 = bx0 + i * (bw + gap)
        col = (*palette.accent, 240) if i == len(bars) - 1 else (200, 226, 242, 185)
        d.rounded_rectangle([x0, by_base - bh, x0 + bw, by_base], radius=6, fill=col)


def draw_progress_stepper(
    canvas: Image.Image,
    w: int,
    h: int,
    active_idx: int,
    total_steps: int,
    progress: float,
    palette: BrandPalette,
) -> None:
    d = ImageDraw.Draw(canvas)
    y = int(h * 0.075)
    xs = [int(w * (0.28 + 0.44 * (i / max(1, total_steps - 1)))) for i in range(total_steps)]
    r = max(14, int(h * 0.023))
    d.line([(xs[0], y), (xs[-1], y)], fill=(210, 232, 240, 80), width=3)
    fx = int(xs[0] + (xs[-1] - xs[0]) * max(0.0, min(1.0, progress)))
    d.line([(xs[0], y), (fx, y)], fill=(*palette.accent, 240), width=4)
    f_num = load_font(max(12, int(h * 0.020)), bold=True)
    for i, cx in enumerate(xs):
        active = i == active_idx
        fill = (*palette.accent, 245) if active else (*palette.primary, 215)
        d.ellipse([cx - r, y - r, cx + r, y + r], fill=fill, outline=(255, 255, 255, 225 if active else 120), width=2)
        txt = f"0{i + 1}"
        tw = d.textlength(txt, font=f_num)
        d.text((cx - tw / 2, y - int(r * 0.62)), txt, font=f_num, fill=(255, 255, 255, 255))


def draw_brand_endcard(
    canvas: Image.Image,
    palette: BrandPalette,
    *,
    reveal: float = 1.0,
) -> None:
    w, h = canvas.size
    portrait = h > w
    square = abs(w - h) < min(w, h) * 0.15
    k = ease_out_cubic(reveal)
    overlay = Image.new("RGBA", (w, h), (*palette.primary, int(205 * k)))
    canvas.alpha_composite(overlay)
    if portrait:
        box = (int(w * 0.08), int(h * 0.22), int(w * 0.92), int(h * 0.78))
    elif square:
        box = (int(w * 0.10), int(h * 0.18), int(w * 0.90), int(h * 0.80))
    else:
        box = (int(w * 0.20), int(h * 0.18), int(w * 0.80), int(h * 0.80))
    draw_glass_panel(canvas, box, tint_rgb=palette.secondary, fill_alpha=88, radius=28, border_alpha=170)

    d = ImageDraw.Draw(canvas)
    box_w = box[2] - box[0]
    inner_max_w = max(140.0, box_w - 64.0)

    cy = int(box[1] + (box[3] - box[1]) * 0.29)
    if palette.logo_path and Path(palette.logo_path).is_file():
        from video_engine.logo_system import resolve_company_transparent_logo

        lp = resolve_company_transparent_logo(None, palette.logo_path) or palette.logo_path
        logo = Image.open(lp).convert("RGBA")
        max_lw = box_w * 0.56
        max_lh = (box[3] - box[1]) * 0.24
        ratio = min(max_lw / max(1, logo.width), max_lh / max(1, logo.height))
        lw, lh = max(1, int(logo.width * ratio)), max(1, int(logo.height * ratio))
        logo = logo.resize((lw, lh), Image.Resampling.LANCZOS)
        # Render genuine transparent PNG directly with NO white rectangular box
        canvas.alpha_composite(logo, (w // 2 - lw // 2, cy - lh // 2))

    name_sz = max(24, int(min(w, h) * (0.056 if portrait else 0.060)))
    tag_sz = max(17, int(min(w, h) * (0.036 if portrait else 0.038)))
    url_sz = max(15, int(min(w, h) * 0.030))
    f_name = load_font(name_sz, bold=True)
    f_tag = load_font(tag_sz, bold=False)
    f_url = load_font(url_sz, bold=True)

    y_cursor = int(box[1] + (box[3] - box[1]) * 0.50)
    name_lines = wrap_text(d, palette.company_name, f_name, inner_max_w, max_lines=2)
    for ln in name_lines:
        nw = d.textlength(ln, font=f_name)
        d.text((w / 2 - nw / 2, y_cursor), ln, font=f_name, fill=(255, 255, 255, 255))
        y_cursor += int(name_sz * 1.25)

    y_cursor += int(min(w, h) * 0.015)
    tag_lines = wrap_text(d, palette.tagline, f_tag, inner_max_w, max_lines=3)
    for ln in tag_lines:
        tw = d.textlength(ln, font=f_tag)
        d.text((w / 2 - tw / 2, y_cursor), ln, font=f_tag, fill=(216, 234, 242, 240))
        y_cursor += int(tag_sz * 1.32)

    if palette.website:
        site_txt = shape_text(palette.website)
        uw = d.textlength(site_txt, font=f_url)
        pill_y0 = min(box[3] - int(url_sz * 2.2) - 18, y_cursor + int(min(w, h) * 0.025))
        pill_y1 = pill_y0 + int(url_sz * 1.85)
        d.rounded_rectangle(
            [int(w / 2 - uw / 2 - 26), pill_y0, int(w / 2 + uw / 2 + 26), pill_y1],
            radius=20, fill=(*palette.accent, 240),
        )
        d.text((w / 2 - uw / 2, pill_y0 + int(url_sz * 0.32)), site_txt, font=f_url, fill=(10, 28, 36, 255))
