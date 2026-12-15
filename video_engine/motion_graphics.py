"""Phase 3 Glassmorphism Motion Graphics Engine.

Renders crisp anti-aliased frosted glass panels, specular reflections, animated
KPI bar charts, floating progress indicators, and tenant-branded end cards using
Pillow RGBA (CPU-only, low RAM, zero browser required).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from video_engine.storyboard_director import BrandPalette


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
    if x1 <= x0 + 6 or y1 <= y0 + 6:
        return
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle([x0 + 4, y0 + 10, x1 + 4, y1 + 12], radius=radius, fill=(0, 8, 16, 110))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=12))
    canvas.alpha_composite(shadow)

    crop = canvas.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(radius=blur_radius))
    frosted = Image.alpha_composite(crop, Image.new("RGBA", crop.size, (*tint_rgb, fill_alpha)))
    refl = Image.new("RGBA", crop.size, (0, 0, 0, 0))
    cw, ch = crop.size
    ImageDraw.Draw(refl).polygon([(0, 0), (int(cw * 0.48), 0), (int(cw * 0.18), ch), (0, ch)], fill=(255, 255, 255, 20))
    frosted = Image.alpha_composite(frosted, refl)

    mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, cw, ch], radius=radius, fill=255)
    canvas.paste(frosted, (x0, y0), mask)

    edge = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(edge).rounded_rectangle([x0, y0, x1, y1], radius=radius, outline=(220, 245, 255, border_alpha), width=2)
    canvas.alpha_composite(edge)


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
    k = ease_out_cubic(reveal)
    overlay = Image.new("RGBA", (w, h), (*palette.primary, int(205 * k)))
    canvas.alpha_composite(overlay)
    box = (int(w * 0.20), int(h * 0.18), int(w * 0.80), int(h * 0.80))
    draw_glass_panel(canvas, box, tint_rgb=palette.secondary, fill_alpha=88, radius=28, border_alpha=170)

    d = ImageDraw.Draw(canvas)
    cy = int(h * 0.36)
    if palette.logo_path and Path(palette.logo_path).is_file():
        logo = Image.open(palette.logo_path).convert("RGBA")
        ratio = min((w * 0.30) / max(1, logo.width), (h * 0.15) / max(1, logo.height))
        lw, lh = max(1, int(logo.width * ratio)), max(1, int(logo.height * ratio))
        logo = logo.resize((lw, lh), Image.Resampling.LANCZOS)
        d.rounded_rectangle([w // 2 - lw // 2 - 22, cy - lh // 2 - 14, w // 2 + lw // 2 + 22, cy + lh // 2 + 14],
                            radius=16, fill=(255, 255, 255, 245))
        canvas.alpha_composite(logo, (w // 2 - lw // 2, cy - lh // 2))

    f_name = load_font(max(24, int(h * 0.046)), bold=True)
    f_tag = load_font(max(17, int(h * 0.029)), bold=False)
    f_url = load_font(max(15, int(h * 0.024)), bold=True)
    nw = d.textlength(palette.company_name, font=f_name)
    d.text((w / 2 - nw / 2, int(h * 0.50)), palette.company_name, font=f_name, fill=(255, 255, 255, 255))
    tw = d.textlength(palette.tagline, font=f_tag)
    d.text((w / 2 - tw / 2, int(h * 0.58)), palette.tagline, font=f_tag, fill=(216, 234, 242, 240))
    if palette.website:
        uw = d.textlength(palette.website, font=f_url)
        d.rounded_rectangle([int(w / 2 - uw / 2 - 26), int(h * 0.66), int(w / 2 + uw / 2 + 26), int(h * 0.72)],
                            radius=20, fill=(*palette.accent, 240))
        d.text((w / 2 - uw / 2, int(h * 0.672)), palette.website, font=f_url, fill=(10, 28, 36, 255))
