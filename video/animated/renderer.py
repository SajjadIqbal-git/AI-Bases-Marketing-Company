"""Motion-graphics renderer: per-frame Pillow/numpy compositing piped into a CPU-bounded FFmpeg encode.

Every frame is built from three layers:

1. A **continuously moving background** shared by the whole video (it never resets at scene cuts): a
   slowly rotating brand gradient with drifting colour blooms and periodic light sweeps (computed at
   1/6 resolution with numpy and upscaled, so it costs a few ms), plus full-resolution rising particles,
   soft bokeh, thin rings with orbiting dots and gliding light streaks.
2. A **kinetic content layer** per scene: word-by-word staggered headline reveals, growing accent bars
   with a travelling glint, check marks that draw themselves, counters and progress rings, service
   cards linked by a drawing timeline, a pulsing / shining CTA button. Once settled, the whole layer
   keeps a slow push-in and drift so text never sits still, and it leaves with a slide / zoom / rise /
   fade or a diagonal brand wipe into the next scene.
3. **Persistent chrome**: one logo badge (hidden on the CTA end card, which shows the hero logo instead),
   the website footer and a progress bar.

Frames are streamed as raw RGB into libx264.
"""

from __future__ import annotations

import logging
import math
import re
import subprocess
import os
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from video.animated.branding import (
    AnimatedBrandAssets,
    contrast_ratio,
    load_scaled_logo,
    load_weighted_font,
    mix_rgb,
    resolve_animated_brand,
    scale_rgb,
)
from video.animated.planner import AnimatedScene, AnimatedScenePlan, strip_url_scheme
from video.animated.typography import (
    balance_lines,
    contains_arabic,
    shape_for_pillow,
    strip_bidi_controls,
    text_width,
)
from video.composer import (
    ASPECT_DIMENSIONS,
    ComposerError,
    ProbeResult,
    _ffmpeg_preset,
    _ffmpeg_threads,
    _ffmpeg_timeout_seconds,
    _get_semaphore,
    check_ffmpeg_available,
    probe_media_file,
)

logger = logging.getLogger("postroom.video.animated")

FPS = 25
WIPE_HALF = 0.26  # seconds the wipe panel takes to cover (and then uncover) the frame
ENTER_DUR = 0.5
TRANS_IN = 0.55  # content-layer entrance transform
TRANS_OUT = 0.42  # content-layer exit transform
HOLD_ZOOM = 0.035  # slow push-in of the settled content layer across a scene
_PUNCT = ".,!?؟:;\"'“”"


class AnimatedRenderError(ComposerError):
    """Raised when animated video rendering fails."""


class AnimatedCancelledError(AnimatedRenderError):
    """Raised when animated rendering is cancelled."""


@dataclass(frozen=True)
class AnimatedRenderResult:
    output_path: Path
    probe: ProbeResult
    scene_count: int


# --------------------------------------------------------------------------------------------------
# Easing + small drawing helpers
# --------------------------------------------------------------------------------------------------


def _clamp01(v: float) -> float:
    return 0.0 if v < 0 else 1.0 if v > 1 else v


def _ease_out_cubic(p: float) -> float:
    p = _clamp01(p)
    return 1 - (1 - p) ** 3


def _ease_out_back(p: float) -> float:
    p = _clamp01(p)
    c1, c3 = 1.4, 2.4
    return 1 + c3 * (p - 1) ** 3 + c1 * (p - 1) ** 2


def _ease_in_out(p: float) -> float:
    p = _clamp01(p)
    return 4 * p**3 if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2


def _ease_in_cubic(p: float) -> float:
    p = _clamp01(p)
    return p * p * p


_ALPHA_LUTS = [[int(round(a * k / 32.0)) for a in range(256)] for k in range(33)]


def _with_alpha(img: Image.Image, opacity: float) -> Image.Image:
    k = int(round(_clamp01(opacity) * 32))
    if k >= 32:
        return img
    out = img.copy()
    out.putalpha(img.getchannel("A").point(_ALPHA_LUTS[k]))
    return out


def _blit(canvas: Image.Image, img: Image.Image, x: int, y: int) -> None:
    """alpha_composite with clipping (alpha_composite rejects negative / overflowing offsets).

    On an RGB target (a final frame) the sprite is pasted through its own alpha instead.
    """
    if canvas.mode != "RGBA":
        canvas.paste(img, (int(x), int(y)), img)
        return
    cw, ch = canvas.size
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(cw, x + img.width), min(ch, y + img.height)
    if x1 <= x0 or y1 <= y0:
        return
    if (x0, y0, x1, y1) != (x, y, x + img.width, y + img.height):
        img = img.crop((x0 - x, y0 - y, x1 - x, y1 - y))
    canvas.alpha_composite(img, (x0, y0))


def _soft_circle(diameter: int, rgb: tuple[int, int, int], alpha: int, power: float = 1.6) -> Image.Image:
    size = max(4, diameter)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (size / 2)
    a = (np.clip(1 - d, 0, 1) ** power * alpha).astype(np.uint8)
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3] = rgb[0], rgb[1], rgb[2], a
    return Image.fromarray(arr, "RGBA")


def _ring(diameter: int, stroke: int, rgb: tuple[int, int, int], alpha: int) -> Image.Image:
    ss = 3  # supersample for a clean antialiased stroke
    big = Image.new("RGBA", (diameter * ss, diameter * ss), (*rgb, 0))
    ImageDraw.Draw(big).ellipse(
        [stroke * ss // 2, stroke * ss // 2, diameter * ss - stroke * ss // 2 - 1, diameter * ss - stroke * ss // 2 - 1],
        outline=(*rgb, alpha), width=max(1, stroke * ss),
    )
    return big.resize((diameter, diameter), Image.Resampling.LANCZOS)


def _arc_sprite(diameter: int, stroke: int, rgb: tuple[int, int, int], frac: float) -> Image.Image:
    ss = 2
    big = Image.new("RGBA", (diameter * ss, diameter * ss), (*rgb, 0))
    if frac > 0.002:
        ImageDraw.Draw(big).arc(
            [stroke * ss // 2, stroke * ss // 2, diameter * ss - stroke * ss // 2 - 1, diameter * ss - stroke * ss // 2 - 1],
            start=-90, end=-90 + 360 * min(1.0, frac), fill=(*rgb, 255), width=max(1, stroke * ss),
        )
    return big.resize((diameter, diameter), Image.Resampling.LANCZOS)


def _dot_grid(cols: int, rows: int, gap: int, radius: int, rgb: tuple[int, int, int], alpha: int) -> Image.Image:
    img = Image.new("RGBA", (cols * gap, rows * gap), (*rgb, 0))
    d = ImageDraw.Draw(img)
    for r in range(rows):
        for c in range(cols):
            cx, cy = c * gap + gap // 2, r * gap + gap // 2
            d.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=(*rgb, alpha))
    return img


def _streak(length: int, thickness: int, rgb: tuple[int, int, int], alpha: int, angle_deg: float) -> Image.Image:
    """Thin light streak with tapered ends, rotated to angle (antialiased)."""
    w, h = max(8, length), max(2, thickness)
    xs = np.linspace(-1, 1, w, dtype=np.float32)
    taper = np.clip(1 - np.abs(xs), 0, 1) ** 1.4
    ys = np.linspace(-1, 1, h + 4, dtype=np.float32)
    prof = np.clip(1 - np.abs(ys) * (h + 4) / max(1.0, h), 0, 1)
    a = (prof[:, None] * taper[None, :] * alpha).astype(np.uint8)
    arr = np.zeros((h + 4, w, 4), np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3] = rgb[0], rgb[1], rgb[2], a
    return Image.fromarray(arr, "RGBA").rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)


def _rounded_box(w: int, h: int, radius: int, fill: tuple[int, ...], *, shadow: bool = False,
                 outline: tuple[int, ...] | None = None, outline_w: int = 0) -> tuple[Image.Image, int]:
    """Rounded rectangle sprite; with shadow=True returns (sprite_with_shadow, padding)."""
    pad = int(max(6, h * 0.22)) if shadow else 0
    img = Image.new("RGBA", (w + pad * 2, h + pad * 2), (*fill[:3], 0))
    if shadow:
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle([pad, pad + pad // 3, pad + w, pad + h + pad // 3], radius=radius,
                                             fill=(0, 0, 0, 90))
        img = sh.filter(ImageFilter.GaussianBlur(pad / 2.2))
    layer = Image.new("RGBA", img.size, (*fill[:3], 0))
    ImageDraw.Draw(layer).rounded_rectangle([pad, pad, pad + w - 1, pad + h - 1], radius=radius, fill=fill,
                                            outline=outline, width=outline_w)
    img.alpha_composite(layer)
    return img, pad


def _line_metrics(font: Any) -> tuple[int, int]:
    try:
        asc, desc = font.getmetrics()
        return int(asc), int(desc)
    except AttributeError:
        return int(getattr(font, "size", 12)), 2


def _text_sprite(shaped: str, font: Any, fill: tuple[int, int, int]) -> Image.Image:
    """Draw already-shaped (visual order) text to a tight-height RGBA sprite."""
    asc, desc = _line_metrics(font)
    w = int(math.ceil(font.getlength(shaped))) + 4 if shaped else 1
    img = Image.new("RGBA", (max(1, w), asc + desc), (*fill, 0))
    if shaped:
        ImageDraw.Draw(img).text((0, 0), shaped, font=font, fill=(*fill, 255))
    return img


def _render_line(text: str, font: Any, fill: tuple[int, int, int], *, highlight: str = "",
                 accent: tuple[int, int, int] | None = None, tracking: float = 0.0) -> Image.Image:
    """Render one logical line (shaped for RTL) to a tight RGBA sprite, optionally colouring one word."""
    shaped = shape_for_pillow(text)
    asc, desc = _line_metrics(font)
    h = asc + desc
    space = text_width(font, " ") or font.size * 0.28
    if tracking > 0 and not contains_arabic(text):
        widths = [font.getlength(ch) for ch in shaped]
        track = font.size * tracking
        w = int(math.ceil(sum(widths) + track * max(0, len(shaped) - 1))) + 4
        img = Image.new("RGBA", (max(1, w), h), (*fill, 0))
        d = ImageDraw.Draw(img)
        x = 0.0
        for ch, cw in zip(shaped, widths):
            d.text((x, 0), ch, font=font, fill=(*fill, 255))
            x += cw + track
        return img
    tokens = shaped.split(" ")
    hl_target = shape_for_pillow(highlight).strip(_PUNCT) if highlight else ""
    widths = [font.getlength(tok) for tok in tokens]
    w = int(math.ceil(sum(widths) + space * max(0, len(tokens) - 1))) + 4
    img = Image.new("RGBA", (max(1, w), h), (*fill, 0))
    d = ImageDraw.Draw(img)
    x = 0.0
    for tok, tw in zip(tokens, widths):
        core = tok.strip(_PUNCT)
        col = accent if (accent and hl_target and core and core == hl_target) else fill
        d.text((x, 0), tok, font=font, fill=(*col, 255))
        x += tw + space
    return img


def _on_color(bg: tuple[int, int, int]) -> tuple[int, int, int]:
    return (255, 255, 255) if contrast_ratio((255, 255, 255), bg) >= contrast_ratio((17, 24, 39), bg) else (17, 24, 39)


# --------------------------------------------------------------------------------------------------
# Continuous background
# --------------------------------------------------------------------------------------------------


@dataclass
class _Particle:
    sprites: list[Image.Image]
    x0: float
    y0: float
    vy: float
    sway: float
    sway_period: float
    phase: float
    twinkle: float


class MotionBackground:
    """Ever-moving brand background. ``render(t)`` is a pure function of the global time."""

    LOWRES = 8

    def __init__(self, width: int, height: int, brand_assets: AnimatedBrandAssets, *, seed: int = 7) -> None:
        self.W, self.H = width, height
        rng = np.random.default_rng(seed)
        mn = min(width, height)
        self.mn = mn
        lw, lh = max(16, math.ceil(width / self.LOWRES)), max(16, math.ceil(height / self.LOWRES))
        ys, xs = np.mgrid[0:lh, 0:lw].astype(np.float32)
        # Aspect-correct coordinates: the short side spans [0, 1].
        sc = min(lw, lh)
        self.X = xs / sc
        self.Y = ys / sc
        self.cxn, self.cyn = float(self.X.max() / 2), float(self.Y.max() / 2)
        self.span = float(math.hypot(self.X.max(), self.Y.max()))
        top, bottom, accent = brand_assets.bg_top, brand_assets.bg_bottom, brand_assets.accent
        self.top = np.array(top, np.float32)
        self.bottom = np.array(bottom, np.float32)
        light_bg = brand_assets.text_color == (255, 255, 255)
        lift = mix_rgb(top, (255, 255, 255), 0.22 if light_bg else 0.0)
        deep = scale_rgb(bottom, 0.7) if light_bg else mix_rgb(bottom, accent, 0.12)
        # Drifting colour blooms (lissajous paths, periods 13-23 s): accent, lifted brand, deep shade.
        self.blobs = [
            (np.array(accent, np.float32), 0.55, 0.30 if light_bg else 0.20, 0.80, 0.25, 0.30, 0.22, 17.0, 13.0, 0.0),
            (np.array(lift, np.float32), 0.70, 0.35, 0.20, 0.30, 0.25, 0.20, 21.0, 15.0, 1.7),
            (np.array(mix_rgb(accent, top, 0.5), np.float32), 0.45, 0.28 if light_bg else 0.18,
             0.35, 0.85, 0.30, 0.18, 14.0, 19.0, 3.1),
            (np.array(deep, np.float32), 0.65, 0.35, 0.85, 0.85, 0.22, 0.25, 23.0, 17.0, 4.4),
        ]
        vd = np.sqrt(((self.X - self.cxn) / (self.cxn * 1.5)) ** 2 + ((self.Y - self.cyn) / (self.cyn * 1.5)) ** 2)
        self.vignette = (1 - np.clip(vd - 0.5, 0, 1) * 0.38)[..., None].astype(np.float32)
        self.sweep_rgb = np.array(mix_rgb(accent, (255, 255, 255), 0.6), np.float32)
        self.lw, self.lh = lw, lh

        light = mix_rgb(accent, (255, 255, 255), 0.35) if light_bg else scale_rgb(accent, 0.8)
        # ---- Full-resolution motion layer ----
        self.particles: list[_Particle] = []
        dust_n = 26 if mn >= 1000 else 20
        for _ in range(dust_n):
            r = int(rng.uniform(0.0025, 0.0065) * mn) + 1
            base = _soft_circle(r * 4, (255, 255, 255) if light_bg else light, int(rng.uniform(150, 230)), 1.2)
            sprites = [_with_alpha(base, k / 4) for k in range(1, 5)]
            self.particles.append(_Particle(sprites, rng.uniform(0, width), rng.uniform(0, height),
                                            rng.uniform(0.018, 0.05) * mn, rng.uniform(0.006, 0.02) * mn,
                                            rng.uniform(4, 9), rng.uniform(0, 6.28), rng.uniform(1.5, 4.0)))
        for _ in range(7):
            d = int(rng.uniform(0.05, 0.13) * mn)
            base = _soft_circle(d, mix_rgb(accent, (255, 255, 255), 0.3) if light_bg else accent,
                                int(rng.uniform(34, 60)), 2.0)
            sprites = [_with_alpha(base, k / 4) for k in range(2, 5)]
            self.particles.append(_Particle(sprites, rng.uniform(0, width), rng.uniform(0, height),
                                            rng.uniform(0.008, 0.02) * mn, rng.uniform(0.02, 0.05) * mn,
                                            rng.uniform(8, 14), rng.uniform(0, 6.28), rng.uniform(3, 6)))
        ring_rgb = mix_rgb(accent, (255, 255, 255), 0.3) if light_bg else accent
        self.rings = [
            # (radius, stroke, rgba, cx, cy, ax, ay, period, phase, orbit_speed rad/s)
            (mn * 0.39, max(2, int(mn * 0.003)), (*ring_rgb, 60), width * 0.92, height * 0.16,
             width * 0.03, height * 0.025, 19.0, 0.0, 0.32),
            (mn * 0.21, max(2, int(mn * 0.0025)), (*ring_rgb, 70), width * 0.06, height * 0.86,
             width * 0.025, height * 0.02, 15.0, 2.0, -0.55),
        ]
        self.orbit_dot = _soft_circle(max(10, int(mn * 0.03)), mix_rgb(accent, (255, 255, 255), 0.45), 230, 1.1)
        self.streaks = []
        for i in range(2):
            spr = _streak(int(mn * rng.uniform(0.35, 0.6)), max(2, int(mn * 0.0025)),
                          mix_rgb(accent, (255, 255, 255), 0.5), int(rng.uniform(70, 110)), 32.0)
            self.streaks.append((spr, rng.uniform(0.06, 0.12) * mn, rng.uniform(0, 1), i))
        gap = max(14, int(mn * 0.03))
        self.grid = _dot_grid(6, 4, gap, max(2, gap // 8), light, 70)

    def _field(self, t: float) -> np.ndarray:
        X, Y = self.X, self.Y
        ang = 0.9 + 0.55 * math.sin(2 * math.pi * t / 16.0)
        proj = (X - self.cxn) * math.cos(ang) + (Y - self.cyn) * math.sin(ang)
        g = np.clip(0.5 + proj / (self.span * 0.62), 0, 1)[..., None]
        img = self.top * (1 - g) + self.bottom * g
        for col, rad, inten, bx, by, ax, ay, px, py, ph in self.blobs:
            cx = bx * self.X.max() + ax * math.sin(2 * math.pi * t / px + ph)
            cy = by * self.Y.max() + ay * math.cos(2 * math.pi * t / py + ph * 0.7)
            pulse = 0.85 + 0.15 * math.sin(2 * math.pi * t / (px * 0.6) + ph)
            a = (np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (rad * rad)) * (inten * pulse))[..., None]
            img = img + (col - img) * a
        # Soft diagonal light sweep every ~5.5 s.
        period = 5.5
        ph = (t % period) / period
        pos = -0.4 + ph * (self.span + 0.8)
        band = np.exp(-(((X * 0.8 + Y * 0.6) - pos) ** 2) / 0.018)[..., None] * 0.11
        img = img + (self.sweep_rgb - img) * band
        img = img * self.vignette
        return np.clip(img, 0, 255).astype(np.uint8)

    def base(self, t: float, *, step: float = 0.0) -> Image.Image:
        """Upscaled gradient/bloom field. With ``step`` > 0 the (slow-moving) field is refreshed on a
        ``step``-second grid and cached, which halves the most expensive per-frame operation."""
        if step <= 0:
            return Image.fromarray(self._field(t), "RGB").resize((self.W, self.H), Image.Resampling.BILINEAR)
        k = int(round(t / step))
        cache = self.__dict__.setdefault("_base_cache", {})
        img = cache.get(k)
        if img is None:
            img = Image.fromarray(self._field(k * step), "RGB").resize((self.W, self.H), Image.Resampling.BILINEAR)
            cache[k] = img
            for old in [kk for kk in cache if kk < k - 8]:
                cache.pop(old, None)
        return img

    def render(self, t: float, *, base_step: float = 0.0) -> Image.Image:
        W, H = self.W, self.H
        frame = self.base(t, step=base_step).copy()
        # Rings drifting with dots orbiting along their circumference.
        draw = ImageDraw.Draw(frame, "RGBA")
        for rr, stroke, rgba, cx, cy, ax, ay, period, phase, omega in self.rings:
            ang = 2 * math.pi * t / period + phase
            rx = cx + ax * math.sin(ang)
            ry = cy + ay * math.cos(ang * 0.8)
            # Thin, low-alpha outline drawn directly (pasting a ring-sized RGBA sprite cost ~12 ms/frame).
            draw.ellipse([rx - rr, ry - rr, rx + rr, ry + rr], outline=rgba, width=stroke)
            for k in range(2):
                th = omega * t + phase + k * math.pi * 0.85
                dx, dy = rx + rr * math.cos(th), ry + rr * math.sin(th)
                d = self.orbit_dot
                frame.paste(d, (int(round(dx - d.width / 2)), int(round(dy - d.height / 2))), d)
        # Gliding light streaks (diagonal, wrap around).
        for spr, speed, off, i in self.streaks:
            travel = W + H + spr.width
            p = ((t * speed + off * travel) % travel) - spr.width
            x = p - (0.3 * H if i % 2 else 0)
            y = H * (0.15 + 0.3 * i) - p * 0.62 + H * 0.4
            frame.paste(spr, (int(x), int(y)), spr)
        # Dot-grid patch drifting in a corner.
        gx = W * 0.83 + W * 0.02 * math.sin(2 * math.pi * t / 9.0)
        gy = H * 0.62 + H * 0.02 * math.cos(2 * math.pi * t / 11.0)
        frame.paste(self.grid, (int(gx - self.grid.width / 2), int(gy)), self.grid)
        # Rising particles + bokeh.
        for p in self.particles:
            y = (p.y0 - p.vy * t) % (H + 80) - 40
            x = p.x0 + p.sway * math.sin(2 * math.pi * t / p.sway_period + p.phase)
            tw = 0.5 + 0.5 * math.sin(2 * math.pi * t / p.twinkle + p.phase)
            spr = p.sprites[min(len(p.sprites) - 1, int(tw * len(p.sprites)))]
            frame.paste(spr, (int(x - spr.width / 2), int(y - spr.height / 2)), spr)
        return frame


# --------------------------------------------------------------------------------------------------
# Scene model
# --------------------------------------------------------------------------------------------------


@dataclass
class _Element:
    img: Image.Image
    x: int
    y: int
    start: float
    kind: str = "rise"  # rise | slide | pop | fade | reveal | drop
    dur: float = ENTER_DUR
    dist: float = 0.0


def _draw(target: Image.Image) -> ImageDraw.ImageDraw:
    # On RGB frames draw with alpha blending; on transparent RGBA canvases pixels are replaced.
    return ImageDraw.Draw(target, "RGBA") if target.mode == "RGB" else ImageDraw.Draw(target)


class _Live:
    """Procedurally animated item.

    ``draw(target, t, ox, oy, part)``: ``part="all"`` draws the full animated state at local time ``t``;
    once ``t >= settle`` the item is split into a ``"static"`` part (baked into the cached settled layer)
    and a ``"dynamic"`` part (continuous motion drawn every frame).
    """

    under = False
    settle = 0.0
    has_dynamic = False

    def bbox(self) -> tuple[int, int, int, int]:
        raise NotImplementedError

    def draw(self, target: Image.Image, t: float, ox: float, oy: float, part: str = "all") -> None:
        raise NotImplementedError


class _BarLive(_Live):
    """Accent underline that grows, then carries a travelling glint."""

    has_dynamic = True

    def __init__(self, x: int, y: int, w: int, h: int, start: float, color: tuple[int, int, int], align: str) -> None:
        self.x, self.y, self.w, self.h, self.start, self.color, self.align = x, y, w, h, start, color, align
        self.glint = mix_rgb(color, (255, 255, 255), 0.7)
        self.settle = start + 0.6

    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.w, self.y + self.h

    def draw(self, target: Image.Image, t: float, ox: float, oy: float, part: str = "all") -> None:
        p = 1.0 if part == "static" else _ease_in_out((t - self.start) / 0.6)
        if p <= 0:
            return
        cw = max(self.h, int(self.w * p))
        left = self.x + (self.w - cw) // 2 if self.align == "center" else (self.x + self.w - cw if self.align == "right"
                                                                           else self.x)
        d = _draw(target)
        x0, y0 = int(left - ox), int(self.y - oy)
        if part != "dynamic":
            d.rounded_rectangle([x0, y0, x0 + cw, y0 + self.h], radius=self.h // 2, fill=(*self.color, 255))
        if part != "static" and p >= 1:
            ph = ((t - self.start - 0.6) % 2.4) / 1.2
            if ph < 1:
                gw = int(self.w * 0.22)
                gx = x0 - gw + int((cw + gw) * _ease_in_out(ph))
                a, b = max(x0, gx), min(x0 + cw, gx + gw)
                if b > a:
                    d.rectangle([a, y0, b, y0 + self.h], fill=(*self.glint, 255))


class _CheckLive(_Live):
    """Check badge that pops in, then draws its tick stroke."""

    STEPS = 14

    def __init__(self, x: int, y: int, size: int, start: float, bg: tuple[int, int, int], fg: tuple[int, int, int]):
        self.x, self.y, self.size, self.start = x, y, size, start
        self.settle = start + 0.6
        self.frames: list[Image.Image] = []
        ss = 4
        s = size * ss
        for k in range(self.STEPS + 1):
            big = Image.new("RGBA", (s, s), (*bg, 0))
            d = ImageDraw.Draw(big)
            d.ellipse([0, 0, s - 1, s - 1], fill=(*bg, 255))
            pts = [(s * 0.28, s * 0.52), (s * 0.44, s * 0.68), (s * 0.74, s * 0.35)]
            seg1 = math.dist(pts[0], pts[1])
            seg2 = math.dist(pts[1], pts[2])
            L = (seg1 + seg2) * k / self.STEPS
            path = [pts[0]]
            if L > 0:
                if L <= seg1:
                    f = L / seg1
                    path.append((pts[0][0] + (pts[1][0] - pts[0][0]) * f, pts[0][1] + (pts[1][1] - pts[0][1]) * f))
                else:
                    f = (L - seg1) / seg2
                    path += [pts[1], (pts[1][0] + (pts[2][0] - pts[1][0]) * f, pts[1][1] + (pts[2][1] - pts[1][1]) * f)]
                d.line(path, fill=(*fg, 255), width=max(2, int(s * 0.11)), joint="curve")
            self.frames.append(big.resize((size, size), Image.Resampling.LANCZOS))

    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.size, self.y + self.size

    def draw(self, target: Image.Image, t: float, ox: float, oy: float, part: str = "all") -> None:
        if part == "dynamic":
            return
        lt = 99.0 if part == "static" else t - self.start
        if lt <= 0:
            return
        pop = _ease_out_back(lt / 0.35)
        k = int(round(_clamp01((lt - 0.2) / 0.35) * self.STEPS))
        img = self.frames[k]
        if abs(pop - 1.0) > 0.001:
            n = max(1, int(self.size * max(0.05, pop)))
            img = img.resize((n, n), Image.Resampling.BILINEAR)
        _blit(target, img, int(self.x - ox) + (self.size - img.width) // 2, int(self.y - oy) + (self.size - img.height) // 2)


class _CounterLive(_Live):
    """Number that counts up from zero ("100+" -> 0..100 then the suffix). All glyph sprites are
    pre-rendered here, so no font rasterisation happens on the (multi-threaded) frame path."""

    STEPS = 40

    def __init__(self, cx: int, y: int, font: Any, text: str, color: tuple[int, int, int], start: float, dur: float):
        self.cx, self.y, self.text, self.start, self.dur = cx, y, text, start, dur
        self.settle = start + dur
        m = re.match(r"^(\D*?)(\d[\d,]*(?:\.\d+)?)(.*)$", text.strip())
        self.parts = (m.group(1), m.group(2), m.group(3)) if m else None
        self.full = _render_line(text, font, color)
        cache: dict[str, Image.Image] = {}
        self.steps: list[Image.Image] = []
        for k in range(self.STEPS + 1):
            txt = self._value_text(k / self.STEPS)
            if txt not in cache:
                cache[txt] = _render_line(txt, font, color)
            self.steps.append(cache[txt])

    def bbox(self) -> tuple[int, int, int, int]:
        w = int(self.full.width * 1.15)
        return self.cx - w // 2, self.y, self.cx + w // 2, self.y + self.full.height

    def _value_text(self, p: float) -> str:
        if not self.parts or p >= 1:
            return self.text
        pre, num, suf = self.parts
        dec = len(num.split(".")[1]) if "." in num else 0
        val = float(num.replace(",", "")) * _ease_out_cubic(p)
        s = f"{val:,.{dec}f}" if "," in num else f"{val:.{dec}f}"
        return f"{pre}{s}{suf if p > 0.85 else ''}"

    def draw(self, target: Image.Image, t: float, ox: float, oy: float, part: str = "all") -> None:
        if part == "dynamic":
            return
        lt = 99.0 if part == "static" else t - self.start
        if lt <= 0:
            return
        img = self.steps[int(round(_clamp01(lt / self.dur) * self.STEPS))]
        if lt < 0.25:
            img = _with_alpha(img, lt / 0.25)
        _blit(target, img, int(self.cx - img.width // 2 - ox), int(self.y - oy))


class _RingLive(_Live):
    """Progress ring that draws itself, then keeps a light dot orbiting along it."""

    STEPS = 36
    has_dynamic = True

    def __init__(self, cx: int, cy: int, d: int, stroke: int, start: float, dur: float, color: tuple[int, int, int],
                 track: tuple[int, int, int], frac: float = 1.0, under: bool = True) -> None:
        self.cx, self.cy, self.d, self.start, self.dur, self.frac = cx, cy, d, start, dur, frac
        self.under = under
        self.settle = start + dur
        self.track = _ring(d, stroke, track, 70)
        self.stroke, self.color = stroke, color
        self.arcs = [_arc_sprite(d, stroke, color, k / self.STEPS) for k in range(int(round(frac * self.STEPS)) + 1)]
        self.dot = _soft_circle(max(8, int(stroke * 4)), mix_rgb(color, (255, 255, 255), 0.6), 255, 1.0)

    def bbox(self) -> tuple[int, int, int, int]:
        r = self.d // 2 + self.dot.width
        return self.cx - r, self.cy - r, self.cx + r, self.cy + r

    def draw(self, target: Image.Image, t: float, ox: float, oy: float, part: str = "all") -> None:
        lt = 99.0 if part == "static" else t - self.start
        if lt <= 0:
            return
        x, y = int(self.cx - self.d // 2 - ox), int(self.cy - self.d // 2 - oy)
        p = _ease_in_out(lt / self.dur)
        if part != "dynamic":
            _blit(target, _with_alpha(self.track, lt / 0.3), x, y)
            _blit(target, self.arcs[min(len(self.arcs) - 1, int(round(p * self.frac * self.STEPS)))], x, y)
        if part != "static":
            th = -math.pi / 2 + 2 * math.pi * (p * self.frac if p < 1 else self.frac + (lt - self.dur) * 0.18)
            r = self.d / 2 - self.stroke / 2
            dx, dy = self.cx + r * math.cos(th), self.cy + r * math.sin(th)
            _blit(target, self.dot, int(dx - self.dot.width / 2 - ox), int(dy - self.dot.height / 2 - oy))


class _PulseLive(_Live):
    """Soft halo that breathes behind an element."""

    under = True
    has_dynamic = True

    def __init__(self, sprite: Image.Image, cx: int, cy: int, start: float, period: float = 1.6) -> None:
        self.variants = [_with_alpha(sprite, k / 8) for k in range(1, 9)]
        self.cx, self.cy, self.start, self.period = cx, cy, start, period
        self.settle = start
        self.w, self.h = sprite.size

    def bbox(self) -> tuple[int, int, int, int]:
        return self.cx - self.w // 2, self.cy - self.h // 2, self.cx + self.w // 2, self.cy + self.h // 2

    def draw(self, target: Image.Image, t: float, ox: float, oy: float, part: str = "all") -> None:
        lt = t - self.start
        if lt <= 0 or part == "static":
            return
        a = (0.45 + 0.55 * (0.5 + 0.5 * math.sin(2 * math.pi * lt / self.period))) * _clamp01(lt / 0.4)
        img = self.variants[max(0, min(7, int(a * 8) - 1))]
        _blit(target, img, int(self.cx - self.w // 2 - ox), int(self.cy - self.h // 2 - oy))


class _ShineLive(_Live):
    """Diagonal glossy sweep across a button, clipped to its shape (frames pre-rendered)."""

    has_dynamic = True
    STEPS = 24

    def __init__(self, mask: Image.Image, x: int, y: int, start: float, period: float = 2.6) -> None:
        self.x, self.y, self.start, self.period = x, y, start, period
        self.settle = start
        self.w, self.h = mask.size
        band = _streak(int(self.h * 0.9), int(self.h * 0.35), (255, 255, 255), 120, 70.0)
        self.frames: list[Image.Image] = []
        for k in range(self.STEPS):
            layer = Image.new("RGBA", (self.w, self.h), (255, 255, 255, 0))
            bx = int(-band.width + (self.w + band.width) * _ease_in_out(k / (self.STEPS - 1)))
            _blit(layer, band, bx, (self.h - band.height) // 2)
            layer.putalpha(ImageChops.multiply(layer.getchannel("A"), mask))
            self.frames.append(layer)

    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.w, self.y + self.h

    def draw(self, target: Image.Image, t: float, ox: float, oy: float, part: str = "all") -> None:
        lt = t - self.start
        if lt <= 0 or part == "static":
            return
        ph = (lt % self.period) / (self.period * 0.45)
        if ph >= 1:
            return
        _blit(target, self.frames[int(ph * (self.STEPS - 1))], int(self.x - ox), int(self.y - oy))


class _MarkerLive(_Live):
    """Solid highlight box that wipes in behind a word (kinetic-typography marker)."""

    under = True

    def __init__(self, x: int, y: int, w: int, h: int, start: float, color: tuple[int, int, int], rtl: bool) -> None:
        self.x, self.y, self.w, self.h, self.start, self.color, self.rtl = x, y, w, h, start, color, rtl
        self.settle = start + 0.4

    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.w, self.y + self.h

    def draw(self, target: Image.Image, t: float, ox: float, oy: float, part: str = "all") -> None:
        if part == "dynamic":
            return
        p = 1.0 if part == "static" else _ease_out_cubic((t - self.start) / 0.4)
        if p <= 0:
            return
        cw = max(2, int(self.w * p))
        x0 = int(self.x - ox) + (self.w - cw if self.rtl else 0)
        y0 = int(self.y - oy)
        _draw(target).rounded_rectangle([x0, y0, x0 + cw, y0 + self.h], radius=max(2, self.h // 7),
                                        fill=(*self.color, 255))


class _RowGlowLive(_Live):
    """Soft pill that travels from row to row, spotlighting each benefit in turn."""

    under = True
    has_dynamic = True

    def __init__(self, boxes: list[tuple[int, int, int, int]], start: float, color: tuple[int, int, int],
                 period: float = 1.3) -> None:
        self.boxes, self.start, self.color, self.period = boxes, start, color, period
        self.settle = start

    def bbox(self) -> tuple[int, int, int, int]:
        return (min(b[0] for b in self.boxes), min(b[1] for b in self.boxes), max(b[2] for b in self.boxes),
                max(b[3] for b in self.boxes))

    def draw(self, target: Image.Image, t: float, ox: float, oy: float, part: str = "all") -> None:
        lt = t - self.start
        if lt <= 0 or not self.boxes or part == "static":
            return
        i = int(lt / self.period) % len(self.boxes)
        ph = (lt % self.period) / self.period
        a = int(40 * math.sin(math.pi * ph))
        if a <= 1:
            return
        x0, y0, x1, y1 = self.boxes[i]
        _draw(target).rounded_rectangle([int(x0 - ox), int(y0 - oy), int(x1 - ox), int(y1 - oy)],
                                        radius=(y1 - y0) // 2, fill=(*self.color, a))


class _TimelineLive(_Live):
    """Connector line that draws between cards, then a light dot keeps travelling along it."""

    under = True
    has_dynamic = True

    def __init__(self, p0: tuple[int, int], p1: tuple[int, int], start: float, color: tuple[int, int, int],
                 thick: int) -> None:
        self.p0, self.p1, self.start, self.color, self.thick = p0, p1, start, color, thick
        self.settle = start + 0.9
        self.dot = _soft_circle(thick * 7, mix_rgb(color, (255, 255, 255), 0.6), 255, 1.0)

    def bbox(self) -> tuple[int, int, int, int]:
        r = self.dot.width
        return (min(self.p0[0], self.p1[0]) - r, min(self.p0[1], self.p1[1]) - r, max(self.p0[0], self.p1[0]) + r,
                max(self.p0[1], self.p1[1]) + r)

    def draw(self, target: Image.Image, t: float, ox: float, oy: float, part: str = "all") -> None:
        lt = 99.0 if part == "static" else t - self.start
        if lt <= 0:
            return
        p = _ease_in_out(lt / 0.9)
        x0, y0 = self.p0[0] - ox, self.p0[1] - oy
        if part != "dynamic":
            x1 = x0 + (self.p1[0] - self.p0[0]) * p
            y1 = y0 + (self.p1[1] - self.p0[1]) * p
            _draw(target).line([(x0, y0), (x1, y1)], fill=(*self.color, 190), width=self.thick)
        if part != "static" and p >= 1:
            q = ((lt - 0.9) % 2.2) / 2.2
            dx = x0 + (self.p1[0] - self.p0[0]) * q
            dy = y0 + (self.p1[1] - self.p0[1]) * q
            _blit(target, self.dot, int(dx - self.dot.width / 2), int(dy - self.dot.height / 2))


class _DriftLive(_Live):
    """Large faint sprite (watermark numeral) that fades in and keeps drifting sideways."""

    under = True
    has_dynamic = True

    def __init__(self, img: Image.Image, x: int, y: int, start: float, drift: float, span: float) -> None:
        self.img, self.x, self.y, self.start, self.drift, self.span = img, x, y, start, drift, span
        self.settle = start + 0.6

    def bbox(self) -> tuple[int, int, int, int]:
        m = int(abs(self.drift)) + 2
        return self.x - m, self.y, self.x + self.img.width + m, self.y + self.img.height

    def draw(self, target: Image.Image, t: float, ox: float, oy: float, part: str = "all") -> None:
        lt = t - self.start
        if lt <= 0 or part == "static":
            return
        img = _with_alpha(self.img, lt / 0.6) if lt < 0.6 else self.img
        dx = self.drift * (lt / max(0.1, self.span) - 0.5)
        _blit(target, img, int(self.x + dx - ox), int(self.y - oy))


HOLD_STEP = 0.0025  # quantisation of the settled layer's push-in (each step is cached once)


@dataclass
class _SceneArt:
    width: int
    height: int
    elements: list[_Element] = field(default_factory=list)
    lives: list[_Live] = field(default_factory=list)
    chrome: list[_Element] = field(default_factory=list)  # logo badge / footer for standalone renders
    background: MotionBackground | None = None
    duration: float = 5.0
    rtl: bool = False
    _origin: tuple[int, int, int, int] | None = None
    _settled: dict[float, Image.Image] = field(default_factory=dict)
    _lock: Any = field(default_factory=threading.RLock)  # re-entrant: scaled layers build the base first

    def bounds(self) -> tuple[int, int, int, int]:
        if self._origin is None:
            boxes = [(e.x, e.y, e.x + e.img.width, e.y + e.img.height) for e in self.elements]
            boxes += [lv.bbox() for lv in self.lives]
            if not boxes:
                self._origin = (0, 0, 2, 2)
            else:
                pad = int(min(self.width, self.height) * 0.06)
                x0 = max(0, min(b[0] for b in boxes) - pad)
                y0 = max(0, min(b[1] for b in boxes) - pad)
                x1 = min(self.width, max(b[2] for b in boxes) + pad)
                y1 = min(self.height, max(b[3] for b in boxes) + pad)
                self._origin = (x0, y0, max(x0 + 2, x1), max(y0 + 2, y1))
        return self._origin

    @property
    def settle_time(self) -> float:
        ends = [e.start + e.dur for e in self.elements] + [lv.settle for lv in self.lives]
        return max(ends) if ends else 0.0

    def hold_scale(self, t: float) -> float:
        """Slow push-in of the settled layer (starts once every entrance has finished)."""
        s0 = min(self.settle_time, self.duration * 0.6)
        return 1.0 + HOLD_ZOOM * _ease_in_out((t - s0) / max(0.5, self.duration - s0))

    def content_layer(self, t: float) -> tuple[Image.Image, int, int]:
        """Render the scene's animated content into a transparent canvas (+ its frame origin)."""
        x0, y0, x1, y1 = self.bounds()
        if t >= self.settle_time:
            canvas = self._settled_layer(1.0).copy()
            for lv in self.lives:
                if lv.has_dynamic:
                    lv.draw(canvas, t, x0, y0, "dynamic")
            return canvas, x0, y0
        canvas = Image.new("RGBA", (x1 - x0, y1 - y0), (255, 255, 255, 0))
        self._compose(canvas, t, x0, y0, "all")
        return canvas, x0, y0

    def _compose(self, canvas: Image.Image, t: float, x0: int, y0: int, part: str) -> None:
        for lv in self.lives:
            if lv.under:
                lv.draw(canvas, t, x0, y0, part)
        for el in self.elements:
            p = 99.0 if part == "static" else (t - el.start) / el.dur
            if p <= 0:
                continue
            if p >= 1:
                _blit(canvas, el.img, el.x - x0, el.y - y0)
                continue
            e = _ease_out_cubic(p)
            if el.kind == "pop":
                s = max(0.05, 0.6 + 0.4 * _ease_out_back(p))
                w, h = max(1, int(el.img.width * s)), max(1, int(el.img.height * s))
                img = _with_alpha(el.img.resize((w, h), Image.Resampling.BILINEAR), min(1.0, p * 2.2))
                _blit(canvas, img, el.x - x0 + (el.img.width - w) // 2, el.y - y0 + (el.img.height - h) // 2)
                continue
            if el.kind == "reveal":
                w = max(1, int(el.img.width * e))
                img = el.img.crop((el.img.width - w, 0, el.img.width, el.img.height)) if self.rtl else \
                    el.img.crop((0, 0, w, el.img.height))
                _blit(canvas, img, el.x - x0 + (el.img.width - w if self.rtl else 0), el.y - y0)
                continue
            dx = dy = 0.0
            if el.kind == "rise":
                dy = (1 - e) * el.dist
            elif el.kind == "drop":
                dy = -(1 - e) * el.dist
            elif el.kind == "slide":
                dx = (1 - e) * el.dist
            img = _with_alpha(el.img, min(1.0, p * 1.7))
            _blit(canvas, img, int(round(el.x - x0 + dx)), int(round(el.y - y0 + dy)))
        for lv in self.lives:
            if not lv.under:
                lv.draw(canvas, t, x0, y0, part)

    def _settled_layer(self, scale: float) -> Image.Image:
        key = round(scale, 4)
        img = self._settled.get(key)
        if img is not None:
            return img
        with self._lock:
            img = self._settled.get(key)
            if img is not None:
                return img
            if key == 1.0:
                x0, y0, x1, y1 = self.bounds()
                img = Image.new("RGBA", (x1 - x0, y1 - y0), (255, 255, 255, 0))
                self._compose(img, 0.0, x0, y0, "static")
            else:
                base = self._settled_layer(1.0)
                sw, sh = max(1, int(round(base.width * key))), max(1, int(round(base.height * key)))
                img = base.convert("RGBa").resize((sw, sh), Image.Resampling.BILINEAR).convert("RGBA")
            self._settled[key] = img
            return img

    def release(self) -> None:
        self._settled.clear()

    def draw_content(self, frame: Image.Image, t: float, *, scale: float = 1.0, dx: float = 0.0, dy: float = 0.0,
                     opacity: float = 1.0, hold: float = 1.0) -> None:
        """Composite the content layer onto ``frame``.

        ``scale``/``opacity`` are transition transforms; ``hold`` is the settled push-in. When the scene is
        settled and no transition is running, the cached (pre-scaled) settled layer is pasted and only the
        continuous parts (glints, orbit dots, glows) are drawn — the fast path for most frames.
        """
        if opacity <= 0.01:
            return
        x0, y0, x1, y1 = self.bounds()
        ccx, ccy = (x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy
        if t >= self.settle_time and opacity >= 0.995 and abs(scale - 1.0) < 1e-3:
            hq = 1.0 + round((hold - 1.0) / HOLD_STEP) * HOLD_STEP
            layer = self._settled_layer(hq)

            def _live_pass(under: bool) -> None:
                for lv in self.lives:
                    if lv.has_dynamic and lv.under == under:
                        bx0, by0, bx1, by1 = lv.bbox()
                        qx, qy = (bx0 + bx1) / 2, (by0 + by1) / 2
                        mx = ccx + (qx - (x0 + x1) / 2) * hq - qx
                        my = ccy + (qy - (y0 + y1) / 2) * hq - qy
                        lv.draw(frame, t, -mx, -my, "dynamic")

            _live_pass(True)
            frame.paste(layer, (int(round(ccx - layer.width / 2)), int(round(ccy - layer.height / 2))), layer)
            _live_pass(False)
            return
        canvas, _x0, _y0 = self.content_layer(t)
        total = scale * hold
        if abs(total - 1.0) > 0.0015:
            sw, sh = max(1, int(round(canvas.width * total))), max(1, int(round(canvas.height * total)))
            # Premultiplied resize: no dark fringes around antialiased glyph edges.
            canvas = canvas.convert("RGBa").resize((sw, sh), Image.Resampling.BILINEAR).convert("RGBA")
        if opacity < 0.995:
            canvas = _with_alpha(canvas, opacity)
        frame.paste(canvas, (int(round(ccx - canvas.width / 2)), int(round(ccy - canvas.height / 2))), canvas)

    def render(self, t: float) -> Image.Image:
        """Standalone full frame (thumbnails / previews): background, chrome and content."""
        if self.background is None:
            raise AnimatedRenderError("Scene art has no background (built for streaming only).")
        frame = self.background.render(t)
        for el in self.chrome:
            frame.paste(el.img, (el.x, el.y), el.img)
        self.draw_content(frame, t, hold=self.hold_scale(t))
        return frame


def _metrics(width: int, height: int, *, caption_safe: bool = False) -> dict[str, float]:
    vertical = height > width * 1.2
    wide = width > height * 1.2
    head = min(width * (0.09 if vertical else 0.082), height * 0.085)
    return {
        "head": head,
        "content_w": width * (0.72 if wide else 0.84),
        "max_head_lines": 4 if vertical else 3,
        "vertical": float(vertical),
        "wide": float(wide),
        "top": height * (0.075 if vertical else 0.07),
        # Burned-in captions sit 18% off the bottom (two lines reach up to ~0.68-0.73 H), so when they are
        # on, the scene content ends above that band instead of being covered by it.
        "bottom": height * ((0.69 if vertical else 0.655) if caption_safe else (0.80 if vertical else 0.85)),
    }


def _fit_headline(text: str, *, arabic: bool, base: float, max_w: float, max_lines: int) -> tuple[Any, list[str]]:
    size = base
    weight = "bold" if arabic else "display"
    while True:
        font = load_weighted_font(int(size), weight=weight, arabic=arabic)
        lines = balance_lines(text, font, max_w)
        if (len(lines) <= max_lines and all(text_width(font, ln) <= max_w for ln in lines)) or size <= base * 0.5:
            return font, lines
        size *= 0.92


def _logo_badge(brand_assets: AnimatedBrandAssets, max_w: int, max_h: int, *, arabic: bool) -> Image.Image:
    """Transparent company logo composited directly (wordmark badge only when no logo file exists)."""
    pad_x, pad_y = int(max_h * 0.32), int(max_h * 0.24)
    logo = None
    if brand_assets.logo_path is not None:
        try:
            from video_engine.logo_system import resolve_company_transparent_logo

            resolved = resolve_company_transparent_logo(None, str(brand_assets.logo_path)) or str(brand_assets.logo_path)
            logo = load_scaled_logo(Path(resolved), max_w, max_h)
        except OSError:
            logo = None
    if logo is not None:
        return logo.convert("RGBA")
    name = brand_assets.brand.official_name
    font = load_weighted_font(int(max_h * 0.34), weight="bold", arabic=contains_arabic(name) or arabic)
    wordmark = _render_line(
        name,
        font,
        brand_assets.bg_bottom if contrast_ratio(brand_assets.bg_bottom, (255, 255, 255)) >= 4.5 else (17, 24, 39),
    )
    if wordmark.width > max_w - pad_x * 2:
        r = (max_w - pad_x * 2) / wordmark.width
        wordmark = wordmark.resize((max(1, int(wordmark.width * r)), max(1, int(wordmark.height * r))), Image.Resampling.LANCZOS)
    bw, bh = wordmark.width + pad_x * 2, wordmark.height + pad_y * 2
    box, pad = _rounded_box(bw, bh, radius=int(bh * 0.28), fill=(255, 255, 255, 250), shadow=True)
    box.alpha_composite(wordmark, (pad + pad_x, pad + pad_y))
    return box


def _chip(text: str, font: Any, fg: tuple[int, int, int], bg: tuple[int, int, int], *, arabic: bool,
          outline: bool = False) -> Image.Image:
    label = text if arabic else text.upper()
    line = _render_line(label, font, fg, tracking=0.0 if arabic else 0.12)
    px, py = int(font.size * 0.9), int(font.size * 0.45)
    w, h = line.width + px * 2, line.height + py * 2
    img = Image.new("RGBA", (w, h), (*bg, 0))
    d = ImageDraw.Draw(img)
    if outline:
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=h // 2, fill=(*bg, 60), outline=(*bg, 255),
                            width=max(2, int(font.size * 0.08)))
    else:
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=h // 2, fill=(*bg, 235))
    img.alpha_composite(line, (px, py))
    return img


# --------------------------------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------------------------------


@dataclass
class _Row:
    height: int
    gap_after: float
    place: Callable[[int], None]


class _Builder:
    """Collects rows, then centres them vertically in the content region and lays out timing."""

    def __init__(self, art: _SceneArt, *, cx: int, content_w: float, rtl: bool, t0: float) -> None:
        self.art, self.cx, self.content_w, self.rtl = art, cx, content_w, rtl
        self.rows: list[_Row] = []
        self.t = t0

    def total_height(self) -> float:
        return sum(r.height for r in self.rows) + sum(r.gap_after for r in self.rows[:-1])

    def add(self, height: int, gap_after: float, place: Callable[[int], None]) -> None:
        self.rows.append(_Row(int(height), gap_after, place))

    def commit(self, region_top: float, region_bottom: float) -> None:
        y = region_top + max(0.0, (region_bottom - region_top - self.total_height()) / 2)
        for r in self.rows:
            r.place(int(y))
            y += r.height + r.gap_after

    # ---- shared row factories ----
    def sprite_row(self, img: Image.Image, kind: str, gap: float, *, delay: float = 0.12, dur: float = ENTER_DUR,
                   dist: float = 0.0, x: int | None = None) -> None:
        def place(y: int) -> None:
            xx = self.cx - img.width // 2 if x is None else x
            self.art.elements.append(_Element(img, xx, y, self.t, kind, dur, dist))
            self.t += delay
        self.add(img.height, gap, place)

    def words_row(self, line: str, font: Any, color: tuple[int, int, int], accent: tuple[int, int, int],
                  highlight: str, gap: float, *, stagger: float = 0.075, dist: float = 0.0, align: str = "center",
                  marker: tuple[int, int, int] | None = None, kind: str = "rise", x_left: int | None = None) -> None:
        """One headline line as individually animated words (kinetic typography)."""
        shaped = shape_for_pillow(line)
        toks = [tk for tk in shaped.split(" ") if tk]
        hl = shape_for_pillow(highlight).strip(_PUNCT) if highlight else ""
        space = font.getlength(" ")
        widths = [font.getlength(tk) for tk in toks]
        line_w = sum(widths) + space * max(0, len(toks) - 1)
        asc, desc = _line_metrics(font)
        h = asc + desc
        on_marker = _on_color(marker) if marker else color

        def place(y: int) -> None:
            if align == "left" and x_left is not None:
                x = float(x_left)
            elif align == "right" and x_left is not None:
                x = float(x_left) - line_w
            else:
                x = self.cx - line_w / 2
            order = list(range(len(toks)))
            if self.rtl:
                order.reverse()  # RTL reading order: the rightmost (first logical) word enters first
            starts = {i: self.t + n * stagger for n, i in enumerate(order)}
            for i, (tk, tw) in enumerate(zip(toks, widths)):
                core = tk.strip(_PUNCT)
                is_hl = bool(hl and core == hl)
                if is_hl and marker is not None:
                    padx, pady = int(font.size * 0.16), int(h * 0.04)
                    self.art.lives.append(_MarkerLive(int(x) - padx, y + pady, int(tw) + padx * 2, h - pady,
                                                      starts[i] - 0.05, marker, self.rtl))
                    col = on_marker
                else:
                    col = accent if is_hl else color
                spr = _text_sprite(tk, font, col)
                d = dist if kind != "slide" else (dist * (1 if (i % 2 == 0) != self.rtl else -1))
                self.art.elements.append(_Element(spr, int(round(x)), y, starts[i], kind, 0.5, d))
                x += tw + space
            self.t += stagger * len(toks) + 0.04
        self.add(h, gap, place)


def build_scene_art(
    scene: AnimatedScene,
    brand_assets: AnimatedBrandAssets,
    *,
    width: int,
    height: int,
    variant: int = 0,
    caption_safe: bool = False,
    chrome: bool = True,
    background: MotionBackground | None = None,
) -> _SceneArt:
    """Pre-render every sprite for one scene and lay them out as a vertically balanced composition.

    With ``chrome=True`` (standalone renders/tests) the logo badge and footer are part of the scene; the
    video renderer passes ``chrome=False`` and draws them once, persistently, for the whole video.
    """
    m = _metrics(width, height, caption_safe=caption_safe)
    W, H = width, height
    scene_text = " ".join([scene.headline, scene.subtext, scene.kicker, *scene.bullets, scene.cta])
    arabic = contains_arabic(scene_text)
    layout = scene.layout or "hook"
    chrome_items, region_top = _chrome_elements(brand_assets, W, H, m, arabic=arabic, include_logo=layout != "cta")
    region_bottom = m["bottom"]
    scale = 1.0
    art = _SceneArt(width=W, height=H)
    for _ in range(7):
        art = _SceneArt(width=W, height=H, duration=float(scene.duration_seconds or 5.0), rtl=arabic)
        builder = _layout_scene(art, scene, brand_assets, m, scale=scale, arabic=arabic, variant=variant)
        total = builder.total_height()
        if total <= region_bottom - region_top or scale < 0.55:
            break
        scale *= max(0.6, min(0.93, (region_bottom - region_top) / max(1.0, total)))
    builder.commit(region_top, region_bottom)
    if chrome:
        art.chrome = chrome_items
        art.background = background or MotionBackground(W, H, brand_assets, seed=7 + variant)
    return art


def _chrome_elements(brand_assets: AnimatedBrandAssets, W: int, H: int, m: dict[str, float], *, arabic: bool,
                     include_logo: bool) -> tuple[list[_Element], float]:
    vertical, wide = bool(m["vertical"]), bool(m["wide"])
    items: list[_Element] = []
    bh = int(H * (0.06 if vertical else 0.085))
    badge = _logo_badge(brand_assets, int(W * (0.42 if vertical else 0.26)), bh, arabic=arabic)
    bx = (W - badge.width) // 2 if not wide else int(W * 0.04)
    by = int(m["top"] - badge.height * 0.15)
    region_top = m["top"] + badge.height * 0.85 + H * 0.02 if (include_logo and not wide) else m["top"]
    if include_logo:
        items.append(_Element(badge, bx, by, 0.05, "fade", 0.45))
    foot_txt = strip_url_scheme(brand_assets.brand.website or "")
    if foot_txt and include_logo:
        ffont = load_weighted_font(int(m["head"] * 0.3), weight="semibold", arabic=False)
        foot = _render_line(foot_txt, ffont, brand_assets.muted_color)
        fy = int(H * (0.935 if vertical else 0.905)) - foot.height // 2
        items.append(_Element(foot, (W - foot.width) // 2, fy, 0.35, "fade", 0.5))
    return items, region_top


def _layout_scene(art: _SceneArt, scene: AnimatedScene, brand_assets: AnimatedBrandAssets, m: dict[str, float], *,
                  scale: float, arabic: bool, variant: int) -> _Builder:
    W, H = art.width, art.height
    mn = min(W, H)
    vertical = bool(m["vertical"])
    text_rgb, muted, accent = brand_assets.text_color, brand_assets.muted_color, brand_assets.accent
    hb = m["head"] * scale
    content_w = m["content_w"]
    cx = W // 2
    layout = scene.layout or "hook"
    b = _Builder(art, cx=cx, content_w=content_w, rtl=arabic, t0=0.15)
    kicker_font = load_weighted_font(int(hb * 0.34), weight="bold", arabic=arabic)
    body_font = load_weighted_font(int(hb * 0.48), weight="semibold", arabic=arabic)
    head_weight = "bold" if arabic else "display"

    def kicker_row(gap: float) -> None:
        if scene.kicker:
            b.sprite_row(_chip(scene.kicker, kicker_font, _on_color(accent), accent, arabic=arabic), "reveal", gap,
                         delay=0.2, dur=0.45)

    def headline_rows(text: str, size: float, gap_end: float, *, highlight: str = "", marker=None, kind="rise",
                      max_lines: int | None = None) -> Any:
        font, lines = _fit_headline(text, arabic=arabic, base=size, max_w=content_w,
                                    max_lines=max_lines or int(m["max_head_lines"]))
        for i, ln in enumerate(lines):
            b.words_row(ln, font, text_rgb, accent, highlight, (size * 0.08 if i < len(lines) - 1 else gap_end),
                        dist=font.size * 0.55 if kind != "slide" else W * 0.12, marker=marker, kind=kind)
        return font

    def bar_row(gap: float, width_px: float) -> None:
        bar_h = max(4, int(H * 0.0075 * max(0.7, scale)))

        def place(y: int) -> None:
            bw = int(width_px)
            art.lives.append(_BarLive(cx - bw // 2, y, bw, bar_h, b.t, accent, "center"))
            b.t += 0.15
        b.add(bar_h, gap, place)

    def sub_rows(text: str, gap_end: float, font: Any = None, color=None, max_lines: int = 3) -> None:
        font = font or body_font
        lines = balance_lines(text, font, content_w)[:max_lines]
        for i, ln in enumerate(lines):
            b.sprite_row(_render_line(ln, font, color or muted), "rise", hb * 0.1 if i < len(lines) - 1 else gap_end,
                         delay=0.1, dist=hb * 0.35)

    def tags_row(items: list[str], gap: float) -> None:
        """Inline outlined pills ("External Audit · Zakat · ...") popping in one after another."""
        f = load_weighted_font(int(hb * 0.42), weight="bold", arabic=arabic)
        chips = [_chip(it, f, text_rgb, accent, arabic=arabic, outline=True) for it in items]
        gapx = int(hb * 0.22)
        rows: list[list[Image.Image]] = [[]]
        for c in chips:
            cur_w = sum(x.width for x in rows[-1]) + gapx * len(rows[-1])
            if rows[-1] and cur_w + c.width > content_w:
                rows.append([])
            rows[-1].append(c)
        for ri, row in enumerate(rows):
            row_w = sum(x.width for x in row) + gapx * (len(row) - 1)
            rh = max(x.height for x in row)

            def place(y: int, row=row, row_w=row_w) -> None:
                x = cx - row_w // 2
                seq = list(row) if not arabic else list(reversed(row))
                for c in seq:
                    art.elements.append(_Element(c, x, y, b.t, "pop", 0.45))
                    b.t += 0.14
                    x += c.width + gapx
            b.add(rh, gap if ri == len(rows) - 1 else hb * 0.18, place)

    if layout == "cta":
        hero = _logo_badge(brand_assets, int(W * (0.62 if vertical else 0.42)), int(H * (0.12 if vertical else 0.19)),
                           arabic=arabic)
        b.sprite_row(hero, "pop", H * 0.05, delay=0.3, dur=0.6)
        headline_rows(scene.headline, hb * 0.92, H * 0.045, highlight=scene.highlight)
        if scene.cta:
            btn_font = load_weighted_font(int(hb * 0.5), weight="bold", arabic=contains_arabic(scene.cta))
            label = _render_line(scene.cta, btn_font, _on_color(accent))
            bw, bh = label.width + int(btn_font.size * 2.2), label.height + int(btn_font.size * 1.1)
            btn, pad = _rounded_box(bw, bh, radius=bh // 2, fill=(*accent, 255), shadow=True)
            btn.alpha_composite(label, (pad + (bw - label.width) // 2, pad + (bh - label.height) // 2))
            mask = Image.new("L", (bw, bh), 0)
            ImageDraw.Draw(mask).rounded_rectangle([0, 0, bw - 1, bh - 1], radius=bh // 2, fill=255)

            def place_btn(y: int) -> None:
                x = cx - btn.width // 2
                halo = _soft_circle(int(bw * 1.3), accent, 120)
                art.lives.append(_PulseLive(halo, cx, y + btn.height // 2, b.t + 0.3))
                art.elements.append(_Element(btn, x, y, b.t, "pop", 0.55))
                art.lives.append(_ShineLive(mask, x + pad, y + pad, b.t + 0.9))
                b.t += 0.3
            b.add(btn.height, 0, place_btn)
        return b

    if layout == "statement":
        if scene.kicker:
            kf = load_weighted_font(int(hb * 0.32), weight="bold", arabic=arabic)
            b.sprite_row(_render_line(scene.kicker if arabic else scene.kicker.upper(), kf, accent,
                                      tracking=0.0 if arabic else 0.2), "fade", H * 0.03, delay=0.15)
        font, lines = _fit_headline(scene.headline, arabic=arabic, base=hb * 1.25, max_w=content_w,
                                    max_lines=int(m["max_head_lines"]))
        if len(lines) == 1 and len(scene.headline.split()) >= 3:
            # Break into two lines for a punchier, alternating slide-in.
            words = scene.headline.split()
            k = math.ceil(len(words) / 2)
            lines = [" ".join(words[:k]), " ".join(words[k:])]
        for i, ln in enumerate(lines):
            b.words_row(ln, font, text_rgb, accent, scene.highlight, hb * 0.12 if i < len(lines) - 1 else H * 0.04,
                        stagger=0.11, dist=W * 0.09 * (1 if i % 2 == 0 else -1), marker=accent, kind="slide")
        if scene.subtext:
            sub_rows(scene.subtext, 0, max_lines=2)
        return b

    if layout == "spotlight":
        num = scene.number or f"{variant + 1:02d}"
        wm_font = load_weighted_font(int(mn * 0.5), weight=head_weight, arabic=False)
        wm = _render_line(num, wm_font, mix_rgb(accent, (255, 255, 255), 0.2))
        wm = _with_alpha(wm, 0.13)
        bd = int(hb * 1.35)
        badge = Image.new("RGBA", (bd, bd), (*accent, 0))
        ss = 3
        big = Image.new("RGBA", (bd * ss, bd * ss), (*accent, 0))
        ImageDraw.Draw(big).ellipse([0, 0, bd * ss - 1, bd * ss - 1], fill=(*accent, 255))
        badge.alpha_composite(big.resize((bd, bd), Image.Resampling.LANCZOS))
        nf = load_weighted_font(int(bd * 0.42), weight="bold", arabic=False)
        nl = _render_line(num, nf, _on_color(accent))
        badge.alpha_composite(nl, ((bd - nl.width) // 2, (bd - nl.height) // 2 - int(bd * 0.02)))
        ring_d = int(bd * 1.45)

        def place_badge(y: int) -> None:
            cyy = y + ring_d // 2
            art.lives.append(_DriftLive(wm, cx - wm.width // 2, int(cyy - wm.height * 0.38), 0.05,
                                        -W * 0.07 if not arabic else W * 0.07, art.duration))
            art.lives.append(_RingLive(cx, cyy, ring_d, max(2, int(mn * 0.004)), b.t + 0.1, 0.9, accent,
                                       mix_rgb(accent, (255, 255, 255), 0.4), frac=1.0, under=False))
            art.elements.append(_Element(badge, cx - bd // 2, cyy - bd // 2, b.t, "pop", 0.5))
            b.t += 0.35
        b.add(ring_d, H * 0.035, place_badge)
        headline_rows(scene.headline, hb * 1.08, H * 0.025)
        bar_row(H * 0.035, min(content_w * 0.22, hb * 2.2))
        if scene.subtext:
            sub_rows(scene.subtext, 0)
        return b

    if layout == "stat":
        kicker_row(H * 0.03)
        ring_d = int(min(mn * 0.36, hb * 4.2))
        stat_font = load_weighted_font(int(ring_d * 0.3), weight=head_weight, arabic=arabic)
        if contains_arabic(scene.headline) or not re.search(r"\d", scene.headline or ""):
            headline_rows(scene.headline, hb, H * 0.03)
        else:
            def place_stat(y: int) -> None:
                cyy = y + ring_d // 2
                art.lives.append(_RingLive(cx, cyy, ring_d, max(4, int(ring_d * 0.035)), b.t, 1.4, accent,
                                           mix_rgb(text_rgb, accent, 0.5), frac=0.78))
                fh = sum(_line_metrics(stat_font))
                art.lives.append(_CounterLive(cx, cyy - fh // 2, stat_font, scene.headline, text_rgb, b.t + 0.1, 1.4))
                b.t += 0.5
            b.add(ring_d, H * 0.035, place_stat)
        if scene.subtext:
            f, lines = _fit_headline(scene.subtext, arabic=arabic, base=hb * 0.62, max_w=content_w, max_lines=2)
            for i, ln in enumerate(lines):
                b.words_row(ln, f, text_rgb, accent, "", hb * 0.08 if i < len(lines) - 1 else 0, stagger=0.06,
                            dist=f.size * 0.5)
        return b

    if layout == "pillars" and scene.bullets:
        kicker_row(H * 0.028)
        headline_rows(scene.headline, hb * 0.86, H * 0.05, highlight=scene.highlight)
        items = list(scene.bullets[:4])
        n = len(items)
        card_font = load_weighted_font(int(hb * (0.44 if not vertical else 0.48)), weight="bold", arabic=arabic)
        horizontal = not vertical and n <= 4
        gapx = int(W * 0.025)
        card_w = int((content_w - gapx * (n - 1)) / n) if horizontal else int(content_w * 0.82)
        cards: list[Image.Image] = []
        dot_d = int(hb * 0.32)
        all_imgs = [[_render_line(ln, card_font, text_rgb) for ln in balance_lines(it, card_font, card_w * 0.8)[:3]]
                    for it in items]
        th_max = max(sum(im.height for im in imgs) for imgs in all_imgs)
        for idx, imgs in enumerate(all_imgs):
            th = sum(im.height for im in imgs)
            # Equal card heights keep the row (and the timeline through it) tidy.
            ch = int(th_max + dot_d + hb * 0.95) if horizontal else int(max(th_max, dot_d) + hb * 0.6)
            card, pad = _rounded_box(card_w, ch, radius=int(min(card_w, ch) * 0.14),
                                     fill=(*mix_rgb(brand_assets.bg_top, (255, 255, 255), 0.1), 205),
                                     outline=(*accent, 200), outline_w=max(2, int(mn * 0.0025)))
            dot = _soft_circle(dot_d * 2, accent, 255, 0.35)
            dot = dot.resize((dot_d, dot_d), Image.Resampling.LANCZOS)
            if horizontal:
                card.alpha_composite(dot, (pad + (card_w - dot_d) // 2, pad + int(hb * 0.35)))
                yy = pad + int(hb * 0.35) + dot_d + int(hb * 0.2) + (th_max - th) // 2
                for im in imgs:
                    card.alpha_composite(im, (pad + (card_w - im.width) // 2, yy))
                    yy += im.height
            else:
                dx = pad + int(hb * 0.35)
                card.alpha_composite(dot, (dx if not arabic else pad + card_w - dx + pad - dot_d,
                                           pad + (ch - dot_d) // 2))
                yy = pad + (ch - th) // 2
                for im in imgs:
                    tx = pad + dx + dot_d + int(hb * 0.3) - pad if not arabic else pad + card_w - dx - dot_d - int(
                        hb * 0.3) - im.width
                    card.alpha_composite(im, (tx, yy))
                    yy += im.height
            cards.append(card)
        if horizontal:
            ch_max = max(c.height for c in cards)

            def place_cards(y: int) -> None:
                x0 = cx - int(content_w / 2) - (cards[0].width - card_w) // 2
                centers = []
                order = range(n) if not arabic else reversed(range(n))
                xs = {}
                x = x0
                for i in range(n):
                    xs[i] = x
                    x += card_w + gapx
                for k, i in enumerate(order):
                    art.elements.append(_Element(cards[i], xs[i], y + (ch_max - cards[i].height) // 2,
                                                 b.t + 0.18 * k, "pop", 0.5))
                for i in range(n):
                    centers.append((xs[i] + cards[i].width // 2, y + ch_max // 2))
                art.lives.append(_TimelineLive(centers[0], centers[-1], b.t + 0.1, accent, max(3, int(mn * 0.004))))
                b.t += 0.18 * n + 0.1
            b.add(ch_max, 0, place_cards)
        else:
            for i, card in enumerate(cards):
                def place_card(y: int, card=card, i=i) -> None:
                    art.elements.append(_Element(card, cx - card.width // 2, y, b.t, "slide", 0.5,
                                                 W * 0.08 * (1 if arabic else -1)))
                    b.t += 0.16
                b.add(card.height, hb * 0.12 if i < n - 1 else 0, place_card)
        return b

    if layout == "benefits" and scene.bullets:
        kicker_row(H * 0.028)
        headline_rows(scene.headline, hb * 0.92, H * 0.022, highlight=scene.highlight)
        bar_row(H * 0.04, min(content_w * 0.22, hb * 2.2))
        icon_d = int(body_font.size * 1.15)
        rows: list[Image.Image] = []
        for it in scene.bullets:
            blines = balance_lines(it, body_font, content_w - icon_d * 1.6)
            line_imgs = [_render_line(bl, body_font, text_rgb) for bl in blines[:2]]
            tw_ = max(li.width for li in line_imgs)
            th_ = sum(li.height for li in line_imgs)
            row = Image.new("RGBA", (int(tw_), max(th_, icon_d)), (*text_rgb, 0))
            yy = (row.height - th_) // 2
            for li in line_imgs:
                row.alpha_composite(li, (row.width - li.width if arabic else 0, yy))
                yy += li.height
            rows.append(row)
        block_w = max(r.width for r in rows) + int(icon_d * 1.5)
        glow_boxes: list[tuple[int, int, int, int]] = []
        for i, row in enumerate(rows):
            def place_row(y: int, row=row, i=i) -> None:
                bx0 = cx - block_w // 2
                icon_x = bx0 + block_w - icon_d if arabic else bx0
                text_x = bx0 + block_w - int(icon_d * 1.5) - row.width if arabic else bx0 + int(icon_d * 1.5)
                iy = y + (row.height - icon_d) // 2
                art.lives.append(_CheckLive(icon_x, iy, icon_d, b.t, accent, _on_color(accent)))
                art.elements.append(_Element(row, text_x, y, b.t + 0.12, "slide", 0.5,
                                             W * 0.05 * (1 if arabic else -1)))
                padg = int(icon_d * 0.35)
                glow_boxes.append((bx0 - padg, y - padg // 2, bx0 + block_w + padg, y + row.height + padg // 2))
                b.t += 0.3
                if i == len(rows) - 1:
                    art.lives.append(_RowGlowLive(glow_boxes, b.t + 0.5, mix_rgb(accent, (255, 255, 255), 0.3)))
            b.add(row.height, H * 0.03 if i < len(rows) - 1 else 0, place_row)
        return b

    # ---- hook (default) ----
    kicker_row(H * 0.028)
    headline_rows(scene.headline, hb, H * 0.022, highlight=scene.highlight)
    bar_row(H * 0.035, min(content_w * 0.26, hb * 2.4))
    sub = scene.subtext or ""
    if sub:
        items = [s.strip() for s in re.split(r"\s*[·•|]\s*", sub) if s.strip()]
        if len(items) >= 2:
            tags_row(items, 0)
        else:
            sub_rows(sub, 0)
    return b


def render_scene_image(
    scene: AnimatedScene,
    brand_assets: AnimatedBrandAssets,
    *,
    width: int,
    height: int,
    dest_path: Path,
) -> Path:
    """Render the settled (fully revealed) frame of one scene to a PNG (thumbnails / previews)."""
    art = build_scene_art(scene, brand_assets, width=width, height=height, variant=max(0, scene.index - 1))
    frame = art.render(max(2.6, scene.duration_seconds * 0.6))
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    frame.save(dest_path, format="PNG", optimize=True)
    return dest_path


# --------------------------------------------------------------------------------------------------
# Timeline (transitions, wipes, persistent chrome, progress bar)
# --------------------------------------------------------------------------------------------------


def _wipe_polygon(lead: float, width: int, height: int, skew: float) -> list[tuple[float, float]]:
    """Panel covering everything left of a diagonal edge whose top sits at x=lead."""
    return [(-skew - 2, 0), (lead, 0), (lead - skew, height), (-skew - 2, height)]


def _apply_wipe(frame: Image.Image, t: float, boundary: float, accent: tuple[int, int, int],
                dark: tuple[int, int, int]) -> None:
    dt = t - boundary
    if abs(dt) > WIPE_HALF + 0.12:
        return
    W, H = frame.size
    skew = W * 0.28
    span = W + skew * 2
    d = ImageDraw.Draw(frame)
    lag = 0.07
    run = WIPE_HALF - lag
    if dt < 0:  # covering: accent panel leads, dark panel follows; both fully cover at the cut
        p_acc = _ease_in_out((dt + WIPE_HALF) / run)
        p_dark = _ease_in_out((dt + run) / run)
        if p_acc > 0:
            d.polygon(_wipe_polygon(-skew + span * p_acc, W, H, skew), fill=accent)
        if p_dark > 0:
            d.polygon(_wipe_polygon(-skew + span * p_dark, W, H, skew), fill=dark)
    else:  # uncovering: dark panel exits first, the accent strip trails it, revealing the next scene
        p_dark = _ease_in_out(dt / run)
        p_acc = _ease_in_out((dt - lag) / run)
        far = W + skew * 2 + 2
        tail_dark = -skew + span * p_dark
        tail_acc = -skew + span * p_acc
        if p_acc < 1:
            d.polygon([(tail_acc, 0), (far, 0), (far, H), (tail_acc - skew, H)], fill=accent)
        if p_dark < 1:
            d.polygon([(tail_dark, 0), (far, 0), (far, H), (tail_dark - skew, H)], fill=dark)


def _transition_in(kind: str, lt: float, W: int, H: int, rtl: bool) -> tuple[float, float, float, float]:
    """(scale, dx, dy, opacity) for a scene's content entering."""
    p = _clamp01(lt / TRANS_IN)
    if p >= 1:
        return 1.0, 0.0, 0.0, 1.0
    e = _ease_out_cubic(p)
    op = min(1.0, p * 1.8)
    sign = -1 if rtl else 1
    if kind == "slide":
        return 1.0, sign * W * 0.28 * (1 - e), 0.0, op
    if kind == "zoom":
        return 0.84 + 0.16 * e, 0.0, 0.0, op
    if kind == "rise":
        return 1.0, 0.0, H * 0.09 * (1 - e), op
    if kind == "wipe":
        return 1.0, 0.0, 0.0, 1.0
    return 1.0, 0.0, 0.0, p


def _transition_out(kind: str, rem: float, W: int, H: int, rtl: bool) -> tuple[float, float, float, float]:
    """(scale, dx, dy, opacity) for a scene's content leaving (``rem`` = seconds until the cut)."""
    p = 1 - _clamp01(rem / TRANS_OUT)
    if p <= 0 or kind == "wipe":
        return 1.0, 0.0, 0.0, 1.0
    e = _ease_in_cubic(p)
    op = 1 - _ease_in_out(p)
    sign = -1 if rtl else 1
    if kind == "slide":
        return 1.0, -sign * W * 0.28 * e, 0.0, op
    if kind == "zoom":
        return 1.0 + 0.22 * e, 0.0, 0.0, op
    if kind == "rise":
        return 1.0, 0.0, -H * 0.09 * e, op
    return 1.0, 0.0, 0.0, op


def _render_workers() -> int:
    """Frame-render threads (Pillow/numpy release the GIL for the heavy ops). Bounded like FFmpeg."""
    raw = os.getenv("ANIMATED_RENDER_THREADS", "").strip()
    try:
        n = int(raw) if raw else min(4, max(1, (os.cpu_count() or 2) - 2))
    except ValueError:
        n = 2
    return max(1, min(8, n))


class _Timeline:
    """Everything needed to render frame ``i`` of a plan; ``frame(i)`` is safe to call from threads."""

    def __init__(self, plan: AnimatedScenePlan, brand_assets: AnimatedBrandAssets, width: int, height: int,
                 *, caption_safe: bool) -> None:
        self.plan, self.W, self.H = plan, width, height
        self.bg = MotionBackground(width, height, brand_assets)
        self.arts = [build_scene_art(sc, brand_assets, width=width, height=height, variant=i,
                                     caption_safe=caption_safe, chrome=False)
                     for i, sc in enumerate(plan.scenes)]
        m = _metrics(width, height, caption_safe=caption_safe)
        self.rtl = plan.language == "ar"
        self.chrome_items, _ = _chrome_elements(brand_assets, width, height, m, arabic=self.rtl, include_logo=True)
        self.chrome_alpha = [[_with_alpha(el.img, k / 16) for k in range(17)] for el in self.chrome_items]
        self.starts: list[float] = []
        acc = 0.0
        for sc in plan.scenes:
            self.starts.append(acc)
            acc += float(sc.duration_seconds)
        self.total_frames = max(1, int(round(max(acc, 0.04) * FPS)))
        self.accent = brand_assets.accent
        self.dark = scale_rgb(brand_assets.bg_bottom, 0.8)
        self.bar_h = max(4, int(height * 0.006))
        self.is_cta = [sc.layout == "cta" for sc in plan.scenes]

    def scene_at(self, i: int) -> int:
        t = i / FPS
        si = 0
        for k, st in enumerate(self.starts):
            if t >= st:
                si = k
        return si

    def frame(self, i: int) -> Image.Image:
        plan, W, H, n = self.plan, self.W, self.H, len(self.plan.scenes)
        t = i / FPS
        si = self.scene_at(i)
        local = t - self.starts[si]
        dur = float(plan.scenes[si].duration_seconds)
        art = self.arts[si]
        frame = self.bg.render(t, base_step=2.0 / FPS)

        kind_in = plan.scenes[si].transition if si > 0 else "fade"
        s1, dx1, dy1, o1 = _transition_in(kind_in, local, W, H, self.rtl)
        if si + 1 < n:
            s2, dx2, dy2, o2 = _transition_out(plan.scenes[si + 1].transition, dur - local, W, H, self.rtl)
        else:
            s2, dx2, dy2, o2 = 1.0, 0.0, 0.0, 1.0
        # Gentle continuous float upward while the content is held (on top of the slow push-in).
        drift = -H * 0.006 * _ease_in_out(local / max(0.5, dur))
        art.draw_content(frame, local, scale=s1 * s2, dx=dx1 + dx2, dy=dy1 + dy2 + drift, opacity=o1 * o2,
                         hold=art.hold_scale(local))

        # Persistent chrome: one logo badge + footer, hidden while a CTA end card (hero logo) is on screen.
        if self.is_cta[si]:
            chrome_a = 1.0 - _clamp01(local / 0.3)
        elif si + 1 < n and self.is_cta[si + 1]:
            chrome_a = _clamp01((dur - local) / 0.3)
        else:
            chrome_a = 1.0
        if si == 0 and not self.is_cta[0]:
            chrome_a *= _ease_out_cubic((t - 0.05) / 0.5)
        k = int(round(chrome_a * 16))
        if k > 0:
            for el, variants in zip(self.chrome_items, self.chrome_alpha):
                img = variants[k]
                frame.paste(img, (el.x, el.y), img)

        if si + 1 < n and plan.scenes[si + 1].transition == "wipe" and self.starts[si + 1] - t <= WIPE_HALF + 0.1:
            _apply_wipe(frame, t, self.starts[si + 1], self.accent, self.dark)
        if si > 0 and plan.scenes[si].transition == "wipe" and local <= WIPE_HALF + 0.1:
            _apply_wipe(frame, t, self.starts[si], self.accent, self.dark)
        # Thin progress bar along the bottom edge (continuous motion cue, like a story/reel).
        pw = int(W * (i + 1) / self.total_frames)
        if pw > 0:
            ImageDraw.Draw(frame).rectangle([0, H - self.bar_h, pw, H], fill=self.accent)
        return frame


def iter_video_frames(plan: AnimatedScenePlan, brand_assets: AnimatedBrandAssets, width: int, height: int,
                      *, caption_safe: bool = False, workers: int = 1, as_bytes: bool = False):
    """Yield (frame_index, total_frames, PIL frame) for the whole plan, in order.

    With ``workers`` > 1 frames are rendered ahead on a small thread pool; ``as_bytes`` yields raw RGB
    bytes (converted on the worker threads) instead of PIL images.
    """
    tl = _Timeline(plan, brand_assets, width, height, caption_safe=caption_safe)
    total = tl.total_frames

    def _make(i: int) -> Any:
        fr = tl.frame(i)
        return fr.tobytes() if as_bytes else fr

    def _release_behind(i: int) -> None:
        si = tl.scene_at(i)
        if si >= 2:
            tl.arts[si - 2].release()

    if workers <= 1:
        for i in range(total):
            if i % FPS == 0:
                _release_behind(i)
            yield i, total, _make(i)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="anim-frame") as pool:
        pending: deque = deque()
        nxt = 0
        try:
            for i in range(total):
                while nxt < total and len(pending) < workers * 2:
                    pending.append(pool.submit(_make, nxt))
                    nxt += 1
                frame = pending.popleft().result()
                if i % FPS == 0:
                    _release_behind(i)
                yield i, total, frame
        finally:
            for fut in pending:
                fut.cancel()


# --------------------------------------------------------------------------------------------------
# FFmpeg
# --------------------------------------------------------------------------------------------------


def build_animated_ffmpeg_command(
    *,
    ffmpeg_exe: str,
    scene_paths: list[tuple[Path, float]],
    output_path: Path,
    width: int,
    height: int,
    fps: int = 25,
) -> list[str]:
    """Still-image slideshow command (used by the OpenAI-video fallback) with crossfades.

    The push-in runs linearly across the *whole* scene (the old ``min(zoom+0.0008,1.06)`` saturated
    after ~3 s and then froze), and zoompan works on a 2x supersampled input so its integer crop
    offsets move in half-pixel output steps instead of visibly jittering.
    """
    cmd: list[str] = [ffmpeg_exe, "-y"]
    for path, _dur in scene_paths:
        cmd.extend(["-i", str(path)])

    filter_parts: list[str] = []
    xfade_dur = 0.35
    n_scenes = len(scene_paths)
    for idx, (_path, dur) in enumerate(scene_paths):
        extra = xfade_dur if (n_scenes > 1 and idx < n_scenes - 1) else 0.0
        frames = max(25, int(round((dur + extra) * fps)))
        filter_parts.append(
            f"[{idx}:v]scale={width * 2}:{height * 2}:flags=bicubic,setsar=1,"
            f"zoompan=z='1+0.05*on/{frames}':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"s={width}x{height}:fps={fps},"
            f"settb=AVTB,fps={fps}[v{idx}]"
        )

    if n_scenes == 1:
        filter_parts.append("[v0]null[vout]")
    else:
        prev = "v0"
        cum_dur = 0.0
        for idx in range(1, n_scenes):
            cum_dur += scene_paths[idx - 1][1]
            out_label = "vout" if idx == n_scenes - 1 else f"xf{idx}"
            filter_parts.append(
                f"[{prev}][v{idx}]xfade=transition=fade:duration={xfade_dur:.2f}:offset={cum_dur:.2f}[{out_label}]"
            )
            prev = out_label
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            _ffmpeg_preset(),
            "-threads",
            str(_ffmpeg_threads()),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return cmd


def build_frame_pipe_command(*, ffmpeg_exe: str, output_path: Path, width: int, height: int, fps: int = FPS) -> list[str]:
    """FFmpeg command that encodes raw RGB frames streamed on stdin."""
    return [
        ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
        "-an",
        "-c:v", "libx264",
        "-preset", _ffmpeg_preset(),
        "-crf", "19",
        "-threads", str(_ffmpeg_threads()),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_path),
    ]


def _stop(proc: Any) -> None:
    try:
        stdin = getattr(proc, "stdin", None)
        if stdin is not None:
            stdin.close()
    except OSError:
        pass
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def render_animated_video(
    *,
    company: dict | None,
    plan: AnimatedScenePlan,
    output_path: Path,
    work_dir: Path,
    cancel_check: Callable[[], bool] | None = None,
    caption_safe: bool = False,
) -> AnimatedRenderResult:
    """Render the scene plan frame-by-frame and encode it into a validated MP4 via local FFmpeg.

    ``caption_safe`` keeps all scene content above the band where bottom captions are burned in later.
    """
    ff, _ = check_ffmpeg_available()
    width, height = ASPECT_DIMENSIONS[plan.aspect_ratio]
    brand_assets = resolve_animated_brand(company, theme=plan.visual_theme)

    work_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_name(f"{output_path.stem}.anim.tmp{output_path.suffix}")

    if cancel_check and cancel_check():
        raise AnimatedCancelledError("Animated rendering cancelled before FFmpeg.")

    cmd = build_frame_pipe_command(ffmpeg_exe=ff, output_path=tmp_output, width=width, height=height)
    sem = _get_semaphore()
    timeout_s = _ffmpeg_timeout_seconds()
    if not sem.acquire(timeout=timeout_s):
        raise AnimatedRenderError("Timed out waiting for FFmpeg rendering slot.")
    try:
        with tempfile.TemporaryFile() as stderr_file:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr_file)
            deadline = time.monotonic() + timeout_s
            stdin = getattr(proc, "stdin", None)
            try:
                for idx, _total, frame in iter_video_frames(plan, brand_assets, width, height,
                                                             caption_safe=caption_safe, workers=_render_workers(),
                                                             as_bytes=True):
                    if idx % FPS == 0:
                        if cancel_check and cancel_check():
                            _stop(proc)
                            raise AnimatedCancelledError("Animated rendering cancelled during FFmpeg.")
                        if time.monotonic() > deadline:
                            _stop(proc)
                            raise AnimatedRenderError(f"Animated FFmpeg timed out after {timeout_s}s.")
                        if stdin is None and proc.poll() is not None:
                            break
                    if stdin is not None:
                        try:
                            stdin.write(frame)
                        except (BrokenPipeError, OSError):
                            break  # encoder died; its exit code + stderr are reported below
            finally:
                if stdin is not None:
                    try:
                        stdin.close()
                    except OSError:
                        pass
            while proc.poll() is None:
                if cancel_check and cancel_check():
                    _stop(proc)
                    raise AnimatedCancelledError("Animated rendering cancelled during FFmpeg.")
                if time.monotonic() > deadline:
                    _stop(proc)
                    raise AnimatedRenderError(f"Animated FFmpeg timed out after {timeout_s}s.")
                time.sleep(0.05)
            stderr_file.seek(0)
            stderr_bytes = stderr_file.read()
        if proc.returncode != 0:
            err_msg = (stderr_bytes or b"").decode("utf-8", errors="replace")[-400:]
            raise AnimatedRenderError(f"Animated FFmpeg failed ({proc.returncode}): {err_msg}")

        probe = probe_media_file(tmp_output, expect_audio=False)
        tmp_output.replace(output_path)
        return AnimatedRenderResult(output_path=output_path, probe=probe, scene_count=len(plan.scenes))
    finally:
        sem.release()
        for stale in work_dir.glob("scene_*.png"):
            try:
                stale.unlink()
            except OSError:
                pass
        if tmp_output.exists():
            try:
                tmp_output.unlink()
            except OSError:
                pass


__all__ = [
    "AnimatedCancelledError",
    "AnimatedRenderError",
    "AnimatedRenderResult",
    "MotionBackground",
    "build_animated_ffmpeg_command",
    "build_frame_pipe_command",
    "build_scene_art",
    "iter_video_frames",
    "render_animated_video",
    "render_scene_image",
    "strip_bidi_controls",
]
