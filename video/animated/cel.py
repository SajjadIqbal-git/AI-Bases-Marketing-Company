"""Cel-shaded drawing helpers for the cartoon character mode (pure Pillow + numpy).

Shapes are described in *design units* with cubic/quadratic Bezier paths and painted on a supersampled
canvas, then reduced with LANCZOS for clean anti-aliased edges. A :class:`Part` keeps the colour plane and
the silhouette mask apart, so cel shadows can be clipped to the silhouette (multiplied, so patterns such as
the red-and-white shemagh check stay visible in shadow), and the dark outer contour is derived from the
silhouette by a soft dilation: every sprite gets a consistent anime-style line weight.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

Pt = tuple[float, float]
RGB = tuple[int, int, int]


# --------------------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------------------


def bez(p0: Pt, p1: Pt, p2: Pt, p3: Pt, n: int = 18) -> list[Pt]:
    """Cubic Bezier sampled into ``n`` points (start point excluded, end point included)."""
    out = []
    for i in range(1, n + 1):
        t = i / n
        u = 1 - t
        out.append((u * u * u * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t * t * t * p3[0],
                    u * u * u * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t * t * t * p3[1]))
    return out


def qbez(p0: Pt, p1: Pt, p2: Pt, n: int = 14) -> list[Pt]:
    out = []
    for i in range(1, n + 1):
        t = i / n
        u = 1 - t
        out.append((u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0], u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]))
    return out


def path(start: Pt, *segs: Sequence[Pt], n: int = 18) -> list[Pt]:
    """Polyline from Bezier segments: ``(end,)`` line, ``(ctrl, end)`` quadratic, ``(c1, c2, end)`` cubic."""
    pts: list[Pt] = [start]
    cur = start
    for seg in segs:
        if len(seg) == 1:
            pts.append(seg[0])
        elif len(seg) == 2:
            pts += qbez(cur, seg[0], seg[1], n)
        else:
            pts += bez(cur, seg[0], seg[1], seg[2], n)
        cur = pts[-1]
    return pts


def mirror_x(pts: Iterable[Pt], cx: float = 0.0) -> list[Pt]:
    return [(2 * cx - x, y) for x, y in pts]


def symmetric(half: Sequence[Pt], cx: float = 0.0) -> list[Pt]:
    """Closed outline from its right half (top -> bottom); the left half is mirrored and reversed."""
    return list(half) + mirror_x(reversed(half), cx)


def ellipse_pts(cx: float, cy: float, rx: float, ry: float, n: int = 48, rot_deg: float = 0.0) -> list[Pt]:
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    out = []
    for i in range(n):
        a = 2 * math.pi * i / n
        x, y = rx * math.cos(a), ry * math.sin(a)
        out.append((cx + x * c - y * s, cy + x * s + y * c))
    return out


def capsule_pts(x0: float, y0: float, x1: float, y1: float, r0: float, r1: float | None = None, n: int = 14) -> list[Pt]:
    """Tapered capsule (stadium) from (x0,y0) radius r0 to (x1,y1) radius r1."""
    r1 = r0 if r1 is None else r1
    ang = math.atan2(y1 - y0, x1 - x0)
    nx, ny = -math.sin(ang), math.cos(ang)
    pts: list[Pt] = []
    for i in range(n + 1):  # cap around the end point
        a = ang - math.pi / 2 + math.pi * i / n
        pts.append((x1 + r1 * math.cos(a), y1 + r1 * math.sin(a)))
    for i in range(n + 1):  # cap around the start point
        a = ang + math.pi / 2 + math.pi * i / n
        pts.append((x0 + r0 * math.cos(a), y0 + r0 * math.sin(a)))
    del nx, ny
    return pts


# --------------------------------------------------------------------------------------------------
# Part: colour plane + silhouette, finished with an outer contour
# --------------------------------------------------------------------------------------------------


def _dilate(mask: Image.Image, px: float) -> Image.Image:
    """Soft round dilation by ~px pixels (Gaussian blur + steep threshold, anti-aliased)."""
    if px <= 0.5:
        return mask
    blurred = mask.filter(ImageFilter.GaussianBlur(radius=max(0.6, px * 0.5)))
    lut = [max(0, min(255, int((v - 2) * 40))) for v in range(256)]
    return ImageChops.lighter(blurred.point(lut), mask)


class Part:
    """Supersampled drawing surface for one sprite, addressed in design units.

    ``bbox`` = (x0, y0, x1, y1) in units; ``k`` = output pixels per unit; ``ss`` = supersampling factor.
    """

    def __init__(self, bbox: tuple[float, float, float, float], k: float, *, ss: int = 3, base: RGB = (255, 255, 255)):
        self.x0, self.y0, self.x1, self.y1 = bbox
        self.k_out = k
        self.ss = ss
        self.k = k * ss
        self.size = (max(2, int(math.ceil((self.x1 - self.x0) * self.k))), max(2, int(math.ceil((self.y1 - self.y0) * self.k))))
        self.color = Image.new("RGB", self.size, base)
        self.alpha = Image.new("L", self.size, 0)
        self.dc = ImageDraw.Draw(self.color)
        self.da = ImageDraw.Draw(self.alpha)

    # -- coordinate helpers
    def T(self, pts: Iterable[Pt]) -> list[Pt]:
        k, x0, y0 = self.k, self.x0, self.y0
        return [((x - x0) * k, (y - y0) * k) for x, y in pts]

    def mask(self, pts: Sequence[Pt]) -> Image.Image:
        m = Image.new("L", self.size, 0)
        ImageDraw.Draw(m).polygon(self.T(pts), fill=255)
        return m

    # -- painting
    def shape(self, pts: Sequence[Pt], fill: RGB, *, add: bool = True, clip: Image.Image | None = None,
              stroke: RGB | None = None, stroke_w: float = 0.0) -> Image.Image:
        """Fill a polygon; ``add`` grows the silhouette, ``clip`` limits the paint to a mask.
        Returns the (clipped) mask that was painted."""
        m = self.mask(pts)
        if clip is not None:
            m = ImageChops.multiply(m, clip)
        self.color.paste(fill, (0, 0, *self.size), m)
        if add:
            self.alpha.paste(255, (0, 0, *self.size), m)
        if stroke is not None and stroke_w > 0:
            self.line(list(pts) + [pts[0]], stroke, stroke_w, clip=clip)
        return m

    def pattern(self, pts: Sequence[Pt], tile: Image.Image, *, add: bool = True, clip: Image.Image | None = None) -> Image.Image:
        m = self.mask(pts)
        if clip is not None:
            m = ImageChops.multiply(m, clip)
        tw, th = tile.size
        reps = Image.new("RGB", self.size)
        for yy in range(0, self.size[1], th):
            for xx in range(0, self.size[0], tw):
                reps.paste(tile, (xx, yy))
        self.color.paste(reps, (0, 0), m)
        if add:
            self.alpha.paste(255, (0, 0, *self.size), m)
        return m

    def shade(self, pts: Sequence[Pt], tint: RGB, *, clip: Image.Image | None = None, soften: float = 0.0) -> None:
        """Multiply-tint a region (cel shadow), clipped to the silhouette (or ``clip``)."""
        m = ImageChops.multiply(self.mask(pts), self.alpha if clip is None else clip)
        if soften > 0:
            m = m.filter(ImageFilter.GaussianBlur(soften * self.k))
            m = ImageChops.multiply(m, self.alpha if clip is None else clip)
        tinted = ImageChops.multiply(self.color, Image.new("RGB", self.size, tint))
        self.color.paste(tinted, (0, 0), m)

    def light(self, pts: Sequence[Pt], color: RGB, opacity: float = 1.0, *, clip: Image.Image | None = None,
              soften: float = 0.0) -> None:
        """Paint a highlight (normal blend) clipped to the silhouette."""
        m = ImageChops.multiply(self.mask(pts), self.alpha if clip is None else clip)
        if soften > 0:
            m = m.filter(ImageFilter.GaussianBlur(soften * self.k))
        if opacity < 1:
            m = m.point(lambda v: int(v * opacity))
        self.color.paste(color, (0, 0, *self.size), m)

    def line(self, pts: Sequence[Pt], color: RGB, w: float, *, clip: Image.Image | None = None, add: bool = False,
             taper: bool = False) -> None:
        """Stroke a polyline with round joints/caps (width ``w`` in units). ``taper`` thins both ends."""
        tp = self.T(pts)
        wp = max(1.0, w * self.k)
        target = Image.new("L", self.size, 0)
        d = ImageDraw.Draw(target)
        if taper and len(tp) >= 3:
            n = len(tp) - 1
            for i in range(n):
                f = math.sin(math.pi * (i + 0.5) / n) ** 0.6
                ww = max(1.0, wp * (0.25 + 0.75 * f))
                d.line([tp[i], tp[i + 1]], fill=255, width=int(round(ww)))
                r = ww / 2
                d.ellipse([tp[i + 1][0] - r, tp[i + 1][1] - r, tp[i + 1][0] + r, tp[i + 1][1] + r], fill=255)
        else:
            d.line(tp, fill=255, width=int(round(wp)), joint="curve")
            r = wp / 2
            for x, y in (tp[0], tp[-1]):
                d.ellipse([x - r, y - r, x + r, y + r], fill=255)
        if clip is not None:
            target = ImageChops.multiply(target, clip)
        self.color.paste(color, (0, 0, *self.size), target)
        if add:
            self.alpha.paste(255, (0, 0, *self.size), target)

    def ellipse(self, cx: float, cy: float, rx: float, ry: float, fill: RGB, *, add: bool = True,
                clip: Image.Image | None = None, rot: float = 0.0) -> Image.Image:
        return self.shape(ellipse_pts(cx, cy, rx, ry, 64, rot), fill, add=add, clip=clip)

    def finish(self, outline: RGB | None, outline_w: float, *, k_out: float | None = None) -> Image.Image:
        """Compose colour + contour and reduce to the output scale."""
        if outline is not None and outline_w > 0:
            grown = _dilate(self.alpha, outline_w * self.k)
            out = Image.new("RGBA", self.size, (*outline, 0))
            out.putalpha(grown)
            col = self.color.convert("RGBA")
            out.paste(col, (0, 0), self.alpha)
        else:
            out = self.color.convert("RGBA")
            out.putalpha(self.alpha)
        k_out = self.k_out if k_out is None else k_out
        w = max(1, int(round((self.x1 - self.x0) * k_out)))
        h = max(1, int(round((self.y1 - self.y0) * k_out)))
        return out.resize((w, h), Image.Resampling.LANCZOS)


# --------------------------------------------------------------------------------------------------
# Textures and soft sprites
# --------------------------------------------------------------------------------------------------


def check_tile(cell_px: int, base: RGB, ink: RGB) -> Image.Image:
    """Shemagh-style check: thin ink lines on a light base with small ink blocks at the crossings."""
    c = max(4, int(cell_px))
    tile = Image.new("RGB", (c, c), base)
    d = ImageDraw.Draw(tile)
    lw = max(1, int(round(c * 0.11)))
    d.rectangle([0, 0, c - 1, lw - 1], fill=ink)
    d.rectangle([0, 0, lw - 1, c - 1], fill=ink)
    b = max(2, int(round(c * 0.42)))
    d.rectangle([0, 0, b - 1, b - 1], fill=ink)
    return tile


def soft_blob(w: int, h: int, rgb: RGB, alpha: int, power: float = 1.8) -> Image.Image:
    """Radial soft ellipse sprite (glows, blush, light pools)."""
    w, h = max(2, int(w)), max(2, int(h))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - (w - 1) / 2) / (w / 2)) ** 2 + ((yy - (h - 1) / 2) / (h / 2)) ** 2)
    a = (np.clip(1 - d, 0, 1) ** power * alpha).astype(np.uint8)
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3] = rgb[0], rgb[1], rgb[2], a
    return Image.fromarray(arr, "RGBA")


def vertical_gradient(w: int, h: int, stops: Sequence[tuple[float, RGB]]) -> Image.Image:
    """RGB image with a vertical multi-stop gradient (stops: (position 0..1, colour))."""
    ys = np.linspace(0.0, 1.0, max(2, h), dtype=np.float32)
    pos = np.array([s[0] for s in stops], dtype=np.float32)
    cols = np.array([s[1] for s in stops], dtype=np.float32)
    rgb = np.stack([np.interp(ys, pos, cols[:, c]) for c in range(3)], axis=1)
    arr = np.repeat(rgb[:, None, :], max(2, w), axis=1).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def rotate_about(sprite: Image.Image, pivot: Pt, angle_deg: float) -> tuple[Image.Image, Pt]:
    """Rotate counter-clockwise about ``pivot`` (sprite pixels); returns (image, new pivot position)."""
    if abs(angle_deg) < 0.05:
        return sprite, pivot
    rot = sprite.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    cx, cy = sprite.width / 2, sprite.height / 2
    vx, vy = pivot[0] - cx, pivot[1] - cy
    a = math.radians(angle_deg)
    rx = vx * math.cos(a) + vy * math.sin(a)
    ry = -vx * math.sin(a) + vy * math.cos(a)
    return rot, (rot.width / 2 + rx, rot.height / 2 + ry)


def paste_at(canvas: Image.Image, sprite: Image.Image, pivot: Pt, dest: Pt) -> None:
    """Paste ``sprite`` so that its ``pivot`` lands on ``dest`` (clipped; RGB or RGBA canvas)."""
    x = int(round(dest[0] - pivot[0]))
    y = int(round(dest[1] - pivot[1]))
    if canvas.mode == "RGBA":
        cw, ch = canvas.size
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(cw, x + sprite.width), min(ch, y + sprite.height)
        if x1 <= x0 or y1 <= y0:
            return
        if (x0, y0, x1, y1) != (x, y, x + sprite.width, y + sprite.height):
            sprite = sprite.crop((x0 - x, y0 - y, x1 - x, y1 - y))
        canvas.alpha_composite(sprite, (x0, y0))
    else:
        canvas.paste(sprite, (x, y), sprite)
