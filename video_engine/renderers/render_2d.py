"""2D character + motion-graphics scene backgrounds (explainer-app look), rendered on the CPU with Pillow.

Each scene (from :mod:`video_engine.renderers.choreography`) is one of four flat-vector sets, painted once in the
brand palette and then animated per frame:

* **street** - inside a car: the city scrolls past the window in three parallax layers (skyline, buildings,
  palms and lamp posts), dashboard in front;
* **office** - window wall onto a drifting Riyadh skyline with clouds, plant swaying, desk in front;
* **shop** - shelves of products, a shopper walking past, counter with POS terminal and receipt printer;
* **airport** - glass wall, a plane taxiing across the apron, departures board, info desk in front.

The presenter is the 2D :class:`video.animated.character.CharacterRig` (Saudi attire), posed every frame:
breathing, body sway and nods driven by the voice loudness (no lip sync), blinking, and the gestures of the
scene (wave, point at the title / printed invoice with IK, count along the callouts, explain, welcome). A
small icon badge for the scene's setting pops in beside the character, and chevrons run from the pointing
hand toward what it points at.

Custom art (optional), per set in ``assets/2d/<set>/``: ``back.png`` (replaces the painted backdrop; slow
pan), ``far.png`` / ``mid.png`` / ``near.png`` (transparent, full-height strips that loop horizontally at
increasing speeds), ``fg.png`` (transparent foreground over the character). Character sprites in
``assets/2d/character/``: ``idle.png``, ``talk.png``, ``point.png``, ``gesture.png`` (transparent PNGs of the
character facing right; mirrored when it points left) replace the drawn rig.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from video.animated.character import ArmPose, CharacterPose, CharacterRig, arm_points, phi_towards, solve_arm_ik
from video.animated.gestures import arm_pose_at, plan_face
from video_engine.config import ASSETS_2D
from video_engine.renderers.base import SceneFeeder
from video_engine.renderers.choreography import plan_performance

DESK_UNITS = 190.0  # rig: desk top below the neck base (units)
CROWN_UNITS = 214.0
SS = 2  # supersampling for the painted layers

RGB = tuple[int, int, int]


def _mix(a: RGB, b: RGB, k: float) -> RGB:
    return tuple(int(round(a[i] + (b[i] - a[i]) * k)) for i in range(3))  # type: ignore[return-value]


def _smooth(p: float) -> float:
    """Smoothstep on [0, 1] (clamped): eases in and out."""
    p = max(0.0, min(1.0, p))
    return p * p * (3 - 2 * p)


def _ease_back(p: float) -> float:
    p = max(0.0, min(1.0, p))
    c1 = 1.70158
    return 1 + (c1 + 1) * (p - 1) ** 3 + c1 * (p - 1) ** 2


def _font(size: int) -> Any:
    for name in ("seguisb.ttf", "segoeui.ttf", "arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


class _Canvas:
    """Supersampled RGBA layer: draw in frame pixels, get a smooth downsampled image."""

    def __init__(self, w: int, h: int, fill: tuple[int, ...] = (0, 0, 0, 0)) -> None:
        self.w, self.h = w, h
        self.img = Image.new("RGBA", (w * SS, h * SS), fill)
        self.d = ImageDraw.Draw(self.img)

    def rect(self, x0: float, y0: float, x1: float, y1: float, fill: tuple[int, ...], r: float = 0) -> None:
        box = (x0 * SS, y0 * SS, x1 * SS, y1 * SS)
        if r > 0:
            self.d.rounded_rectangle(box, r * SS, fill=fill)
        else:
            self.d.rectangle(box, fill=fill)

    def ellipse(self, x0: float, y0: float, x1: float, y1: float, fill: tuple[int, ...]) -> None:
        self.d.ellipse((x0 * SS, y0 * SS, x1 * SS, y1 * SS), fill=fill)

    def poly(self, pts: list[tuple[float, float]], fill: tuple[int, ...]) -> None:
        self.d.polygon([(x * SS, y * SS) for x, y in pts], fill=fill)

    def line(self, pts: list[tuple[float, float]], fill: tuple[int, ...], width: float) -> None:
        self.d.line([(x * SS, y * SS) for x, y in pts], fill=fill, width=max(1, int(width * SS)), joint="curve")

    def text(self, xy: tuple[float, float], s: str, size: float, fill: tuple[int, ...]) -> None:
        from video.animated.typography import shape_for_pillow  # Arabic: reshaped + bidi ordered

        self.d.text((xy[0] * SS, xy[1] * SS), shape_for_pillow(s), font=_font(int(size * SS)), fill=fill)

    def done(self) -> Image.Image:
        return self.img.resize((self.w, self.h), Image.Resampling.LANCZOS)


@dataclass
class _Strip:
    img: Image.Image  # RGBA, width >= 2 * frame width, loops horizontally
    speed: float  # px per second (positive = scenery moves left)
    y: int


@dataclass
class _Set:
    sky: Image.Image  # RGB full frame
    strips: list[_Strip] = field(default_factory=list)
    movers: list[Callable[[float], tuple[Image.Image, tuple[int, int]] | None]] = field(default_factory=list)
    overlay: Image.Image | None = None  # RGBA full frame (walls with a window hole, interior props)
    behind_char: Callable[[Image.Image, float, float], None] | None = None  # (frame, neck_x, k): e.g. car seat
    fg: Image.Image | None = None  # RGBA full frame, over the character
    plant: tuple[Image.Image, tuple[int, int]] | None = None  # sway sprite + pivot (bottom centre) position
    back_pan: bool = False


# ----------------------------------------------------------------------------------------------- painting


def _skyline_strip(W: int, h: int, colour: RGB, seed: int, *, tall: float = 1.0, windows: RGB | None = None,
                   landmark: bool = False) -> Image.Image:
    sw = W * 2
    c = _Canvas(sw, h)
    rng = random.Random(seed)
    x = 0.0
    while x < sw:
        bw = rng.uniform(0.06, 0.16) * W
        bh = rng.uniform(0.35, 0.95) * h * tall
        bh = min(bh, h)
        c.rect(x, h - bh, x + bw, h, (*colour, 255), r=W * 0.004)
        if windows is not None:
            wy = h - bh + W * 0.02
            while wy < h - W * 0.02:
                wx = x + W * 0.012
                while wx < x + bw - W * 0.02:
                    if rng.random() < 0.55:
                        c.rect(wx, wy, wx + W * 0.012, wy + W * 0.018, (*windows, 255))
                    wx += W * 0.024
                wy += W * 0.032
        x += bw + rng.uniform(0.0, 0.015) * W
    if landmark:
        # Kingdom Centre-like tower (twice, so the loop shows it once per screen width).
        for cx in (W * 0.55, W * 1.55):
            top = h * 0.02
            c.poly([(cx - W * 0.05, h), (cx - W * 0.028, top), (cx, top + h * 0.22), (cx + W * 0.028, top),
                    (cx + W * 0.05, h)], (*_mix(colour, (20, 30, 50), 0.15), 255))
    return c.done()


def _palm_lamp_strip(W: int, h: int, seed: int) -> Image.Image:
    sw = W * 2
    c = _Canvas(sw, h)
    rng = random.Random(seed)
    x = W * 0.1
    while x < sw - W * 0.05:
        if rng.random() < 0.6:  # palm
            th = h * rng.uniform(0.7, 0.95)
            c.line([(x, h), (x + W * 0.01, h - th * 0.5), (x - W * 0.005, h - th)], (128, 96, 64, 255), W * 0.022)
            for k in range(7):
                a = -math.pi / 2 + (k - 3) * 0.45
                ex, ey = x - W * 0.005 + math.cos(a) * W * 0.13, h - th + math.sin(a) * W * 0.06 + W * 0.05
                c.line([(x - W * 0.005, h - th), ((x + ex) / 2, h - th - W * 0.025), (ex, ey)], (52, 128, 82, 255), W * 0.02)
        else:  # lamp post
            lh = h * 0.85
            c.line([(x, h), (x, h - lh), (x + W * 0.06, h - lh)], (70, 78, 92, 255), W * 0.012)
            c.ellipse(x + W * 0.045, h - lh - W * 0.005, x + W * 0.075, h - lh + W * 0.015, (255, 232, 170, 255))
        x += rng.uniform(0.22, 0.38) * W
    return c.done().filter(ImageFilter.GaussianBlur(W * 0.0025))  # motion softness


def _sky(W: int, H: int, top: RGB = (126, 180, 232), bottom: RGB = (246, 226, 200)) -> Image.Image:
    g = Image.linear_gradient("L").resize((W, H))
    a = Image.new("RGB", (W, H), top)
    b = Image.new("RGB", (W, H), bottom)
    return Image.composite(b, a, g)


def _cloud(W: int, seed: int) -> Image.Image:
    rng = random.Random(seed)
    w, h = int(W * 0.32), int(W * 0.12)
    c = _Canvas(w, h)
    for _ in range(5):
        cx, cy, r = rng.uniform(0.2, 0.8) * w, rng.uniform(0.45, 0.7) * h, rng.uniform(0.18, 0.3) * w
        c.ellipse(cx - r, cy - r * 0.55, cx + r, cy + r * 0.55, (255, 255, 255, 215))
    return c.done()


def _person_sprite(H: int, body: RGB, head: RGB, seed: int) -> Image.Image:
    h = int(H * 0.30)
    w = int(h * 0.42)
    c = _Canvas(w, h)
    c.ellipse(w * 0.3, 0, w * 0.7, h * 0.18, (*head, 255))
    c.rect(w * 0.18, h * 0.2, w * 0.82, h, (*body, 255), r=w * 0.18)
    return c.done()


def _plane_sprite(W: int, livery: RGB) -> Image.Image:
    w, h = int(W * 0.62), int(W * 0.2)
    c = _Canvas(w, h)
    c.rect(w * 0.05, h * 0.42, w * 0.95, h * 0.62, (247, 248, 250, 255), r=h * 0.1)
    c.poly([(w * 0.95, h * 0.42), (w, h * 0.52), (w * 0.95, h * 0.62)], (247, 248, 250, 255))
    c.poly([(w * 0.06, h * 0.44), (w * 0.12, h * 0.05), (w * 0.2, h * 0.05), (w * 0.2, h * 0.44)], (*livery, 255))
    c.poly([(w * 0.45, h * 0.58), (w * 0.62, h * 0.58), (w * 0.5, h * 0.95), (w * 0.4, h * 0.95)], (220, 224, 230, 255))
    c.rect(w * 0.05, h * 0.5, w * 0.95, h * 0.54, (*livery, 255))
    for k in range(10):
        c.ellipse(w * (0.3 + k * 0.055), h * 0.46, w * (0.315 + k * 0.055), h * 0.5, (60, 80, 110, 255))
    return c.done()


def _icon(kind: str, size: int, accent: RGB, navy: RGB) -> Image.Image:
    """Round badge with a flat pictogram: car / briefcase / cart / plane / receipt."""
    c = _Canvas(size, size)
    s = size
    c.ellipse(s * 0.04, s * 0.06, s * 0.96, s * 0.98, (0, 0, 0, 50))
    c.ellipse(0, 0, s * 0.92, s * 0.92, (255, 255, 255, 255))
    c.ellipse(s * 0.06, s * 0.06, s * 0.86, s * 0.86, (*accent, 255))
    w = (255, 255, 255, 255)
    cx, cy = s * 0.46, s * 0.46
    if kind == "street":
        c.rect(cx - s * 0.24, cy - s * 0.02, cx + s * 0.24, cy + s * 0.12, w, r=s * 0.03)
        c.poly([(cx - s * 0.15, cy - s * 0.02), (cx - s * 0.09, cy - s * 0.13), (cx + s * 0.1, cy - s * 0.13),
                (cx + s * 0.16, cy - s * 0.02)], w)
        for dx in (-0.13, 0.13):
            c.ellipse(cx + s * dx - s * 0.055, cy + s * 0.08, cx + s * dx + s * 0.055, cy + s * 0.19, (*navy, 255))
    elif kind == "office":
        c.rect(cx - s * 0.22, cy - s * 0.09, cx + s * 0.22, cy + s * 0.17, w, r=s * 0.03)
        c.rect(cx - s * 0.08, cy - s * 0.17, cx + s * 0.08, cy - s * 0.07, w, r=s * 0.02)
        c.rect(cx - s * 0.05, cy - s * 0.13, cx + s * 0.05, cy - s * 0.09, (*accent, 255))
        c.rect(cx - s * 0.22, cy + s * 0.01, cx + s * 0.22, cy + s * 0.04, (*accent, 255))
    elif kind == "shop":
        c.line([(cx - s * 0.25, cy - s * 0.15), (cx - s * 0.17, cy - s * 0.15), (cx - s * 0.1, cy + s * 0.08),
                (cx + s * 0.18, cy + s * 0.08), (cx + s * 0.23, cy - s * 0.09), (cx - s * 0.14, cy - s * 0.09)], w, s * 0.035)
        for dx in (-0.06, 0.13):
            c.ellipse(cx + s * dx - s * 0.035, cy + s * 0.12, cx + s * dx + s * 0.035, cy + s * 0.19, w)
    elif kind == "airport":
        c.poly([(cx - s * 0.26, cy + s * 0.02), (cx + s * 0.22, cy - s * 0.02), (cx + s * 0.26, cy),
                (cx + s * 0.22, cy + s * 0.03), (cx - s * 0.26, cy + s * 0.05)], w)
        c.poly([(cx - s * 0.02, cy + s * 0.01), (cx + s * 0.08, cy - s * 0.2), (cx + s * 0.13, cy - s * 0.2),
                (cx + s * 0.06, cy + s * 0.02)], w)
        c.poly([(cx - s * 0.02, cy + s * 0.03), (cx + s * 0.08, cy + s * 0.22), (cx + s * 0.13, cy + s * 0.22),
                (cx + s * 0.06, cy + s * 0.03)], w)
        c.poly([(cx - s * 0.24, cy + s * 0.02), (cx - s * 0.2, cy - s * 0.1), (cx - s * 0.16, cy - s * 0.1),
                (cx - s * 0.17, cy + s * 0.02)], w)
    else:  # receipt with a QR
        c.rect(cx - s * 0.15, cy - s * 0.24, cx + s * 0.15, cy + s * 0.24, w, r=s * 0.02)
        for k in range(3):
            c.rect(cx - s * 0.1, cy - s * 0.18 + k * s * 0.06, cx + s * 0.1, cy - s * 0.155 + k * s * 0.06, (*accent, 255))
        c.rect(cx - s * 0.08, cy + s * 0.02, cx + s * 0.08, cy + s * 0.18, (*navy, 255))
        c.rect(cx - s * 0.04, cy + s * 0.06, cx + s * 0.04, cy + s * 0.14, w)
    return c.done()


def _load_rgba(path: Path, W: int, H: int, *, cover: bool, height: int | None = None) -> Image.Image | None:
    if not path.is_file():
        return None
    with Image.open(path) as im:
        img = im.convert("RGBA")
    if cover:
        k = max(W / img.width, H / img.height) * 1.08
        return img.resize((max(1, int(img.width * k)), max(1, int(img.height * k))), Image.Resampling.LANCZOS)
    hh = height or H
    k = hh / img.height
    return img.resize((max(1, int(img.width * k)), hh), Image.Resampling.LANCZOS)


# ----------------------------------------------------------------------------------------------- world


class Flat2DWorld:
    """Scene-feeder opener for the 2D style. ``tl`` = Studio3DTimeline with ``performance`` planned."""

    def __init__(self, tl: Any, character_kind: str = "male") -> None:
        self.tl = tl
        self.W, self.H = tl.W, tl.H
        self.portrait = tl.portrait
        b = tl.brand
        self.accent: RGB = tuple(b.accent[:3])  # type: ignore[assignment]
        self.navy: RGB = tuple(b.bg_top[:3])  # type: ignore[assignment]
        self.desk_y = self.H * (0.80 if self.portrait else 0.86)
        self.k_base = (self.H * (0.235 if self.portrait else 0.36)) / DESK_UNITS
        self.sprites = self._load_char_sprites()
        self.rig = None if self.sprites else CharacterRig(character_kind if character_kind in ("male", "female") else "male",
                                                         k_max=self.k_base * 1.15, accent=self.accent)
        self.face = plan_face(tl.total, [])
        self.sets = {env: self._build(env) for env in {p.env for p in tl.performance}}
        isz = int(min(self.W, self.H) * 0.15)
        self.icons = {k: _icon(k, isz, self.accent, self.navy) for k in ("street", "office", "shop", "airport", "invoice")}

    # -- character sprites (optional custom art)
    def _load_char_sprites(self) -> dict[str, Image.Image]:
        d = ASSETS_2D / "character"
        out = {}
        h = int(self.H * (0.5 if self.portrait else 0.7))
        for name in ("idle", "talk", "point", "gesture"):
            img = _load_rgba(d / f"{name}.png", self.W, self.H, cover=False, height=h)
            if img is not None:
                out[name] = img
        return out if "idle" in out else {}

    # -- sets
    def _build(self, env: str) -> _Set:
        W, H = self.W, self.H
        custom = ASSETS_2D / env
        built = {"street": self._street, "office": self._office, "shop": self._shop, "airport": self._airport}[env]()
        back = _load_rgba(custom / "back.png", W, H, cover=True)
        if back is not None:
            built.sky, built.strips, built.overlay, built.back_pan = back.convert("RGB"), [], None, True
            built.movers = []
        for name, speed in (("far", 0.02), ("mid", 0.06), ("near", 0.16)):
            strip = _load_rgba(custom / f"{name}.png", W, H, cover=False, height=H)
            if strip is not None:
                if strip.width < W * 2:
                    tiled = Image.new("RGBA", (strip.width * max(2, math.ceil(W * 2 / strip.width)), H))
                    for x in range(0, tiled.width, strip.width):
                        tiled.paste(strip, (x, 0))
                    strip = tiled
                built.strips.append(_Strip(strip, speed * W, 0))
        fg = _load_rgba(custom / "fg.png", W, H, cover=True)
        if fg is not None:
            built.fg = fg.crop(((fg.width - W) // 2, (fg.height - H) // 2, (fg.width - W) // 2 + W, (fg.height - H) // 2 + H))
        return built

    def _window_wall(self, wall: RGB, win: tuple[float, float, float, float], mullions: int, frame_col: RGB) -> _Canvas:
        W, H = self.W, self.H
        c = _Canvas(W, H, (*wall, 255))
        x0, y0, x1, y1 = win
        c.d.rectangle((x0 * SS, y0 * SS, x1 * SS, y1 * SS), fill=(0, 0, 0, 0))
        fw = W * 0.012
        for k in range(mullions + 1):
            x = x0 + (x1 - x0) * k / mullions
            c.rect(x - fw / 2, y0 - fw / 2, x + fw / 2, y1 + fw / 2, (*frame_col, 255))
        c.rect(x0 - fw, y0 - fw, x1 + fw, y0 + fw * 0.4, (*frame_col, 255))
        c.rect(x0 - fw * 1.6, y1 - fw * 0.4, x1 + fw * 1.6, y1 + fw * 1.4, (*_mix(wall, (0, 0, 0), 0.12), 255))
        return c

    def _office(self) -> _Set:
        W, H = self.W, self.H
        win = (W * 0.06, H * 0.08, W * 0.94, H * (0.62 if self.portrait else 0.66))
        sky = _sky(W, H)
        far = _skyline_strip(W, int(H * 0.2), (178, 196, 216), 3, landmark=True)
        mid = _skyline_strip(W, int(H * 0.13), (140, 162, 188), 5, windows=(214, 226, 238))
        strips = [_Strip(far, W * 0.012, int(win[3] - far.height)), _Strip(mid, W * 0.03, int(win[3] - mid.height))]
        clouds = [(_cloud(W, s), s) for s in (1, 2, 3)]

        def cloud_mover(i: int) -> Callable[[float], tuple[Image.Image, tuple[int, int]]]:
            img, s = clouds[i]
            def f(t: float) -> tuple[Image.Image, tuple[int, int]]:
                span = W + img.width
                x = int(((W * (0.3 + 0.37 * i) - t * W * (0.012 + 0.006 * i)) % span) - img.width)
                return img, (x, int(win[1] + H * (0.03 + 0.06 * i)))
            return f

        wall = (236, 240, 245)
        c = self._window_wall(wall, win, 3, (52, 62, 78))
        # bookshelf (right) + wall clock
        sx0, sy0 = W * 0.72, win[3] + H * 0.02
        rng = random.Random(4)
        cols = [self.accent, self.navy, (217, 164, 65), (196, 85, 63), (108, 138, 168)]
        c.rect(sx0, sy0, W * 0.98, sy0 + H * 0.2, (226, 220, 207, 255), r=W * 0.01)
        for row in range(2):
            x = sx0 + W * 0.015
            while x < W * 0.96:
                bw = W * rng.uniform(0.018, 0.03)
                bh = H * rng.uniform(0.055, 0.075)
                yb = sy0 + H * (0.09 + row * 0.095)
                c.rect(x, yb - bh, x + bw, yb, (*rng.choice(cols), 255))
                x += bw + W * 0.004
        fg = self._desk_fg(laptop=True)
        plant = self._plant_sprite()
        return _Set(sky=sky, strips=strips, movers=[cloud_mover(i) for i in range(3)], overlay=c.done(), fg=fg,
                    plant=(plant, (int(W * 0.12), int(self.desk_y + H * 0.005))))

    def _street(self) -> _Set:
        W, H = self.W, self.H
        win = (W * 0.04, H * 0.07, W * 0.96, H * (0.66 if self.portrait else 0.7))
        sky = _sky(W, H, (120, 176, 230), (250, 232, 205))
        far = _skyline_strip(W, int(H * 0.22), (186, 200, 218), 11, landmark=True)
        mid = _skyline_strip(W, int(H * 0.17), (232, 214, 186), 13, tall=1.0, windows=(120, 140, 166))
        near = _palm_lamp_strip(W, int(H * 0.36), 17)
        road_y = int(win[3] - H * 0.05)
        strips = [_Strip(far, W * 0.03, road_y - far.height), _Strip(mid, W * 0.16, road_y - mid.height),
                  _Strip(near, W * 0.75, road_y - near.height + int(H * 0.02))]
        # road band (static) drawn into the sky layer
        sk = sky.copy()
        d = ImageDraw.Draw(sk)
        d.rectangle((0, road_y, W, H), fill=(70, 74, 82))
        d.rectangle((0, road_y, W, road_y + int(H * 0.008)), fill=(200, 192, 176))
        car_body = (92, 98, 112)
        c = _Canvas(W, H, (*car_body, 255))
        c.d.rounded_rectangle((win[0] * SS, win[1] * SS, win[2] * SS, win[3] * SS), int(W * 0.05 * SS), fill=(0, 0, 0, 0))
        c.rect(0, 0, W, win[1] * 0.75, (*_mix(car_body, (0, 0, 0), 0.25), 255))
        c.rect(win[0], win[3], win[2], win[3] + H * 0.012, (*_mix(car_body, (0, 0, 0), 0.3), 255))

        def seat(frame: Image.Image, neck_x: float, k: float) -> None:
            s = _Canvas(int(W * 0.5), int(H * 0.5))
            sw, sh = W * 0.5, H * 0.5
            s.rect(sw * 0.2, sh * 0.02, sw * 0.8, sh * 0.25, (*_mix(self.navy, (0, 0, 0), 0.2), 255), r=sw * 0.12)
            s.rect(sw * 0.08, sh * 0.3, sw * 0.92, sh, (*_mix(self.navy, (0, 0, 0), 0.1), 255), r=sw * 0.14)
            img = s.done()
            frame.alpha_composite(img, (int(neck_x - img.width / 2), int(self.desk_y - CROWN_UNITS * k * 1.05 - H * 0.02)))

        fg = _Canvas(W, H)
        dy = self.desk_y
        fg.rect(-W * 0.1, dy, W * 1.1, H * 1.1, (*_mix(car_body, (0, 0, 0), 0.45), 255), r=W * 0.06)
        fg.rect(0, dy + H * 0.012, W, dy + H * 0.02, (*self.accent, 255))
        for vx in (0.12, 0.8):
            fg.rect(W * vx, dy + H * 0.04, W * (vx + 0.1), dy + H * 0.07, (40, 44, 52, 255), r=W * 0.01)
        # phone on a dashboard mount, off to the side (never over the presenter)
        px = W * (0.04 if self.portrait else 0.88)
        fg.rect(px, dy - H * 0.06, px + W * 0.1, dy + H * 0.005, (30, 34, 40, 255), r=W * 0.012)
        fg.rect(px + W * 0.01, dy - H * 0.053, px + W * 0.09, dy - H * 0.004, (*self.accent, 255), r=W * 0.008)
        return _Set(sky=sk, strips=strips, overlay=c.done(), behind_char=seat, fg=fg.done())

    def _shop(self) -> _Set:
        W, H = self.W, self.H
        wall = (246, 239, 228)
        sky = Image.new("RGB", (W, H), wall)
        c = _Canvas(W, H)
        rng = random.Random(8)
        cols = [self.accent, (224, 164, 59), (209, 73, 63), (91, 143, 199), (123, 179, 106), (239, 227, 196)]
        top = H * 0.16
        for row in range(5):
            y = top + row * H * 0.11
            c.rect(0, y + H * 0.085, W, y + H * 0.095, (255, 255, 255, 255))
            x = W * 0.01
            while x < W:
                bw = W * rng.uniform(0.04, 0.07)
                bh = H * rng.uniform(0.045, 0.075)
                c.rect(x, y + H * 0.085 - bh, x + bw, y + H * 0.085, (*rng.choice(cols), 255), r=W * 0.006)
                x += bw + W * 0.008
        c.rect(W * 0.2, H * 0.06, W * 0.8, H * 0.12, (*self.navy, 255), r=W * 0.02)
        c.text((W * 0.33, H * 0.068), "OPEN  ·  مفتوح", H * 0.032, (255, 255, 255, 255))
        person = _person_sprite(H, (90, 110, 150), (201, 154, 116), 2)
        person2 = _person_sprite(H, (30, 30, 36), (201, 154, 116), 3)

        def walker(img: Image.Image, speed: float, phase: float) -> Callable[[float], tuple[Image.Image, tuple[int, int]]]:
            def f(t: float) -> tuple[Image.Image, tuple[int, int]]:
                span = W + img.width * 2
                x = int(((phase + t * speed) % span) - img.width) if speed > 0 else int(W - ((phase - t * speed) % span))
                bob = int(abs(math.sin(t * 6 + phase)) * H * 0.004)
                return img, (x, int(self.desk_y - img.height * 0.8) - bob)
            return f

        fg = self._counter_fg()
        return _Set(sky=sky, overlay=c.done(), movers=[walker(person, W * 0.09, 0), walker(person2, -W * 0.07, W * 0.6)],
                    fg=fg)

    def _airport(self) -> _Set:
        W, H = self.W, self.H
        win = (W * 0.0, H * 0.06, W * 1.0, H * (0.64 if self.portrait else 0.68))
        sky = _sky(W, H, (140, 192, 236), (236, 236, 228))
        far = _skyline_strip(W, int(H * 0.08), (176, 190, 206), 21, landmark=True)
        apron = sky.copy()
        d = ImageDraw.Draw(apron)
        d.rectangle((0, int(win[3] - H * 0.08), W, H), fill=(146, 150, 158))
        d.rectangle((0, int(win[3] - H * 0.08), W, int(win[3] - H * 0.075)), fill=(240, 210, 90))
        strips = [_Strip(far, W * 0.006, int(win[3] - H * 0.08 - far.height))]
        plane = _plane_sprite(W, self.accent)
        plane2 = _plane_sprite(W, self.navy).resize((int(W * 0.32), int(W * 0.1)), Image.Resampling.LANCZOS)

        def taxi(t: float) -> tuple[Image.Image, tuple[int, int]]:
            span = W + plane.width
            return plane, (int((t * W * 0.08) % span) - plane.width, int(win[3] - H * 0.035 - plane.height))

        def takeoff(t: float) -> tuple[Image.Image, tuple[int, int]] | None:
            p = (t % 14.0) / 14.0
            x = int(W * 1.05 - p * W * 1.5)
            y = int(win[3] - H * 0.12 - max(0.0, p - 0.3) * H * 0.35)
            return plane2.transpose(Image.Transpose.FLIP_LEFT_RIGHT), (x, y)

        c = self._window_wall((222, 226, 232), win, 4, (58, 67, 82))
        # departures board
        bx0, by0 = W * 0.05, win[1] + H * 0.02
        bw, bh = W * (0.5 if self.portrait else 0.3), H * 0.12
        c.rect(bx0, by0, bx0 + bw, by0 + bh, (13, 22, 38, 255), r=W * 0.01)
        c.rect(bx0, by0, bx0 + bw, by0 + bh * 0.22, (*self.accent, 255), r=W * 0.01)
        c.text((bx0 + bw * 0.05, by0 + bh * 0.01), "DEPARTURES", bh * 0.16, (255, 255, 255, 255))
        for k, (route, st) in enumerate((("RUH → JED", "ON TIME"), ("RUH → DXB", "BOARDING"), ("RUH → CAI", "ON TIME"))):
            yy = by0 + bh * (0.3 + k * 0.23)
            c.text((bx0 + bw * 0.05, yy), route, bh * 0.15, (255, 215, 106, 255))
            c.text((bx0 + bw * 0.6, yy), st, bh * 0.15, (127, 224, 165, 255))
        fg = self._counter_fg(info=True)
        return _Set(sky=apron, strips=strips, movers=[takeoff, taxi], overlay=c.done(), fg=fg)

    def _desk_fg(self, laptop: bool) -> Image.Image:
        W, H = self.W, self.H
        dy = self.desk_y
        c = _Canvas(W, H)
        c.rect(-W * 0.05, dy, W * 1.05, H * 1.05, (246, 243, 238, 255), r=W * 0.015)
        c.rect(-W * 0.05, dy + H * 0.016, W * 1.05, dy + H * 0.024, (222, 214, 200, 255))
        if laptop:
            lx = W * 0.62 if self.portrait else W * 0.08
            c.poly([(lx, dy - H * 0.004), (lx + W * 0.26, dy - H * 0.004), (lx + W * 0.24, dy - H * 0.1),
                    (lx + W * 0.02, dy - H * 0.1)], (184, 190, 199, 255))
            c.ellipse(lx + W * 0.115, dy - H * 0.06, lx + W * 0.145, dy - H * 0.044, (*self.accent, 255))
            c.rect(lx - W * 0.01, dy - H * 0.006, lx + W * 0.27, dy + H * 0.002, (150, 156, 166, 255), r=W * 0.004)
        mx = W * 0.2 if self.portrait else W * 0.88
        c.rect(mx, dy - H * 0.045, mx + W * 0.05, dy, (*self.accent, 255), r=W * 0.008)
        c.ellipse(mx + W * 0.04, dy - H * 0.035, mx + W * 0.07, dy - H * 0.015, (0, 0, 0, 0))
        return c.done()

    def _counter_fg(self, info: bool = False) -> Image.Image:
        W, H = self.W, self.H
        dy = self.desk_y
        c = _Canvas(W, H)
        c.rect(-W * 0.05, dy, W * 1.05, H * 1.05, (255, 255, 255, 255), r=W * 0.012)
        c.rect(-W * 0.05, dy - H * 0.006, W * 1.05, dy + H * 0.012, (*self.navy, 255), r=W * 0.006)
        c.rect(-W * 0.05, dy + H * 0.06, W * 1.05, dy + H * 0.075, (*self.accent, 255))
        if not info:
            px = W * 0.68 if self.portrait else W * 0.06
            c.rect(px, dy - H * 0.08, px + W * 0.17, dy - H * 0.004, (43, 47, 54, 255), r=W * 0.01)
            c.rect(px + W * 0.012, dy - H * 0.072, px + W * 0.158, dy - H * 0.016, (*self.accent, 255), r=W * 0.006)
            rx = W * 0.1 if self.portrait else W * 0.86
            c.rect(rx, dy - H * 0.04, rx + W * 0.1, dy - H * 0.004, (232, 232, 232, 255), r=W * 0.008)
            c.rect(rx + W * 0.02, dy - H * 0.07, rx + W * 0.08, dy - H * 0.036, (255, 255, 255, 255))
        else:
            c.text((W * 0.36, dy + H * 0.02), "i  INFORMATION", H * 0.025, (*self.navy, 255))
        return c.done()

    def _plant_sprite(self) -> Image.Image:
        W, H = self.W, self.H
        w, h = int(W * 0.24), int(H * 0.24)
        c = _Canvas(w, h)
        c.rect(w * 0.3, h * 0.72, w * 0.7, h, (233, 228, 218, 255), r=w * 0.05)
        rng = random.Random(6)
        for _ in range(9):
            cx, cy = w * rng.uniform(0.2, 0.8), h * rng.uniform(0.1, 0.7)
            r = w * rng.uniform(0.1, 0.16)
            c.ellipse(cx - r, cy - r * 1.4, cx + r, cy + r * 1.4, (*rng.choice([(63, 143, 90), (47, 116, 73)]), 255))
        return c.done()

    # -- per frame
    def open(self, bi: int) -> "_Flat2DStream":
        """Background stream of scene ``bi`` (for the feeder)."""
        return _Flat2DStream(self, bi)

    def close(self) -> None:
        """Nothing to release (all drawing is in memory)."""

    def _target(self, bi: int, neck_x: float) -> tuple[float, float]:
        st = self.tl.beats[bi]
        W, H = self.W, self.H
        if st.prop == "invoice" and st.prop_sprite is not None:
            x, y = st.prop_xy
            return x + st.prop_sprite.width * 0.55, y + st.prop_sprite.height * 0.5
        if st.headline_sprite is not None:
            x, y = st.panel_xy
            return x + st.headline_sprite.width * 0.5, y + st.headline_sprite.height * 0.7
        return (W * 0.5, H * 0.15) if self.portrait else ((W * 0.25 if neck_x > W / 2 else W * 0.75), H * 0.35)

    def frame(self, bi: int, t: float) -> Image.Image:
        """Scene ``bi`` at time ``t``: set, moving layers, character, foreground and the setting badge."""
        W, H = self.W, self.H
        perf = self.tl.performance[bi]
        s = self.sets[perf.env]
        lt = t - perf.t0
        if s.back_pan:
            span = s.sky.width - W
            x = int(span * (0.5 + 0.45 * math.sin(t * 0.05)))
            frame = s.sky.crop((x, (s.sky.height - H) // 2, x + W, (s.sky.height - H) // 2 + H)).convert("RGBA")
        else:
            frame = s.sky.convert("RGBA")
        for strip in s.strips:
            off = int((t * strip.speed) % (strip.img.width / 2))
            frame.alpha_composite(strip.img.crop((off, 0, off + W, strip.img.height)), (0, strip.y))
        for mv in s.movers:
            got = mv(t)
            if got is not None:
                img, (x, y) = got
                _paste(frame, img, x, y)
        if s.overlay is not None:
            frame.alpha_composite(s.overlay)
        if s.plant is not None:
            img, (px, py) = s.plant
            rot = img.rotate(2.0 * math.sin(t * 1.3), resample=Image.Resampling.BICUBIC, center=(img.width / 2, img.height))
            _paste(frame, rot, px - img.width // 2, py - img.height)
        self._draw_character(frame, bi, t, lt, s)
        if s.fg is not None:
            frame.alpha_composite(s.fg)
        self._draw_icon(frame, bi, t, lt)
        return self._camera(frame.convert("RGB"), bi, t, lt)

    def camera_zoom(self, bi: int, t: float, lt: float) -> float:
        """Camera zoom for scene ``bi``: a slow push-in through every scene, plus key moments - the opening
        shot settles in from slightly wide, the camera punches in as the invoice prints, and the call to action
        opens with a pull-back reveal."""
        perf = self.tl.performance[bi]
        dur = max(0.6, perf.t1 - perf.t0)
        z = 1.0 + 0.04 * _smooth(lt / dur)
        if bi == 0:
            z += 0.07 * (1.0 - _smooth(lt / 1.1))
        if perf.prop == "invoice" and perf.prop_t > 0:
            z += 0.07 * _smooth((t - perf.prop_t) / 0.8)
        if perf.kind == "cta":
            z = 1.0 + 0.07 * (1.0 - _smooth(lt / 1.2))
        return z

    def _camera(self, frame: Image.Image, bi: int, t: float, lt: float) -> Image.Image:
        """Zoom the drawn scene about the point the character points at (the title, invoice or end card), so
        that point - and the text and invoice drawn over the video - stays put while the set moves in."""
        z = self.camera_zoom(bi, t, lt)
        if z <= 1.0005:
            return frame
        W, H = self.W, self.H
        neck_x, _, _ = self._neck(bi)
        cx, cy = self._target(bi, neck_x)
        cx, cy = min(max(cx, 0.0), W), min(max(cy, 0.0), H)
        x0, y0 = cx - cx / z, cy - cy / z
        return frame.resize((W, H), Image.Resampling.BILINEAR, box=(x0, y0, x0 + W / z, y0 + H / z))

    def _neck(self, bi: int) -> tuple[float, float, float]:
        perf = self.tl.performance[bi]
        k = self.k_base * {"wide": 0.9, "medium": 1.0, "close": 1.1, "low": 1.05}.get(perf.shot, 1.0)
        neck_x = self.W * (0.5 + 0.5 * perf.char_x)
        neck_y = self.desk_y - DESK_UNITS * k
        if perf.kind == "cta" and self.portrait:
            # The end card + chips fill the top of the frame: scale the character to 0.9x, then lower it, so
            # the head (crown + ghutra / hijab) clears the bottom of the text by a small gap.
            clear = self.tl.text_bottom(bi) + self.H * 0.015
            crown = neck_y - (CROWN_UNITS + 12) * k
            if crown < clear:
                k *= 0.9
                neck_y = self.desk_y - DESK_UNITS * k
                crown = neck_y - (CROWN_UNITS + 12) * k
                neck_y += min(self.H * 0.12, max(0.0, clear - crown))
        return neck_x, neck_y, k

    def _talk(self, t: float) -> float:
        env = self.tl.env
        i = min(len(env) - 1, max(0, int(round(t * self.tl.fps))))
        return float(env[i]) if len(env) else 0.0

    def _draw_character(self, frame: Image.Image, bi: int, t: float, lt: float, s: _Set) -> None:
        perf = self.tl.performance[bi]
        neck_x, neck_y, k = self._neck(bi)
        talk = min(1.0, self._talk(t) * 1.6)
        tx, ty = self._target(bi, neck_x)
        active = next((g for g in perf.gestures if g.start <= t <= g.end), None)
        pointing = active is not None and active.kind == "point"
        mirror = pointing and tx < neck_x - 4 or (perf.facing == "left")
        if s.behind_char is not None:
            s.behind_char(frame, neck_x, k)
        if self.sprites:
            self._draw_sprite(frame, active, neck_x, neck_y, k, t, talk, mirror)
            self._chevrons = None
            return
        R = int(330 * k)
        top = int(neck_y - (CROWN_UNITS + 30) * k)
        layer = Image.new("RGBA", (2 * R, int(self.desk_y - top + 40 * k)), (0, 0, 0, 0))
        ox, oy = R, neck_y - top  # neck in layer px
        lx_t = (2 * neck_x - tx) if mirror else tx  # target in un-mirrored layer space
        ux, uy = (lx_t - neck_x) / k, (ty - neck_y) / k  # torso units
        style = self.rig.style
        sh = arm_points(style, ArmPose(0, 0, 0), side=1)["shoulder"]
        hand_len = 34.0 * style.hand_scale
        d = math.hypot(ux - sh[0], uy - sh[1]) or 1.0
        wx, wy = ux - (ux - sh[0]) / d * hand_len, uy - (uy - sh[1]) / d * hand_len
        p1, p2 = solve_arm_ik(sh, (wx, wy), style.arm_l1, style.arm_l2)
        point = ArmPose(p1, p2, phi_towards(ux - wx, uy - wy), "point")
        near, near_kind = arm_pose_at(perf.gestures, "near", t, side=1, talk=talk, point=point)
        far, _ = arm_pose_at(perf.gestures, "far", t, side=-1, talk=talk * 0.8)
        up = uy < -120
        look = ("up" if up else "right") if near_kind == "point" else "center"
        lean = -1.6 if near_kind == "point" else 0.0
        pose = CharacterPose(
            sway=1.0 * math.sin(2 * math.pi * 0.17 * t) + lean,
            breath=0.5 + 0.5 * math.sin(2 * math.pi * 0.24 * t),
            head_tilt=1.4 * math.sin(2 * math.pi * 0.13 * t + 1.0) + 1.3 * talk * math.sin(2 * math.pi * 0.5 * t),
            head_dy=3.0 * self.face.nod(t) + 2.2 * talk * max(0.0, math.sin(2 * math.pi * 2.4 * t)),
            lid=self.face.lid(t), look=look, brow=0.35 * talk, mouth="closed", near=near, far=far)
        joints = self.rig.draw(layer, pose, (ox, oy), k)
        if mirror:
            layer = ImageOps.mirror(layer)
        x0 = int(neck_x - R)
        _paste(frame, layer, x0, top)
        self._chevrons = None
        if near_kind == "point":
            tip = joints.get("near_tip") or joints.get("near_wrist")
            if tip is not None:
                fx = (2 * R - tip[0]) if mirror else tip[0]
                self._chevrons = (x0 + fx, top + tip[1], tx, ty)

    def _draw_sprite(self, frame: Image.Image, active: Any, neck_x: float, neck_y: float, k: float, t: float,
                     talk: float, mirror: bool) -> None:
        kind = active.kind if active is not None else None
        name = "point" if kind == "point" else ("gesture" if kind else ("talk" if talk > 0.15 else "idle"))
        img = self.sprites.get(name) or self.sprites["idle"]
        sc = (k / self.k_base) * (1.0 + 0.006 * math.sin(2 * math.pi * 0.24 * t))
        if abs(sc - 1.0) > 0.002:
            img = img.resize((max(1, int(img.width * sc)), max(1, int(img.height * sc))), Image.Resampling.BILINEAR)
        if mirror:
            img = ImageOps.mirror(img)
        bob = int(self.H * 0.004 * talk * max(0.0, math.sin(2 * math.pi * 2.4 * t)))
        drop = neck_y - (self.desk_y - DESK_UNITS * k)  # > 0 when the character is lowered (CTA)
        _paste(frame, img, int(neck_x - img.width / 2), int(self.desk_y + self.H * 0.06 + drop - img.height) - bob)

    def _draw_icon(self, frame: Image.Image, bi: int, t: float, lt: float) -> None:
        perf = self.tl.performance[bi]
        W, H = self.W, self.H
        ch = getattr(self, "_chevrons", None)
        if ch is not None:
            fx, fy, tx, ty = ch
            d = math.hypot(tx - fx, ty - fy) or 1.0
            ux, uy = (tx - fx) / d, (ty - fy) / d
            size = min(W, H) * 0.028
            ov = Image.new("RGBA", frame.size, (0, 0, 0, 0))
            dr = ImageDraw.Draw(ov)
            for k in range(3):
                ph = (t * 1.6 + k / 3.0) % 1.0
                cx, cy = fx + ux * (size * 1.5 + ph * min(d * 0.55, size * 7)), fy + uy * (size * 1.5 + ph * min(d * 0.55, size * 7))
                a = int(255 * math.sin(math.pi * ph))
                nx, ny = -uy, ux
                pts = [(cx - ux * size + nx * size, cy - uy * size + ny * size), (cx, cy),
                       (cx - ux * size - nx * size, cy - uy * size - ny * size)]
                dr.line(pts, fill=(*self.accent, a), width=max(3, int(size * 0.45)), joint="curve")
            frame.alpha_composite(ov)
        if perf.kind == "cta":
            return
        icon = self.icons["invoice" if perf.prop == "invoice" else perf.env]
        p = _ease_back((lt - 0.45) / 0.45)
        if p <= 0 or lt > (perf.t1 - perf.t0) - 0.15:
            return
        neck_x, neck_y, k = self._neck(bi)
        side = -1 if perf.char_x > 0.2 else 1
        cx = neck_x + side * 175 * k
        cy = neck_y - 150 * k + math.sin(t * 2.2) * H * 0.006
        sz = max(1, int(icon.width * max(0.05, p)))
        img = icon if sz == icon.width else icon.resize((sz, sz), Image.Resampling.BILINEAR)
        _paste(frame, img, int(cx - sz / 2), int(cy - sz / 2))


def _paste(frame: Image.Image, img: Image.Image, x: int, y: int) -> None:
    """alpha_composite that accepts sprites partly outside the frame."""
    W, H = frame.size
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + img.width), min(H, y + img.height)
    if x1 <= x0 or y1 <= y0:
        return
    frame.alpha_composite(img.crop((x0 - x, y0 - y, x1 - x, y1 - y)), (x0, y0))


class _Flat2DStream:
    def __init__(self, world: Flat2DWorld, bi: int) -> None:
        self.world, self.bi = world, bi

    def get(self, t: float) -> Image.Image:
        return self.world.frame(self.bi, t)

    def close(self) -> None:
        pass


def flat2d_feeder(tl: Any, character: str = "male", *, print_seconds: float = 1.5) -> SceneFeeder:
    """Background feeder for the 2D style: plans the choreography on ``tl`` and draws each scene's set and
    character; cuts are brand-coloured wipes."""
    tl.performance = plan_performance(tl, print_seconds=print_seconds)
    world = Flat2DWorld(tl, character)
    return SceneFeeder(tl, world.open, xfade=0.4, transition="wipe", accent=tuple(tl.brand.accent[:3]),
                       on_close=world.close)


__all__ = ["Flat2DWorld", "flat2d_feeder"]
