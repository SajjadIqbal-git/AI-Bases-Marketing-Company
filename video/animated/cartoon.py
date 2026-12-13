"""Cartoon / anime character explainer videos, rendered locally at $0 (Pillow + numpy + FFmpeg).

Each frame is composed in three spaces:

1. **Stage** (design units, origin = the presenter's neck base, desk top at y=190): an illustrated
   modern Riyadh office painted procedurally in the brand palette - a floor-to-ceiling window onto a
   parallax skyline (Kingdom Centre and Al Faisaliyah silhouettes), drifting anime clouds and the odd
   flock of birds, light rays with floating dust, a swaying plant, a live chart on a monitor, a brand
   credenza and the presenter's desk (laptop, dallah + finjan). Every camera shot (wide / medium /
   close-up) re-paints the static layers at its own scale so the art stays crisp.
2. **Character**: :class:`video.animated.character.CharacterRig` posed per frame by
   :mod:`video.animated.gestures` (wave, point at the panel, count on fingers, thumbs-up, explain,
   welcome) and :mod:`video.animated.lipsync` (mouth shapes from the job's real voiceover audio).
3. **Screen**: after a slow camera push-in / drift (a single crop-resize of the stage canvas), the
   per-scene text panel (planner copy), the logo badge and a progress bar are drawn crisply on top.

The layout adapts to 1:1, 9:16 and 16:9 and keeps the presenter's face/hands and the panel above the
band where bottom captions are burned in (``caption_safe``).
"""

from __future__ import annotations

import logging
import math
import random
import subprocess
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from video.animated.branding import (
    AnimatedBrandAssets,
    load_scaled_logo,
    load_weighted_font,
    mix_rgb,
    resolve_animated_brand,
    scale_rgb,
)
from video.animated.cel import Part, ellipse_pts, path, soft_blob, symmetric, vertical_gradient
from video.animated.character import ArmPose, CharacterPose, CharacterRig, arm_points, lerp_arm, phi_towards, solve_arm_ik
from video.animated.gestures import SceneBeat, arm_pose_at, plan_face, schedule_gestures
from video.animated.lipsync import analyse_voiceover
from video.animated.planner import CARTOON_CHARACTER_STYLE, CARTOON_CHARACTERS, AnimatedScene, AnimatedScenePlan, strip_url_scheme
from video.animated.renderer import (
    AnimatedCancelledError,
    AnimatedRenderError,
    AnimatedRenderResult,
    _render_line,
    _render_workers,
    _rounded_box,
    _stop,
    build_frame_pipe_command,
)
from video.animated.typography import balance_lines, contains_arabic, text_width
from video.composer import ASPECT_DIMENSIONS, _ffmpeg_timeout_seconds, _get_semaphore, check_ffmpeg_available, probe_media_file

logger = logging.getLogger("postroom.video.cartoon")

FPS = 25
OVERSCAN = 1.06
DESK_Y = 190.0  # desk top, stage units below the neck base
CROWN = 214.0  # head-wear top above the neck base (units)
VISIBLE_UNITS = CROWN + DESK_Y
CHARACTER_STYLE_KEY = CARTOON_CHARACTER_STYLE
CHARACTER_CHOICES = tuple(CARTOON_CHARACTERS)
NAVY_TEXT = (20, 43, 74)

RGB = tuple[int, int, int]


def _clamp01(v: float) -> float:
    return 0.0 if v < 0 else 1.0 if v > 1 else v


def _ease_out_cubic(p: float) -> float:
    p = _clamp01(p)
    return 1 - (1 - p) ** 3


def _ease_out_back(p: float) -> float:
    p = _clamp01(p)
    c1, c3 = 1.5, 2.5
    return 1 + c3 * (p - 1) ** 3 + c1 * (p - 1) ** 2


def _ease_in_out(p: float) -> float:
    p = _clamp01(p)
    return 4 * p**3 if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2


def resolve_character_kind(choice: str | None, *, voice_gender: str | None = None) -> str:
    """"male"/"female" are respected; "auto" follows the narrator's voice so lips and voice match."""
    c = str(choice or "auto").strip().lower()
    if c in ("male", "female"):
        return c
    g = str(voice_gender or "").strip().lower()
    return g if g in ("male", "female") else "male"


# --------------------------------------------------------------------------------------------------
# Layout per aspect
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Shot:
    name: str
    k: float  # screen px per stage unit
    anchor_x: float  # screen x of the neck base


@dataclass(frozen=True)
class CartoonLayout:
    W: int
    H: int
    vertical: bool
    wide: bool
    desk_y: float  # screen y of the desk top (captions sit below it)
    panel_box: tuple[float, float, float, float]  # x0, y0, x1, y1 (screen px; content may be shorter)
    shots: dict[str, Shot]
    logo_xy: tuple[float, float]
    logo_h: float
    logo_align: str  # "right" | "center"
    caption_safe: bool

    def neck_y(self, shot: Shot) -> float:
        return self.desk_y - DESK_Y * shot.k


def compute_layout(W: int, H: int, *, caption_safe: bool) -> CartoonLayout:
    vertical = H > W * 1.2
    wide = W > H * 1.2
    if vertical:
        desk = H * (0.70 if caption_safe else 0.80)
        panel = (W * 0.06, H * 0.08, W * 0.94, H * 0.315)
        crown = H * 0.335
        k = (desk - crown) / VISIBLE_UNITS
        shots = {"medium": Shot("medium", k, W * 0.5), "close": Shot("close", k * 1.07, W * 0.47),
                 "wide": Shot("wide", k * 0.86, W * 0.53)}
        return CartoonLayout(W, H, True, False, desk, panel, shots, (W * 0.5, H * 0.018), H * 0.036, "center", caption_safe)
    desk = H * (0.665 if caption_safe else 0.78)
    crown = H * (0.10 if not wide else 0.085)
    k = (desk - crown) / VISIBLE_UNITS
    ax = W * (0.27 if wide else 0.29)
    panel = (W * (0.49 if wide else 0.535), H * 0.13, W * (0.935 if wide else 0.955), desk - H * 0.045)
    # Close-up zoom is capped so the head-wear never leaves the top of the frame.
    k_close = min(k * 1.15, (desk - H * 0.025) / VISIBLE_UNITS)
    shots = {"medium": Shot("medium", k, ax), "close": Shot("close", k_close, ax - W * 0.01),
             "wide": Shot("wide", k * 0.84, ax + W * 0.012)}
    return CartoonLayout(W, H, False, wide, desk, panel, shots, (W * 0.955, H * 0.032), H * 0.06, "right", caption_safe)


def shot_for_scene(index: int, scene: AnimatedScene, n: int) -> str:
    if scene.layout == "cta":
        return "wide"
    if index == 0 or scene.bullets:
        return "medium"
    return ("close", "wide", "medium")[(index - 1) % 3]


def bullet_offsets(n: int, duration: float) -> tuple[float, ...]:
    """Scene-relative seconds at which each bullet pops in."""
    if n <= 0:
        return ()
    step = min(0.62, max(0.35, (duration - 1.6) / max(1, n)))
    return tuple(round(0.95 + i * step, 3) for i in range(n))


# --------------------------------------------------------------------------------------------------
# Backdrop: an illustrated Riyadh office per camera shot
# --------------------------------------------------------------------------------------------------


@dataclass
class _Cloud:
    img: Image.Image
    x: float  # canvas px at t=0
    y: float
    speed: float  # px / s


class Backdrop:
    """Static paint + animated layers for one camera shot, on the overscanned stage canvas."""

    def __init__(self, Wc: int, Hc: int, kc: float, origin: tuple[float, float], brand: AnimatedBrandAssets, *, seed: int = 3):
        self.Wc, self.Hc, self.kc, self.ox, self.oy = Wc, Hc, kc, origin[0], origin[1]
        self.brand = brand
        self.navy = brand.bg_top
        self.teal = brand.accent
        self.rng = random.Random(seed)
        t0 = time.perf_counter()
        self._paint_room()
        self._paint_window_layers()
        self._paint_props()
        self._paint_desk()
        logger.debug("Backdrop painted in %.2fs", time.perf_counter() - t0)

    # -- coordinate helpers
    def X(self, x: float) -> float:
        return self.ox + x * self.kc

    def Y(self, y: float) -> float:
        return self.oy + y * self.kc

    def R(self, x0: float, y0: float, x1: float, y1: float, ss: float = 1.0) -> list[float]:
        return [self.X(x0) * ss, self.Y(y0) * ss, self.X(x1) * ss, self.Y(y1) * ss]

    # -- static room (wall, window frame, credenza, plants' pots)
    def _paint_room(self) -> None:
        Wc, Hc, ss = self.Wc, self.Hc, 2
        wall = vertical_gradient(Wc * ss, Hc * ss, [(0.0, (236, 240, 246)), (1.0, (214, 222, 234))])
        d = ImageDraw.Draw(wall)
        navy, teal = self.navy, self.teal
        frame = scale_rgb(navy, 1.0)
        # ceiling + light strips
        d.rectangle(self.R(-3000, -3000, 3000, -660, ss), fill=(244, 246, 250))
        d.rectangle(self.R(-3000, -662, 3000, -650, ss), fill=(222, 228, 238))
        # window (frame + panes)
        win = (-640.0, -630.0, 660.0, 150.0)
        d.rectangle(self.R(*win, ss), fill=frame)
        xs = [(-624, -338), (-322, 332), (348, 644)]
        ys = [(-614, -372), (-356, 134)]
        self.panes = [(a, b, c, e) for a, b in xs for c, e in ys]
        for a, b, c, e in self.panes:
            d.rectangle(self.R(a, c, b, e, ss), fill=(160, 200, 230))
        d.rectangle(self.R(-660, 150, 680, 168, ss), fill=(240, 242, 246))
        d.rectangle(self.R(-660, 166, 680, 172, ss), fill=(200, 208, 220))
        # wall art: framed certificates beside the window
        for cx in (-860.0, 880.0):
            d.rectangle(self.R(cx - 70, -420, cx + 70, -240, ss), fill=frame)
            d.rectangle(self.R(cx - 60, -410, cx + 60, -250, ss), fill=(250, 248, 242))
            d.rectangle(self.R(cx - 40, -380, cx + 40, -372, ss), fill=mix_rgb(teal, (250, 248, 242), 0.3))
            for j in range(4):
                d.rectangle(self.R(cx - 44, -350 + j * 18, cx + 44, -346 + j * 18, ss), fill=(200, 204, 214))
            d.ellipse(self.R(cx + 16, -296, cx + 40, -272, ss), fill=(212, 172, 82))
        # credenza behind the presenter
        body = mix_rgb(navy, (255, 255, 255), 0.12)
        d.rectangle(self.R(-620, 104, 640, 118, ss), fill=(244, 238, 228))
        d.rectangle(self.R(-620, 116, 640, 122, ss), fill=(210, 200, 186))
        d.rectangle(self.R(-600, 122, 620, 420, ss), fill=body)
        for x in (-300, 0, 310):
            d.rectangle(self.R(x - 2, 128, x + 2, 420, ss), fill=scale_rgb(body, 0.8))
        for x in (-320, -280, -20, 20, 290, 330):
            d.rounded_rectangle(self.R(x - 3, 150, x + 3, 196, ss), radius=4 * ss, fill=teal)
        # binders on the credenza
        cols = [teal, navy, (246, 246, 248), scale_rgb(teal, 0.7), (224, 206, 170), mix_rgb(navy, (255, 255, 255), 0.25)]
        x = -585.0
        for i, c in enumerate(cols):
            h = 74 + (i * 7) % 13
            d.rectangle(self.R(x, 104 - h, x + 19, 104, ss), fill=c, outline=(40, 46, 60), width=max(1, int(1.2 * self.kc * ss)))
            d.rectangle(self.R(x + 4, 104 - h + 14, x + 15, 104 - h + 30, ss), fill=(250, 250, 252))
            x += 20
        # small succulent
        d.polygon([(self.X(-420) * ss, self.Y(104) * ss), (self.X(-450) * ss, self.Y(104) * ss),
                   (self.X(-455) * ss, self.Y(76) * ss), (self.X(-415) * ss, self.Y(76) * ss)], fill=(232, 226, 214))
        for a in (-50, -20, 10, 40):
            ang = math.radians(a)
            cx_, cy_ = -435 + 16 * math.sin(ang), 70 - 14 * math.cos(ang)
            d.ellipse(self.R(cx_ - 7, cy_ - 11, cx_ + 7, cy_ + 11, ss), fill=(86, 160, 118))
        self.room = wall.resize((Wc, Hc), Image.Resampling.LANCZOS)
        # glass mask (full canvas) + bbox
        gm = Image.new("L", (Wc * ss, Hc * ss), 0)
        gd = ImageDraw.Draw(gm)
        for a, b, c, e in self.panes:
            gd.rectangle(self.R(a, c, b, e, ss), fill=255)
        gm = gm.resize((Wc, Hc), Image.Resampling.LANCZOS)
        bb = gm.getbbox()
        self.glass_box = bb or (0, 0, 1, 1)
        self.glass_mask = gm.crop(self.glass_box)

    # -- sky, clouds, skyline (window layers)
    def _paint_window_layers(self) -> None:
        x0, y0, x1, y1 = self.glass_box
        gw, gh = max(2, x1 - x0), max(2, y1 - y0)
        horizon = (self.Y(100) - y0) / gh
        self.sky = vertical_gradient(gw, gh, [(0.0, (88, 164, 224)), (max(0.05, horizon - 0.25), (148, 202, 238)),
                                              (max(0.1, horizon - 0.02), (240, 228, 206)), (1.0, (246, 232, 210))])
        sun = soft_blob(int(gw * 0.7), int(gw * 0.7), (255, 246, 214), 150, power=1.4)
        self.sky.paste(sun, (int(-gw * 0.25), int(-gw * 0.3)), sun)
        kc = self.kc
        self.clouds: list[_Cloud] = []
        rng = self.rng
        for i in range(6):
            w = rng.uniform(170, 300) * kc
            img = self._cloud(int(w), int(w * rng.uniform(0.38, 0.5)))
            self.clouds.append(_Cloud(img, rng.uniform(-0.3, 1.0) * gw, rng.uniform(0.02, 0.42) * gh * (1.0 if i % 2 else 0.8),
                                      rng.uniform(7, 15) * kc))
        # parallax skyline strips (wider than the glass so they can slide)
        self.pad = int(gw * 0.08) + 4
        self.layers: list[tuple[Image.Image, float]] = []
        base_y = self.Y(120) - y0
        self.layers.append((self._skyline(gw + 2 * self.pad, gh, base_y, (190, 208, 228), seed=1, tall=(120, 250), landmarks=False), 0.75))
        self.layers.append((self._skyline(gw + 2 * self.pad, gh, base_y, (138, 166, 200), seed=2, tall=(90, 200), landmarks=True), 0.55))
        self.layers.append((self._skyline(gw + 2 * self.pad, gh, base_y, (104, 134, 172), seed=3, tall=(50, 140), landmarks=False,
                                          windows=True), 0.35))
        # glass reflections
        ov = Image.new("RGBA", (gw, gh), (255, 255, 255, 0))
        od = ImageDraw.Draw(ov)
        for fx, wdt in ((0.18, 0.06), (0.26, 0.02), (0.68, 0.05)):
            xa = fx * gw
            od.polygon([(xa, 0), (xa + wdt * gw, 0), (xa + wdt * gw - gh * 0.5, gh), (xa - gh * 0.5, gh)], fill=(255, 255, 255, 26))
        self.glass_overlay = ov.filter(ImageFilter.GaussianBlur(max(1, gw * 0.004)))

    def _cloud(self, w: int, h: int) -> Image.Image:
        ss = 2
        m = Image.new("L", (w * ss, h * ss), 0)
        d = ImageDraw.Draw(m)
        rng = self.rng
        W2, H2 = w * ss, h * ss
        d.rounded_rectangle([W2 * 0.05, H2 * 0.55, W2 * 0.95, H2 * 0.95], radius=int(H2 * 0.2), fill=255)
        for _ in range(6):
            r = rng.uniform(0.22, 0.4) * H2 * 1.4
            cx = rng.uniform(0.2, 0.8) * W2
            cy = rng.uniform(0.35, 0.6) * H2
            d.ellipse([cx - r, cy - r, cx + r, min(H2 * 0.95, cy + r)], fill=255)
        m = m.resize((w, h), Image.Resampling.LANCZOS)
        col = vertical_gradient(w, h, [(0.0, (255, 255, 255)), (0.55, (250, 252, 255)), (1.0, (206, 222, 240))]).convert("RGBA")
        col.putalpha(m.point(lambda v: int(v * 0.95)))
        return col

    def _skyline(self, w: int, h: int, base_y: float, color: RGB, *, seed: int, tall: tuple[int, int], landmarks: bool,
                 windows: bool = False) -> Image.Image:
        ss = 2
        rng = random.Random(seed * 101)
        m = Image.new("L", (w * ss, h * ss), 0)
        d = ImageDraw.Draw(m)
        kc = self.kc * ss
        by = base_y * ss
        x = -rng.uniform(0, 60) * kc
        rects: list[tuple[float, float, float, float]] = []
        while x < w * ss:
            bw = rng.uniform(40, 95) * kc
            bh = rng.uniform(*tall) * kc
            d.rectangle([x, by - bh, x + bw, by + 40 * kc], fill=255)
            if rng.random() < 0.35:  # stepped / antenna tops
                d.rectangle([x + bw * 0.25, by - bh - 18 * kc, x + bw * 0.75, by - bh], fill=255)
            if rng.random() < 0.2:
                d.rectangle([x + bw * 0.48, by - bh - 46 * kc, x + bw * 0.52, by - bh], fill=255)
            rects.append((x, by - bh, x + bw, by))
            x += bw + rng.uniform(-6, 18) * kc
        if landmarks:
            # Kingdom Centre: tapering tower with a parabolic opening and sky bridge at the top
            cx = (self.X(250) - self.glass_box[0] + self.pad) * ss
            hb, top = by, by - 470 * kc
            m2 = Image.new("L", m.size, 0)
            d2 = ImageDraw.Draw(m2)
            d2.polygon([(cx - 50 * kc, hb), (cx + 50 * kc, hb), (cx + 30 * kc, top), (cx - 30 * kc, top)], fill=255)
            hole = [(cx + 22 * math.cos(math.pi * i / 30) * kc, top + 120 * kc * (1 - math.sin(math.pi * i / 30) ** 0.5)
                     - 0 * kc) for i in range(31)]
            d2.polygon([(cx - 23 * kc, top), (cx + 23 * kc, top)] + list(reversed(hole))[1:-1], fill=0)
            d2.rectangle([cx - 24 * kc, top + 34 * kc, cx + 24 * kc, top + 40 * kc], fill=255)
            m.paste(255, (0, 0), m2)
            # Al Faisaliyah: slim pyramid with a golden sphere and spire
            fx = (self.X(-430) - self.glass_box[0] + self.pad) * ss
            ftop = by - 380 * kc
            d.polygon([(fx - 46 * kc, hb), (fx + 46 * kc, hb), (fx + 4 * kc, ftop), (fx - 4 * kc, ftop)], fill=255)
            d.rectangle([fx - 1.5 * kc, ftop - 60 * kc, fx + 1.5 * kc, ftop], fill=255)
            self._sphere = (fx / ss, (ftop + 70 * kc) / ss, 15 * kc / ss)
        img = Image.new("RGBA", (w * ss, h * ss), (*color, 0))
        img.putalpha(m)
        if windows:
            wd = ImageDraw.Draw(img)
            lite = mix_rgb(color, (255, 255, 255), 0.18)
            for (a, b, c, e) in rects:
                yy = b + 10 * kc
                while yy < e - 6 * kc:
                    wd.rectangle([a + 6 * kc, yy, c - 6 * kc, yy + 2.2 * kc], fill=(*lite, 255))
                    yy += 12 * kc
            img.putalpha(m)
        out = img.resize((w, h), Image.Resampling.LANCZOS)
        if landmarks and hasattr(self, "_sphere"):
            sx, sy, sr = self._sphere
            sd = ImageDraw.Draw(out)
            sd.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(234, 204, 130, 255))
            sd.ellipse([sx - sr * 0.5, sy - sr * 0.6, sx - sr * 0.05, sy - sr * 0.15], fill=(250, 236, 190, 255))
        return out

    # -- animated props
    def _paint_props(self) -> None:
        kc = self.kc
        # floor plants (sway) beside the window
        self.plants: list[tuple[Image.Image, tuple[float, float], tuple[float, float], float]] = []
        for px_, flip, ph in ((-800.0, False, 0.0), (830.0, True, 1.7)):
            img, piv = _plant_sprite(kc, self.teal, flip)
            self.plants.append((img, piv, (self.X(px_), self.Y(260)), ph))
        # light rays from the window (static sprite, alpha breathes)
        rays = Image.new("L", (self.Wc, self.Hc), 0)
        rd = ImageDraw.Draw(rays)
        for x_top, wdt, a in ((-560, 140, 70), (-330, 90, 55), (-120, 160, 46)):
            rd.polygon([(self.X(x_top), self.Y(-620)), (self.X(x_top + wdt), self.Y(-620)),
                        (self.X(x_top + wdt + 520), self.Y(400)), (self.X(x_top + 400), self.Y(400))], fill=a)
        rays = rays.filter(ImageFilter.GaussianBlur(max(2, 26 * kc)))
        bb = rays.getbbox() or (0, 0, 1, 1)
        self.ray_pos = (bb[0], bb[1])
        ray_a = rays.crop(bb)
        self.ray_levels = []
        for lv in range(6):
            f = 0.55 + 0.09 * lv
            spr = Image.new("RGBA", ray_a.size, (255, 246, 222, 0))
            spr.putalpha(ray_a.point(lambda v, f=f: int(v * f)))
            self.ray_levels.append(spr)
        self.ray_bbox = bb
        rng = random.Random(9)
        self.motes = [(rng.uniform(bb[0], bb[2]), rng.uniform(bb[1], bb[3]), rng.uniform(0.5, 1.4), rng.uniform(0, 6.28))
                      for _ in range(22)]
        self.mote = soft_blob(max(3, int(5 * kc)), max(3, int(5 * kc)), (255, 252, 236), 200)
        # monitor on the credenza (screen animated)
        self.monitor = self.R(392, 4, 552, 92)

    def _paint_desk(self) -> None:
        """Foreground desk (drawn over the presenter) with props; RGBA from y=-110 units downward."""
        kc, Wc, Hc = self.kc, self.Wc, self.Hc
        top_u = -120.0
        y_top = int(max(0, self.Y(top_u)))
        h = Hc - y_top
        ss = 2
        img = Image.new("RGBA", (Wc * ss, h * ss), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)

        def R(x0, y0, x1, y1):
            return [self.X(x0) * ss, (self.Y(y0) - y_top) * ss, self.X(x1) * ss, (self.Y(y1) - y_top) * ss]

        front_y = DESK_Y + 44
        front = vertical_gradient(Wc * ss, max(2, int((Hc - self.Y(front_y)) * ss) + 2),
                                  [(0.0, mix_rgb(self.navy, (255, 255, 255), 0.1)), (0.25, self.navy),
                                   (1.0, scale_rgb(self.navy, 0.6))]).convert("RGBA")
        img.paste(front, (0, int((self.Y(front_y) - y_top) * ss)))
        top = vertical_gradient(Wc * ss, max(2, int(46 * kc * ss)), [(0.0, (236, 228, 216)), (1.0, (250, 246, 238))]).convert("RGBA")
        img.paste(top, (0, int((self.Y(DESK_Y - 4) - y_top) * ss)))
        d.rectangle(R(-3000, DESK_Y - 5, 3000, DESK_Y - 3), fill=(206, 196, 182, 255))
        d.rectangle(R(-3000, front_y - 3, 3000, front_y + 2), fill=(255, 252, 246, 255))
        d.rectangle(R(-3000, front_y + 20, 3000, front_y + 26), fill=(*self.teal, 255))
        for x in range(-2600, 2700, 300):
            d.rectangle(R(x - 1.2, front_y + 28, x + 1.2, 3000), fill=(*mix_rgb(self.navy, (255, 255, 255), 0.12), 255))
        # documents on the desk: a teal folder with a report sheet (perspective-skewed)
        def quad(pts, fill):
            d.polygon([(self.X(x) * ss, (self.Y(y) - y_top) * ss) for x, y in pts], fill=fill,
                      outline=(50, 56, 70, 255), width=max(1, int(1.3 * kc * ss)))
        quad([(30, 198), (150, 198), (162, 228), (24, 228)], (*self.teal, 255))
        quad([(44, 194), (146, 196), (154, 224), (40, 222)], (252, 252, 250, 255))
        for j in range(4):
            yy = 201 + j * 5.5
            d.line([(self.X(54 + j * 0.6) * ss, (self.Y(yy) - y_top) * ss), (self.X(128 + j * 1.2) * ss, (self.Y(yy) - y_top) * ss)],
                   fill=(176, 186, 204, 255), width=max(1, int(1.4 * kc * ss)))
        img = img.resize((Wc, h), Image.Resampling.LANCZOS)
        # contact shadow of the presenter on the desk top
        sh = soft_blob(int(300 * kc), int(26 * kc), (60, 50, 40), 70)
        img.alpha_composite(sh, (int(self.X(-150)), int(self.Y(DESK_Y - 6) - y_top)))
        # props drawn with the same cel style as the presenter
        for sprite_fn, x_u in ((_laptop_sprite, -205.0), (_dallah_sprite, 205.0)):
            spr, piv = sprite_fn(kc, self.navy, self.teal)
            dx, dy = int(round(self.X(x_u) - piv[0])), int(round(self.Y(DESK_Y) - y_top - piv[1]))
            tmp = Image.new("RGBA", img.size, (0, 0, 0, 0))
            tmp.paste(spr, (dx, dy))
            img.alpha_composite(tmp)
        self.desk = img
        self.desk_y0 = y_top

    # -- per frame
    def render_back(self, t: float, cam_dx: float) -> Image.Image:
        canvas = self.room.copy()
        x0, y0, x1, y1 = self.glass_box
        gw, gh = x1 - x0, y1 - y0
        win = self.sky.copy()
        for c in self.clouds:
            span = gw + c.img.width
            x = (c.x + c.speed * t) % span - c.img.width
            win.paste(c.img, (int(x), int(c.y)), c.img)
        # birds: a small flock crossing every ~11 s
        cyc = t % 11.0
        if cyc < 6.0:
            bd = ImageDraw.Draw(win)
            bx = -0.1 * gw + cyc / 6.0 * gw * 1.2
            by = gh * 0.18 + math.sin(t * 0.7) * gh * 0.02
            for j, (ox, oy) in enumerate(((0, 0), (-22, 10), (-40, -6), (-60, 14))):
                flap = math.sin(t * 9 + j) * 4 * self.kc
                s = 6 * self.kc
                px_, py_ = bx + ox * self.kc, by + oy * self.kc
                bd.line([(px_ - s, py_ - flap), (px_, py_), (px_ + s, py_ - flap)], fill=(70, 90, 120), width=max(1, int(1.4 * self.kc)))
        for img, f in self.layers:
            off = -self.pad + int(round(cam_dx * f))
            win.paste(img, (off, 0), img)
        win.paste(self.glass_overlay, (0, 0), self.glass_overlay)
        canvas.paste(win, (x0, y0), self.glass_mask)
        # monitor screen: live bar chart
        m = self.monitor
        d = ImageDraw.Draw(canvas)
        d.rectangle([m[0] - 5 * self.kc, m[1] - 5 * self.kc, m[2] + 5 * self.kc, m[3] + 5 * self.kc], fill=(30, 34, 44))
        d.rectangle([m[0] + 20 * self.kc, m[3] + 5 * self.kc, m[0] + 100 * self.kc + 40 * self.kc, m[3] + 12 * self.kc], fill=(60, 66, 80))
        glow = 0.5 + 0.5 * math.sin(t * 1.3)
        d.rectangle(m, fill=mix_rgb((26, 44, 74), (34, 62, 100), glow))
        n = 6
        bw = (m[2] - m[0]) / (n * 1.6)
        for j in range(n):
            hgt = (0.3 + 0.55 * (0.5 + 0.5 * math.sin(t * 1.6 + j * 0.9))) * (m[3] - m[1]) * 0.8
            xa = m[0] + bw * 0.6 + j * bw * 1.6
            d.rectangle([xa, m[3] - 4 * self.kc - hgt, xa + bw, m[3] - 4 * self.kc], fill=self.teal if j % 2 else (120, 200, 230))
        pts = [(m[0] + (m[2] - m[0]) * (j / 7), m[1] + (m[3] - m[1]) * (0.45 - 0.3 * math.sin(t + j * 0.8) * (j / 7))) for j in range(8)]
        d.line(pts, fill=(255, 220, 120), width=max(1, int(1.5 * self.kc)))
        # plants (gentle sway)
        for img, piv, pos, ph in self.plants:
            ang = 1.6 * math.sin(t * 0.9 + ph) + 0.6 * math.sin(t * 2.3 + ph)
            from video.animated.cel import paste_at, rotate_about

            rimg, rpiv = rotate_about(img, piv, ang)
            paste_at(canvas, rimg, rpiv, pos)
        # light rays + dust
        lv = int((0.5 + 0.5 * math.sin(t * 0.8)) * 5.99)
        ray = self.ray_levels[lv]
        canvas.paste(ray, self.ray_pos, ray)
        bb = self.ray_bbox
        for mx, my, sp, ph in self.motes:
            x = bb[0] + (mx - bb[0] + t * sp * 9 * self.kc) % max(1, bb[2] - bb[0])
            y = bb[1] + (my - bb[1] - t * sp * 6 * self.kc + 12 * self.kc * math.sin(t * 0.7 + ph)) % max(1, bb[3] - bb[1])
            canvas.paste(self.mote, (int(x), int(y)), self.mote)
        return canvas

    def render_front(self, canvas: Image.Image) -> None:
        canvas.paste(self.desk, (0, self.desk_y0), self.desk)


def _plant_sprite(kc: float, teal: RGB, flip: bool) -> tuple[Image.Image, tuple[float, float]]:
    """Potted monstera-style plant (pivot = top of the pot)."""
    p = Part((-130.0, -420.0, 130.0, 110.0), kc, ss=2, base=(70, 150, 105))
    leaves = []
    rng = random.Random(5 if flip else 6)
    for i in range(9):
        ang = -70 + i * 17 + rng.uniform(-6, 6)
        ln = rng.uniform(220, 360)
        a = math.radians(ang)
        tip = (ln * math.sin(a) * 0.55, -ln * math.cos(a))
        leaves.append((ang, tip, ln))
    for ang, tip, ln in sorted(leaves, key=lambda v: -v[2]):
        p.line([(0, 0), (tip[0] * 0.8, tip[1] * 0.8)], (60, 110, 70), 3.0, add=True)
        col = (70, 156, 106) if rng.random() < 0.5 else (54, 132, 92)
        lm = p.shape(ellipse_pts(tip[0], tip[1], 34, 58, 40, rot_deg=ang * 0.55), col, stroke=(36, 70, 50), stroke_w=1.6)
        p.line([(tip[0] - 20 * math.sin(math.radians(ang * 0.55)), tip[1] + 50), (tip[0], tip[1] - 40)], (120, 190, 140), 1.2, clip=lm)
    pot = [(-58, 0), (58, 0), (46, 105), (-46, 105)]
    pm = p.shape(pot, teal, stroke=(30, 40, 50), stroke_w=1.6)
    p.shade([(20, 0), (58, 0), (46, 105), (14, 105)], (200, 210, 215), clip=pm)
    p.shape([(-62, -8), (62, -8), (62, 6), (-62, 6)], mix_rgb(teal, (255, 255, 255), 0.25), stroke=(30, 40, 50), stroke_w=1.4)
    img = p.finish((36, 56, 50), 2.2)
    if flip:
        from PIL import ImageOps

        img = ImageOps.mirror(img)
    return img, (130.0 * kc, 420.0 * kc)


def _laptop_sprite(kc: float, navy: RGB, teal: RGB) -> tuple[Image.Image, tuple[float, float]]:
    p = Part((-70.0, -90.0, 70.0, 6.0), kc, ss=2, base=(206, 212, 222))
    lid = path((-56, -84), ((56, -84),), ((60, -6),), ((-60, -6),))
    lm = p.shape(lid, (210, 216, 226), stroke=(60, 66, 80), stroke_w=1.4)
    p.shade([(10, -90), (70, -90), (70, 0), (16, 0)], (220, 224, 236), clip=lm)
    p.ellipse(0, -46, 9, 9, teal, add=False, clip=lm)
    p.shape([(-66, -6), (66, -6), (70, 2), (-70, 2)], (176, 184, 198), stroke=(60, 66, 80), stroke_w=1.2)
    return p.finish((40, 44, 56), 2.0), (70.0 * kc, 90.0 * kc)


def _dallah_sprite(kc: float, navy: RGB, teal: RGB) -> tuple[Image.Image, tuple[float, float]]:
    """Arabic coffee pot (dallah) with a small finjan cup - a warm Saudi hospitality detail."""
    gold, line = (214, 172, 82), (92, 64, 30)
    p = Part((-70.0, -110.0, 80.0, 6.0), kc, ss=2, base=gold)
    body = symmetric(path((0, 0), ((16, 0),), ((24, -6), (24, -24), (12, -38)), ((8, -46), (8, -52), (14, -60)),
                          ((18, -64),), ((10, -76), (4, -80), (0, -82))))
    spout = path((12, -36), ((30, -44), (40, -70), (52, -92)), ((54, -88),), ((44, -66), (36, -40), (16, -28)))
    p.shape(spout, gold, stroke=line, stroke_w=1.2)
    bm = p.shape(body, gold, stroke=line, stroke_w=1.3)
    p.shade([(6, -90), (30, -90), (30, 4), (8, 4)], (214, 190, 150), clip=bm)
    p.light([(-14, -30), (-9, -30), (-9, -8), (-14, -8)], (252, 236, 186), 0.9, clip=bm)
    p.ellipse(0, -88, 4.5, 4.5, gold, add=True)
    p.line(path((-12, -54), ((-30, -50), (-30, -20), (-18, -10))), line, 3.0, add=True)
    p.line(path((-12, -54), ((-30, -50), (-30, -20), (-18, -10))), (226, 186, 100), 1.4)
    # finjan on a saucer
    p.shape(ellipse_pts(52, -1, 14, 3.5), (246, 244, 240), stroke=line, stroke_w=1.0)
    cup = [(44, -16), (60, -16), (57, -3), (47, -3)]
    cm = p.shape(cup, (250, 250, 248), stroke=line, stroke_w=1.1)
    p.shape([(44, -16), (60, -16), (59.4, -13), (44.6, -13)], gold, add=False, clip=cm)
    return p.finish((70, 50, 30), 1.8), (70.0 * kc, 110.0 * kc)


# --------------------------------------------------------------------------------------------------
# Text panel (screen space)
# --------------------------------------------------------------------------------------------------


@dataclass
class _El:
    img: Image.Image
    x: int
    y: int
    at: float  # scene-relative appear time
    kind: str = "rise"  # "rise" | "pop"


@dataclass
class TextPanel:
    x: int
    y: int
    card: Image.Image  # includes shadow padding
    pad: int
    w: int
    h: int
    elements: list[_El] = field(default_factory=list)
    settled: Image.Image | None = None
    settle_at: float = 0.0
    target: tuple[float, float] = (0.0, 0.0)  # where the presenter points (screen px)

    def build_settled(self) -> None:
        img = self.card.copy()
        for el in self.elements:
            img.alpha_composite(el.img, (el.x + self.pad, el.y + self.pad))
        self.settled = img
        self.settle_at = max([0.6] + [el.at + 0.4 for el in self.elements])


def _wrap(text: str, font: Any, max_w: float, max_lines: int) -> list[str]:
    lines = balance_lines(text, font, max_w) if text else []
    return lines[:max_lines]


def build_panel(scene: AnimatedScene, brand: AnimatedBrandAssets, layout: CartoonLayout, *, bullet_at: tuple[float, ...]) -> TextPanel:
    """Build the scene's text card, shrinking the type until all of it fits the panel box."""
    scale = 1.0
    while True:
        panel, fits = _build_panel(scene, brand, layout, bullet_at=bullet_at, scale=scale)
        if fits or scale < 0.55:
            return panel
        scale *= 0.92


def _build_panel(scene: AnimatedScene, brand: AnimatedBrandAssets, layout: CartoonLayout, *, bullet_at: tuple[float, ...],
                 scale: float) -> tuple[TextPanel, bool]:
    W, H = layout.W, layout.H
    bx0, by0, bx1, by1 = layout.panel_box
    pw = int(bx1 - bx0)
    navy, teal = NAVY_TEXT, brand.accent
    chip_bg = scale_rgb(teal, 0.78)
    arabic = contains_arabic(scene.headline)
    if layout.vertical:
        unit = min(pw / 10.5, H / 21.0) * scale
    elif layout.wide:
        unit = min(pw / 9.0, H / 12.5) * scale
    else:
        unit = min(pw / 10.0, H / 15.0) * scale
    padx = int(unit * 0.62)
    pady = int(unit * 0.6)
    inner = pw - 2 * padx
    els: list[_El] = []
    y = pady + int(unit * 0.25)
    max_h = by1 - by0

    def add(img: Image.Image, at: float, kind: str = "rise", x: int | None = None) -> None:
        nonlocal y
        xx = padx if x is None else x
        if arabic and x is None:
            xx = pw - padx - img.width
        els.append(_El(img, xx, y, at, kind))
        y += img.height

    if scene.layout == "cta":
        if brand.logo_path is not None:
            try:
                logo = load_scaled_logo(brand.logo_path, int(inner * 0.8), int(unit * 1.5))
                els.append(_El(logo, (pw - logo.width) // 2, y, 0.25, "pop"))
                y += logo.height + int(unit * 0.35)
            except OSError:
                pass
    kicker = scene.kicker if scene.layout != "cta" else ""
    if scene.number:
        kicker = f"{scene.number}"
    if kicker:
        font = load_weighted_font(int(unit * 0.34), weight="bold", arabic=arabic)
        label = kicker if arabic else kicker.upper()
        line = _render_line(label, font, (255, 255, 255), tracking=0.0 if arabic else 0.1)
        chip = Image.new("RGBA", (line.width + int(unit * 0.6), line.height + int(unit * 0.26)), (0, 0, 0, 0))
        ImageDraw.Draw(chip).rounded_rectangle([0, 0, chip.width - 1, chip.height - 1], radius=chip.height // 2, fill=(*chip_bg, 255))
        chip.alpha_composite(line, (int(unit * 0.3), int(unit * 0.13)))
        add(chip, 0.3, "pop")
        y += int(unit * 0.3)
    # headline
    base = unit * (0.92 if scene.layout != "stat" else 1.25)
    size = base
    while True:
        hf = load_weighted_font(int(size), weight="bold" if arabic else "display", arabic=arabic)
        lines = balance_lines(scene.headline, hf, inner)
        if (len(lines) <= 3 and all(text_width(hf, ln) <= inner for ln in lines)) or size < base * 0.55:
            break
        size *= 0.92
    for j, ln in enumerate(lines[:3]):
        img = _render_line(ln, hf, navy, highlight=scene.highlight, accent=scale_rgb(teal, 0.92))
        if scene.layout == "cta":
            els.append(_El(img, (pw - img.width) // 2, y, 0.4 + j * 0.09))
            y += img.height
        else:
            add(img, 0.38 + j * 0.09)
    y += int(unit * 0.12)
    # accent rule under the headline
    rule = Image.new("RGBA", (int(unit * 1.4), max(3, int(unit * 0.08))), (*teal, 255))
    if scene.layout == "cta":
        els.append(_El(rule, (pw - rule.width) // 2, y, 0.6, "pop"))
    else:
        add(rule, 0.6, "pop")
    y += int(unit * 0.3)
    if scene.subtext and scene.layout != "cta":
        sf = load_weighted_font(int(unit * 0.44), weight="regular", arabic=arabic)
        for j, ln in enumerate(_wrap(scene.subtext, sf, inner, 3)):
            add(_render_line(ln, sf, (70, 84, 104)), 0.75 + j * 0.08)
        y += int(unit * 0.2)
    if scene.bullets:
        bf = load_weighted_font(int(unit * (0.56 if layout.vertical else 0.5)), weight="semibold", arabic=arabic)
        r = int(unit * 0.3)
        for j, b in enumerate(scene.bullets[:4]):
            txt = _wrap(b, bf, inner - r * 3, 2)
            lines_img = [_render_line(t_, bf, navy) for t_ in txt]
            rh = max(2 * r, sum(li.height for li in lines_img))
            row = Image.new("RGBA", (inner, rh + int(unit * 0.22)), (0, 0, 0, 0))
            dr = ImageDraw.Draw(row)
            cy = rh // 2 if len(lines_img) > 1 else lines_img[0].height // 2 + 1
            cx = r if not arabic else inner - r
            dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*teal, 255))
            dr.line([(cx - r * 0.45, cy + r * 0.02), (cx - r * 0.1, cy + r * 0.38), (cx + r * 0.5, cy - r * 0.35)],
                    fill=(255, 255, 255, 255), width=max(2, int(r * 0.28)), joint="curve")
            yy = 0
            for li in lines_img:
                row.alpha_composite(li, (r * 3 if not arabic else inner - r * 3 - li.width, yy))
                yy += li.height
            add(row, bullet_at[j] if j < len(bullet_at) else 1.0 + j * 0.5, "pop", x=padx)
    if scene.layout == "cta":
        site = strip_url_scheme(brand.brand.website or "") or scene.cta
        if site:
            y += int(unit * 0.1)
            f = load_weighted_font(int(unit * 0.46), weight="bold", arabic=False)
            line = _render_line(site, f, (255, 255, 255))
            bw, bh = line.width + int(unit * 1.2), line.height + int(unit * 0.5)
            btn = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
            ImageDraw.Draw(btn).rounded_rectangle([0, 0, bw - 1, bh - 1], radius=bh // 2, fill=(*chip_bg, 255))
            btn.alpha_composite(line, (int(unit * 0.6), int(unit * 0.22)))
            els.append(_El(btn, (pw - bw) // 2, y, 0.9, "pop"))
            y += bh
    fits = y + pady <= max_h
    ph = min(int(max_h), y + pady)
    card, pad = _rounded_box(pw, ph, radius=int(unit * 0.45), fill=(255, 255, 255, 246), shadow=True)
    # teal accent strip along the top edge (clipped to the card's rounded corners)
    strip = Image.new("L", card.size, 0)
    ImageDraw.Draw(strip).rounded_rectangle([pad, pad, pad + pw - 1, pad + ph - 1], radius=int(unit * 0.45), fill=255)
    top_band = Image.new("L", card.size, 0)
    ImageDraw.Draw(top_band).rectangle([pad, pad, pad + pw, pad + max(4, int(unit * 0.14))], fill=255)
    from PIL import ImageChops

    band = ImageChops.multiply(strip, top_band)
    card.paste((*teal, 255), (0, 0, *card.size), band)
    if layout.vertical:
        py = int(by0)
    else:
        py = int(by0 + max(0, (max_h - ph) * 0.42))
    panel = TextPanel(x=int(bx0) - pad, y=py - pad, card=card, pad=pad, w=pw, h=ph, elements=els)
    # pointing target: the headline's near edge (side layouts) / the panel's bottom (portrait)
    head_els = [e for e in els if e.kind == "rise"]
    hy = (head_els[0].y + head_els[0].img.height * 0.5) if head_els else ph * 0.3
    if layout.vertical:
        # just outside the near shoulder so the raised arm points up at the card without leaving the frame
        panel.target = (W * 0.7, py + ph + H * 0.01)
    else:
        panel.target = (bx0 - W * 0.012, py + hy)
    panel.build_settled()
    return panel, fits


def _draw_panel(frame: Image.Image, panel: TextPanel, local: float, dur: float, *, last: bool, t: float) -> None:
    t_in = _clamp01((local - 0.05) / 0.38)
    if t_in <= 0:
        return
    out_a = 1.0 if last else _clamp01((dur - local) / 0.28)
    if out_a <= 0:
        return
    bob = 3.0 * math.sin(2 * math.pi * 0.33 * t)
    if local >= panel.settle_at and t_in >= 1:
        img = panel.settled
    else:
        img = panel.card.copy()
        for el in panel.elements:
            p = _clamp01((local - el.at) / 0.32)
            if p <= 0:
                continue
            e = _ease_out_cubic(p)
            sprite = el.img
            if p < 1:
                if el.kind == "pop":
                    s = max(0.2, _ease_out_back(p))
                    sw, sh = max(1, int(sprite.width * s)), max(1, int(sprite.height * s))
                    sprite = sprite.resize((sw, sh), Image.Resampling.BILINEAR)
                    ox, oy = (el.img.width - sw) // 2, (el.img.height - sh) // 2
                else:
                    ox, oy = 0, int((1 - e) * el.img.height * 0.45)
                sprite = _fade(sprite, e)
            else:
                ox = oy = 0
            img.alpha_composite(sprite, (el.x + panel.pad + ox, el.y + panel.pad + oy))
    a = _ease_out_cubic(t_in) * out_a
    s = 0.9 + 0.1 * _ease_out_back(t_in)
    if s < 0.999:
        nw, nh = max(1, int(img.width * s)), max(1, int(img.height * s))
        img2 = img.resize((nw, nh), Image.Resampling.BILINEAR)
        x = panel.x + (img.width - nw) // 2
        y = panel.y + (img.height - nh) // 2
        img = img2
    else:
        x, y = panel.x, panel.y
    if a < 0.999:
        img = _fade(img, a)
    exit_dy = (1 - out_a) * -12
    frame.paste(img, (int(x), int(y + bob + exit_dy)), img)


def _fade(img: Image.Image, a: float) -> Image.Image:
    if a >= 0.999:
        return img
    out = img.copy()
    out.putalpha(img.getchannel("A").point(lambda v: int(v * a)))
    return out


def _logo_badge(brand: AnimatedBrandAssets, h: int) -> Image.Image | None:
    if brand.logo_path is None:
        return None
    try:
        logo = load_scaled_logo(brand.logo_path, int(h * 4.5), int(h * 0.7))
    except OSError:
        return None
    pad_x, pad_y = int(h * 0.3), int(h * 0.15)
    box, pad = _rounded_box(logo.width + 2 * pad_x, logo.height + 2 * pad_y, radius=int(h * 0.25), fill=(255, 255, 255, 240), shadow=True)
    box.alpha_composite(logo, (pad + pad_x, pad + pad_y))
    return box


# --------------------------------------------------------------------------------------------------
# Timeline
# --------------------------------------------------------------------------------------------------


@dataclass
class _SceneState:
    scene: AnimatedScene
    start: float
    dur: float
    shot: Shot
    backdrop: Backdrop
    panel: TextPanel
    origin_c: tuple[float, float]
    kc: float
    cam_phase: float
    push: float  # +1 push-in, -1 pull-out


class CartoonTimeline:
    """Renders frame ``i`` of a cartoon plan; thread-safe (all state is precomputed or cached)."""

    def __init__(self, plan: AnimatedScenePlan, brand: AnimatedBrandAssets, width: int, height: int, *, character: str,
                 caption_safe: bool, voiceover_path: Path | None = None, seed: int = 21) -> None:
        self.plan, self.brand, self.W, self.H = plan, brand, width, height
        self.layout = compute_layout(width, height, caption_safe=caption_safe)
        self.Wc, self.Hc = int(round(width * OVERSCAN)), int(round(height * OVERSCAN))
        starts, acc = [], 0.0
        for sc in plan.scenes:
            starts.append(acc)
            acc += float(sc.duration_seconds)
        self.total = acc
        self.total_frames = max(1, int(round(acc * FPS)))
        k_max = max(s.k for s in self.layout.shots.values()) * OVERSCAN
        self.rig = CharacterRig(character, k_max=k_max, accent=brand.accent)
        self.backdrops: dict[str, Backdrop] = {}
        self.scenes: list[_SceneState] = []
        beats: list[SceneBeat] = []
        n = len(plan.scenes)
        for i, sc in enumerate(plan.scenes):
            shot = self.layout.shots[shot_for_scene(i, sc, n)]
            kc = shot.k * OVERSCAN
            origin_c = ((shot.anchor_x - width / 2) * OVERSCAN + self.Wc / 2,
                        (self.layout.neck_y(shot) - height / 2) * OVERSCAN + self.Hc / 2)
            bd = self.backdrops.get(shot.name)
            if bd is None:
                bd = self.backdrops[shot.name] = Backdrop(self.Wc, self.Hc, kc, origin_c, brand, seed=seed)
            b_at = bullet_offsets(len(sc.bullets[:4]), float(sc.duration_seconds))
            panel = build_panel(sc, brand, self.layout, bullet_at=b_at)
            self.scenes.append(_SceneState(sc, starts[i], float(sc.duration_seconds), shot, bd, panel, origin_c, kc,
                                           cam_phase=i * 1.7, push=-1.0 if shot.name == "wide" else 1.0))
            beats.append(SceneBeat(starts[i], float(sc.duration_seconds), sc.layout,
                                   tuple(starts[i] + b for b in b_at)))
        vo = analyse_voiceover(voiceover_path, fps=FPS, n_frames=self.total_frames)
        self.env = vo["env"]
        self.mouth = vo["mouth"]
        self.has_audio = vo["has_audio"]
        self.events = schedule_gestures(beats, speech=vo["spans"], seed=seed)
        self.face = plan_face(self.total, vo["emphasis"], seed=seed + 4)
        # smoothed talk level for idle hand beats / head bob
        talk = np.zeros(self.total_frames, dtype=np.float32)
        acc_v = 0.0
        for i in range(self.total_frames):
            acc_v = acc_v * 0.85 + float(self.env[i]) * 0.15 if i < len(self.env) else acc_v * 0.85
            talk[i] = acc_v
        self.talk = talk
        logo_h = int(self.layout.logo_h)
        self.badge = _logo_badge(brand, logo_h)
        self.bar_h = max(4, int(height * 0.006))

    def scene_at(self, t: float) -> int:
        si = 0
        for k, st in enumerate(self.scenes):
            if t >= st.start:
                si = k
        return si

    # camera: crop box on the stage canvas
    def camera(self, st: _SceneState, local: float, t: float) -> tuple[float, float, float]:
        p = _ease_in_out(local / max(0.5, st.dur))
        z = 1.03 + 0.04 * (p if st.push > 0 else 1 - p)
        cw = self.Wc / z
        margin = (self.Wc - cw) / 2 - 1
        dx = margin * 0.55 * math.sin(2 * math.pi * t / 9.0 + st.cam_phase)
        dy = (self.Hc - self.Hc / z) / 2 * 0.4 * math.sin(2 * math.pi * t / 7.0 + st.cam_phase)
        return z, dx, dy

    def _screen_to_canvas(self, pt: tuple[float, float], z: float, dx: float, dy: float) -> tuple[float, float]:
        s = (self.W * z) / self.Wc  # canvas px -> screen px
        cx, cy = self.Wc / 2 + dx, self.Hc / 2 + dy
        return (cx + (pt[0] - self.W / 2) / s, cy + (pt[1] - self.H / 2) / s)

    def _canvas_to_screen(self, pt: tuple[float, float], z: float, dx: float, dy: float) -> tuple[float, float]:
        s = (self.W * z) / self.Wc
        cx, cy = self.Wc / 2 + dx, self.Hc / 2 + dy
        return (self.W / 2 + (pt[0] - cx) * s, self.H / 2 + (pt[1] - cy) * s)

    def pose_at(self, i: int, st: _SceneState, local: float, cam: tuple[float, float, float]) -> CharacterPose:
        t = i / FPS
        rig = self.rig
        style = rig.style
        talk = float(self.talk[min(i, len(self.talk) - 1)])
        env = float(self.env[i]) if i < len(self.env) else 0.0
        # entrance: slide in from the far side with little hops
        x_off = y_off = 0.0
        if st.start == 0.0 and t < 0.75:
            p = t / 0.75
            x_off = -(1 - _ease_out_back(p)) * 380.0
            y_off = -abs(math.sin(math.pi * t / 0.25)) * 16.0 * (1 - p)
        # pointing target (IK) in torso units
        tgt_c = self._screen_to_canvas(st.panel.target, *cam)
        tx = (tgt_c[0] - st.origin_c[0]) / st.kc - x_off
        ty = (tgt_c[1] - st.origin_c[1]) / st.kc - y_off
        sh = arm_points(style, ArmPose(0, 0, 0), side=1)["shoulder"]
        hand_len = 34.0 * style.hand_scale
        d = math.hypot(tx - sh[0], ty - sh[1]) or 1.0
        wx, wy = tx - (tx - sh[0]) / d * hand_len, ty - (ty - sh[1]) / d * hand_len
        p1, p2 = solve_arm_ik(sh, (wx, wy), style.arm_l1, style.arm_l2)
        point = ArmPose(p1, p2, phi_towards(tx - wx, ty - wy), "point")
        near, near_kind = arm_pose_at(self.events, "near", t, side=1, talk=talk, point=point)
        far, far_kind = arm_pose_at(self.events, "far", t, side=-1, talk=talk * 0.8)
        near = self._constrain(near, 1, st, cam, x_off, y_off, t, talk, avoid_panel=near_kind != "point")
        far = self._constrain(far, -1, st, cam, x_off, y_off, t, talk, avoid_panel=True)
        pointing = near_kind == "point"
        lean = -1.8 if pointing else (0.0 if near_kind is None else -0.6)
        sway = 1.1 * math.sin(2 * math.pi * 0.17 * t) + lean
        tilt = 1.6 * math.sin(2 * math.pi * 0.13 * t + 1.0) + (-2.4 if pointing else 0.0) + 1.2 * math.sin(2 * math.pi * 0.5 * t) * talk
        if self.layout.vertical and pointing:
            look = "up"
        elif pointing:
            look = "right"
        else:
            look = "center"
        lid = self.face.lid(t)
        if lid == "open" and pointing and self.layout.vertical:
            lid = "open"
        mouth = self.mouth[i] if i < len(self.mouth) else "closed"
        return CharacterPose(
            x=x_off, y=y_off, sway=sway, breath=0.5 + 0.5 * math.sin(2 * math.pi * 0.24 * t),
            head_tilt=tilt, head_dy=3.0 * self.face.nod(t) + 1.6 * env, lid=lid, look=look,
            brow=self.face.brow(t), mouth=mouth, near=near, far=far,
        )

    def _constrain(self, arm: ArmPose, side: int, st: _SceneState, cam: tuple[float, float, float], x_off: float, y_off: float,
                   t: float, talk: float, *, avoid_panel: bool) -> ArmPose:
        """Pull a gesture back toward rest if the hand would leave the frame or slide under the text panel."""
        from video.animated.gestures import idle_pose

        rest = idle_pose(t, side=side, talk=talk)
        px0, py0 = st.panel.x + st.panel.pad, st.panel.y + st.panel.pad
        px1, py1 = px0 + st.panel.w, py0 + st.panel.h
        mx = self.W * 0.02

        def bad(a: ArmPose) -> bool:
            pts = arm_points(self.rig.style, a, side=side)
            for key in ("wrist", "tip"):
                x, y = pts[key]
                c = (st.origin_c[0] + (x + x_off) * st.kc, st.origin_c[1] + (y + y_off) * st.kc)
                sx, sy = self._canvas_to_screen(c, *cam)
                if sx < mx or sx > self.W - mx or sy < self.H * 0.01:
                    return True
                if avoid_panel and px0 - mx < sx < px1 + mx and py0 - mx < sy < py1 + mx:
                    return True
            return False

        if not bad(arm):
            return arm
        lo, hi = 0.0, 1.0
        for _ in range(7):
            mid = (lo + hi) / 2
            if bad(lerp_arm(rest, arm, mid)):
                hi = mid
            else:
                lo = mid
        out = lerp_arm(rest, arm, lo)
        return ArmPose(out.upper, out.fore, out.hand, arm.shape if lo > 0.35 else out.shape)

    def frame(self, i: int) -> Image.Image:
        t = i / FPS
        si = self.scene_at(t)
        st = self.scenes[si]
        local = t - st.start
        cam = self.camera(st, local, t)
        z, dx, dy = cam
        canvas = st.backdrop.render_back(t, dx)
        pose = self.pose_at(i, st, local, cam)
        self.rig.draw(canvas, pose, st.origin_c, st.kc)
        st.backdrop.render_front(canvas)
        cw, ch = self.Wc / z, self.Hc / z
        cx, cy = self.Wc / 2 + dx, self.Hc / 2 + dy
        frame = canvas.resize((self.W, self.H), Image.Resampling.BILINEAR, box=(cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2))
        # screen-space UI
        last = si == len(self.scenes) - 1
        _draw_panel(frame, st.panel, local, st.dur, last=last, t=t)
        if self.badge is not None and st.scene.layout != "cta":
            a = 1.0
            if si + 1 < len(self.scenes) and self.scenes[si + 1].scene.layout == "cta":
                a = _clamp01((st.dur - local) / 0.3)
            if si == 0:
                a *= _ease_out_cubic((t - 0.2) / 0.5)
            if a > 0:
                b = _fade(self.badge, a)
                lx, ly = self.layout.logo_xy
                x = lx - b.width if self.layout.logo_align == "right" else lx - b.width / 2
                frame.paste(b, (int(x), int(ly)), b)
        pw = int(self.W * (i + 1) / self.total_frames)
        if pw > 0:
            ImageDraw.Draw(frame).rectangle([0, self.H - self.bar_h, pw, self.H], fill=self.brand.accent)
        return frame


def iter_cartoon_frames(tl: CartoonTimeline, *, workers: int = 1, as_bytes: bool = False):
    total = tl.total_frames

    def _make(i: int) -> Any:
        fr = tl.frame(i)
        return fr.tobytes() if as_bytes else fr

    if workers <= 1:
        for i in range(total):
            yield i, total, _make(i)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cartoon-frame") as pool:
        pending: deque = deque()
        nxt = 0
        try:
            for i in range(total):
                while nxt < total and len(pending) < workers * 2:
                    pending.append(pool.submit(_make, nxt))
                    nxt += 1
                yield i, total, pending.popleft().result()
        finally:
            for fut in pending:
                fut.cancel()


def fit_plan_to_voiceover(plan: AnimatedScenePlan, voiceover_seconds: float, *, tail: float = 0.8,
                          max_total: float = 60.0) -> AnimatedScenePlan:
    """Stretch scene durations when the narration runs longer than the planned picture."""
    total = sum(float(s.duration_seconds) for s in plan.scenes)
    need = min(max_total, voiceover_seconds + tail)
    if voiceover_seconds <= 0 or need <= total + 0.05:
        return plan
    f = need / total
    from dataclasses import replace

    scenes = tuple(replace(s, duration_seconds=round(float(s.duration_seconds) * f, 2)) for s in plan.scenes)
    return replace(plan, scenes=scenes, total_duration_seconds=int(math.ceil(need)))


def render_cartoon_video(
    *,
    company: dict | None,
    plan: AnimatedScenePlan,
    output_path: Path,
    work_dir: Path,
    character: str = "male",
    voiceover_path: Path | None = None,
    cancel_check: Callable[[], bool] | None = None,
    caption_safe: bool = False,
) -> AnimatedRenderResult:
    """Render the cartoon presenter video (silent picture; the worker mixes voice, music and captions)."""
    ff, _ = check_ffmpeg_available()
    width, height = ASPECT_DIMENSIONS[plan.aspect_ratio]
    brand = resolve_animated_brand(company, theme=plan.visual_theme if plan.visual_theme == "executive_navy" else "executive_navy")
    work_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_name(f"{output_path.stem}.cartoon.tmp{output_path.suffix}")
    if cancel_check and cancel_check():
        raise AnimatedCancelledError("Cartoon rendering cancelled before start.")
    t0 = time.perf_counter()
    tl = CartoonTimeline(plan, brand, width, height, character=character, caption_safe=caption_safe,
                         voiceover_path=voiceover_path)
    logger.info("Cartoon timeline ready in %.1fs (%d frames, %s)", time.perf_counter() - t0, tl.total_frames, character)
    cmd = build_frame_pipe_command(ffmpeg_exe=ff, output_path=tmp_output, width=width, height=height, fps=FPS)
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
                for idx, _total, frame in iter_cartoon_frames(tl, workers=_render_workers(), as_bytes=True):
                    if idx % FPS == 0:
                        if cancel_check and cancel_check():
                            _stop(proc)
                            raise AnimatedCancelledError("Cartoon rendering cancelled.")
                        if time.monotonic() > deadline:
                            _stop(proc)
                            raise AnimatedRenderError(f"Cartoon FFmpeg timed out after {timeout_s}s.")
                    if stdin is not None:
                        try:
                            stdin.write(frame)
                        except (BrokenPipeError, OSError):
                            break
            finally:
                if stdin is not None:
                    try:
                        stdin.close()
                    except OSError:
                        pass
            while proc.poll() is None:
                if cancel_check and cancel_check():
                    _stop(proc)
                    raise AnimatedCancelledError("Cartoon rendering cancelled.")
                if time.monotonic() > deadline:
                    _stop(proc)
                    raise AnimatedRenderError(f"Cartoon FFmpeg timed out after {timeout_s}s.")
                time.sleep(0.05)
            stderr_file.seek(0)
            err = stderr_file.read()
        if proc.returncode != 0:
            raise AnimatedRenderError(f"Cartoon FFmpeg failed ({proc.returncode}): {(err or b'').decode('utf-8', 'replace')[-400:]}")
        probe = probe_media_file(tmp_output, expect_audio=False)
        tmp_output.replace(output_path)
        logger.info("Cartoon video rendered in %.1fs", time.perf_counter() - t0)
        return AnimatedRenderResult(output_path=output_path, probe=probe, scene_count=len(plan.scenes))
    finally:
        sem.release()
        if tmp_output.exists():
            try:
                tmp_output.unlink()
            except OSError:
                pass


__all__ = [
    "CHARACTER_CHOICES",
    "CHARACTER_STYLE_KEY",
    "CartoonLayout",
    "CartoonTimeline",
    "bullet_offsets",
    "compute_layout",
    "fit_plan_to_voiceover",
    "iter_cartoon_frames",
    "render_cartoon_video",
    "resolve_character_kind",
    "shot_for_scene",
]
