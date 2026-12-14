"""Original anime-style 2D character rig (cel-shaded), rendered locally with Pillow.

Two culturally appropriate Saudi presenters are drawn procedurally (no external art, no franchise
likeness): a professional man in a white thobe with a red-and-white shemagh and black agal, and a
professional woman in a black abaya with a navy hijab and teal trim. Both share one rig:

    torso (pivot: neck base) -> head (pivot: top of neck) -> eyes / brows / mouth (face layers)
    shoulder -> upper arm -> forearm -> hand (one of several hand shapes)

Every part is painted once on a supersampled canvas in *design units* (see :mod:`video.animated.cel`),
reduced to a master sprite, and scaled per camera shot. Per frame only cheap operations run: face layers
are stacked onto the head (cached), and sprites are rotated about their pivots and pasted.

Angle convention: a limb angle ``phi`` (degrees) is measured from "pointing straight down", positive
counter-clockwise on screen, i.e. the direction vector is ``(sin phi, cos phi)``. Arm poses are written
for the viewer-right arm; the viewer-left arm uses mirrored sprites and mirrored angles.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any

from PIL import Image, ImageChops, ImageOps

from video.animated.cel import (
    Part,
    capsule_pts,
    check_tile,
    ellipse_pts,
    mirror_x,
    paste_at,
    path,
    rotate_about,
    soft_blob,
    symmetric,
)

RGB = tuple[int, int, int]

CHARACTER_KINDS = ("male", "female")
MOUTH_SHAPES = ("closed", "small", "open", "wide", "o")
HAND_SHAPES = ("relax", "open", "point", "count2", "count3", "thumb", "fist")
EYE_LOOKS: dict[str, tuple[float, float]] = {
    "center": (0.0, 0.0),
    "right": (1.0, 0.0),
    "left": (-1.0, 0.0),
    "up_right": (0.75, -0.7),
    "up": (0.0, -0.85),
}
LIDS = ("open", "half", "closed")


# --------------------------------------------------------------------------------------------------
# Style
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CharacterStyle:
    kind: str
    skin: RGB
    skin_shade: RGB  # multiply tint
    line: RGB  # main contour colour
    skin_line: RGB
    iris_dark: RGB
    iris_light: RGB
    brow: RGB
    blush: RGB
    lip: RGB
    # clothing
    cloth: RGB  # thobe / abaya
    cloth_shade: RGB
    cloth_light: RGB
    head_cloth: RGB  # shemagh base / hijab
    head_cloth_ink: RGB  # shemagh check ink (male)
    head_shade: RGB
    accent: RGB  # trim (brand teal)
    agal: RGB = (30, 30, 36)
    beard: RGB = (92, 64, 50)
    shoulder: float = 92.0
    arm_l1: float = 92.0
    arm_l2: float = 80.0
    hand_scale: float = 1.3


def character_style(kind: str, *, accent: RGB = (21, 154, 156), navy: RGB = (20, 43, 74)) -> CharacterStyle:
    if kind == "female":
        return CharacterStyle(
            kind="female",
            skin=(250, 218, 192),
            skin_shade=(238, 192, 178),
            line=(52, 36, 46),
            skin_line=(120, 64, 56),
            iris_dark=(66, 38, 26),
            iris_light=(178, 120, 70),
            brow=(62, 40, 32),
            blush=(240, 130, 130),
            lip=(214, 98, 104),
            cloth=(38, 38, 46),
            cloth_shade=(150, 150, 175),
            cloth_light=(96, 104, 128),
            head_cloth=(44, 64, 102),
            head_cloth_ink=(44, 64, 102),
            head_shade=(170, 175, 205),
            accent=accent,
            shoulder=84.0,
            arm_l1=88.0,
            arm_l2=76.0,
            hand_scale=1.15,
        )
    return CharacterStyle(
        kind="male",
        skin=(241, 200, 160),
        skin_shade=(226, 178, 160),
        line=(46, 34, 40),
        skin_line=(110, 62, 46),
        iris_dark=(52, 32, 22),
        iris_light=(150, 100, 58),
        brow=(44, 32, 26),
        blush=(236, 140, 120),
        lip=(170, 88, 78),
        cloth=(248, 249, 251),
        cloth_shade=(206, 216, 232),
        cloth_light=(255, 255, 255),
        head_cloth=(247, 244, 240),
        head_cloth_ink=(196, 32, 48),
        head_shade=(212, 206, 222),
        accent=accent,
    )


# --------------------------------------------------------------------------------------------------
# Pose
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmPose:
    upper: float  # phi of the upper arm
    fore: float  # phi of the forearm
    hand: float  # phi of the hand axis
    shape: str = "relax"


@dataclass(frozen=True)
class CharacterPose:
    x: float = 0.0  # body offset (units)
    y: float = 0.0
    sway: float = 0.0  # whole upper body rotation about the waist (deg, CCW)
    breath: float = 0.0  # 0..1 inhale
    head_tilt: float = 0.0  # deg, CCW, on top of sway
    head_dy: float = 0.0  # nod (units, + = down)
    lid: str = "open"
    look: str = "center"
    brow: float = 0.0  # 0..1 raise
    mouth: str = "closed"
    near: ArmPose = field(default_factory=lambda: ArmPose(14.0, -62.0, -78.0, "relax"))  # viewer-right arm
    far: ArmPose = field(default_factory=lambda: ArmPose(14.0, -62.0, -78.0, "relax"))  # viewer-left arm


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_arm(a: ArmPose, b: ArmPose, t: float) -> ArmPose:
    """Blend two arm poses. The forearm turns along the shorter arc (so raising a hand from the desk
    lifts it up in front of the body instead of sweeping it low over the desk props) and the wrist
    keeps its bend relative to the forearm, so the hand never spins."""
    t = max(0.0, min(1.0, t))
    d_fore = (b.fore - a.fore + 180.0) % 360.0 - 180.0
    fore = a.fore + d_fore * t
    wrist = lerp(a.hand - a.fore, b.hand - b.fore, t)
    return ArmPose(lerp(a.upper, b.upper, t), fore, fore + wrist, b.shape if t >= 0.5 else a.shape)


def direction(phi: float) -> tuple[float, float]:
    r = math.radians(phi)
    return math.sin(r), math.cos(r)


def phi_towards(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dx, dy))


def solve_arm_ik(shoulder: tuple[float, float], target: tuple[float, float], l1: float, l2: float) -> tuple[float, float]:
    """Two-bone IK for the viewer-right arm: returns (phi_upper, phi_fore) placing the wrist on ``target``
    (or as close as the arm reaches). The elbow solution that hangs lower (more natural) is chosen."""
    sx, sy = shoulder
    dx, dy = target[0] - sx, target[1] - sy
    d = math.hypot(dx, dy)
    d_c = max(abs(l1 - l2) + 1e-3, min(l1 + l2 - 1e-3, d))
    base = phi_towards(dx, dy)
    cos_a = (l1 * l1 + d_c * d_c - l2 * l2) / (2 * l1 * d_c)
    a = math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))
    best: tuple[float, float, float] | None = None
    for sgn in (1.0, -1.0):
        p1 = base + sgn * a
        ex, ey = sx + l1 * direction(p1)[0], sy + l1 * direction(p1)[1]
        p2 = phi_towards(target[0] - ex, target[1] - ey) if d > 1e-6 else p1
        score = ey + 0.35 * ex  # lower and more outward elbow
        if best is None or score > best[0]:
            best = (score, p1, p2)
    assert best is not None
    return best[1], best[2]


def arm_points(style: CharacterStyle, arm: ArmPose, *, side: int, sway: float = 0.0) -> dict[str, tuple[float, float]]:
    """Shoulder, elbow, wrist and finger-tip positions (torso units, before body sway/offset) for one arm.

    ``side`` = +1 viewer-right (near), -1 viewer-left (far)."""
    sh = (side * style.shoulder * 0.86, 38.0)
    s = side
    u = direction(s * (arm.upper + sway))
    el = (sh[0] + style.arm_l1 * u[0], sh[1] + style.arm_l1 * u[1])
    f = direction(s * (arm.fore + sway))
    wr = (el[0] + style.arm_l2 * f[0], el[1] + style.arm_l2 * f[1])
    h = direction(s * (arm.hand + sway))
    hl = 34.0 * style.hand_scale
    tip = (wr[0] + hl * h[0], wr[1] + hl * h[1])
    return {"shoulder": sh, "elbow": el, "wrist": wr, "tip": tip}


# --------------------------------------------------------------------------------------------------
# Part painters (design units)
# --------------------------------------------------------------------------------------------------

LINE_W = 2.5  # outer contour width (units)
INNER_W = 1.25


def _face_outline(kind: str) -> list[tuple[float, float]]:
    if kind == "female":
        half = path((0, -134), ((48, -131),), ((51, -96), (50, -62), (39, -42)), ((27, -23), (12, -15), (0, -14)))
    else:
        half = path((0, -134), ((50, -131),), ((53, -96), (52, -64), (43, -44)), ((31, -22), (15, -13), (0, -12)))
    return symmetric(half)


def _shemagh_tile(k: float, style: CharacterStyle) -> Image.Image:
    return check_tile(int(round(11.0 * k)), style.head_cloth, style.head_cloth_ink)


def paint_head_base(style: CharacterStyle, k: float, ss: int) -> tuple[Image.Image, tuple[float, float]]:
    """Head without eyes/brows/mouth. Returns (sprite, pivot px) - pivot = top of neck (head origin)."""
    bbox = (-96.0, -206.0, 96.0, 30.0)
    p = Part(bbox, k, ss=ss, base=style.head_cloth)
    face = _face_outline(style.kind)
    if style.kind == "male":
        tile = _shemagh_tile(p.k, style)
        # --- shemagh outer silhouette (dome + side panels falling to the shoulders)
        half = path((0, -185), ((44, -185), (71, -166), (72, -126)), ((74, -90), (74, -42), (80, -2)),
                    ((84, 18),), ((30, 20),), ((26, -2),), ((14, -14),), ((0, -14),))
        cloth = symmetric(half)
        p.pattern(cloth, tile)
        # cloth shading: inner fold next to the face, far side, under the agal
        inner_band = symmetric(path((0, -150), ((50, -146), (62, -120), (62, -90)), ((62, -50), (58, -20), (40, 12)),
                                    ((28, 14),), ((26, -4),), ((44, -40), (48, -90), (46, -128)), ((30, -136), (0, -136))))
        p.shade(inner_band, style.head_shade)
        p.shade(path((60, -140), ((74, -120), (76, -40), (84, 18)), ((62, 18),), ((66, -40), (66, -100), (60, -140))),
                (205, 196, 212))
        p.shade(path((-80, -2), ((-84, 18),), ((-56, 18),), ((-62, -10), (-66, -40), (-70, -70)),), (226, 220, 232))
        p.shade(symmetric(path((0, -146), ((40, -146), (64, -140), (70, -128)), ((72, -116),), ((40, -126), (0, -128)))),
                (196, 190, 208), soften=1.5)
        # drape folds
        for sx in (1, -1):
            p.line(mirror_x([(58, -96), (62, -50), (68, -6), (72, 14)]) if sx < 0 else [(58, -96), (62, -50), (68, -6), (72, 14)],
                   (150, 60, 70), 1.0, clip=p.alpha)
            p.line(mirror_x(path((66, -150), ((72, -120), (74, -100)),)) if sx < 0 else path((66, -150), ((72, -120), (74, -100)),),
                   (150, 60, 70), 0.9, clip=p.alpha)
    else:
        half = path((0, -192), ((44, -192), (70, -170), (72, -128)), ((75, -88), (72, -40), (64, -12)),
                    ((54, 10), (30, 22), (0, 24)))
        cloth = symmetric(half)
        p.shape(cloth, style.head_cloth)
        p.light(symmetric(path((0, -186), ((30, -186), (52, -176), (58, -160)), ((40, -170), (0, -172)))), (86, 110, 156),
                0.9, soften=2.0)
        p.shade(path((50, -150), ((70, -130), (74, -70), (62, -10)), ((52, 8), (40, 16), (30, 20)),
                     ((44, 0), (60, -50), (50, -150))), style.head_shade)
        # folds of the wrap under the chin
        p.line(path((-44, -20), ((-26, 4), (0, 10), (26, 2))), (24, 36, 62), 1.1, clip=p.alpha)
        p.line(path((-58, -50), ((-50, -10), (-30, 12))), (24, 36, 62), 1.0, clip=p.alpha)
        p.line(path((58, -60), ((54, -20), (40, 8))), (24, 36, 62), 1.0, clip=p.alpha)

    # --- face
    import os as _os
    _faceless = _os.getenv("ANIMATED_FACELESS", "true").strip().lower() not in ("0", "false", "no", "off")
    fm = p.shape(face, style.skin)
    p.shade(path((47, -126), ((50, -96), (49, -64), (41, -44)), ((31, -24), (15, -12), (0, -11)),
                 ((12, -16), (28, -30), (36, -50)), ((42, -70), (44, -100), (40, -126))), style.skin_shade, clip=fm)
    p.shade(symmetric(path((0, -134), ((50, -134),), ((50, -112),), ((26, -116), (0, -116)))), style.skin_shade,
            clip=fm, soften=1.2)
    if not _faceless:
        # blush
        for sx in (1, -1):
            p.light(ellipse_pts(sx * 27, -52, 9.5 if style.kind == "female" else 8.0, 4.2), style.blush,
                    0.5 if style.kind == "female" else 0.28, clip=fm, soften=2.2)
        # nose: small wedge + tip highlight
        p.shape(path((3.5, -62), ((5.8, -52),), ((2.2, -49.5),), ((3.6, -52),)), style.skin_line, add=False, clip=fm)
        p.light(ellipse_pts(-0.5, -51.5, 1.4, 0.9), (255, 236, 220), 0.8, clip=fm)
        if style.kind == "male":
            # neat short beard: chin strap + goatee + moustache, kept inside the face
            beard = symmetric(path((0, -19), ((16, -20), (33, -30), (43, -50)), ((47, -62),), ((51, -68),),
                                   ((53, -56), (48, -38), (33, -22)), ((20, -13), (8, -12), (0, -12))))
            bm = p.shape(beard, style.beard, add=False, clip=fm)
            p.light(symmetric(path((0, -20), ((10, -20), (20, -26), (28, -34)), ((22, -24), (10, -16), (0, -16)))),
                    (104, 76, 60), 0.8, clip=bm)
            stache = symmetric(path((0, -43.5), ((6, -45.5), (12, -44.5), (15, -40)), ((10, -41.5), (4, -41.2), (0, -41.0))))
            p.shape(stache, style.beard, add=False, clip=fm)
    p.line(face[: len(face) // 2 + 1], style.skin_line, INNER_W * 0.9, clip=None)
    p.line(face[len(face) // 2:], style.skin_line, INNER_W * 0.9, clip=None)

    # --- headwear front (brim over the forehead) and accents
    if style.kind == "male":
        brim = symmetric(path((0, -119), ((14, -121), (36, -118), (50, -112)), ((54, -126),), ((40, -146), (0, -150))))
        bmask = p.pattern(brim, _shemagh_tile(p.k, style))
        p.shade(symmetric(path((0, -132), ((26, -132), (44, -128), (54, -120)), ((54, -112),), ((36, -118), (14, -121), (0, -119)))),
                (226, 220, 232), clip=bmask)
        p.line(path((-50, -112), ((-36, -118), (-14, -121), (0, -119)), ((14, -121), (36, -118), (50, -112))), style.line, INNER_W)
        # the crease of the folded shemagh above the forehead
        p.line([(0, -122), (-7, -150), (-10, -176)], (150, 60, 70), 1.0)
        p.line([(0, -122), (7, -150), (10, -176)], (150, 60, 70), 1.0)
        # agal: two black cords
        for cy, th in ((-148.0, 7.2), (-137.5, 6.6)):
            band = path((-73, cy - 6), ((-40, cy + 6), (40, cy + 6), (73, cy - 6)), ((74, cy - 6 + th),),
                        ((40, cy + 6 + th), (-40, cy + 6 + th), (-74, cy - 6 + th)))
            am = p.shape(band, style.agal, stroke=style.line, stroke_w=0.9)
            p.line(path((-60, cy - 3.2), ((-30, cy + 4.5), (30, cy + 4.5), (60, cy - 3.2))), (98, 98, 110), 1.0, clip=am)
    else:
        under = symmetric(path((0, -120), ((20, -123), (42, -120), (53, -108)), ((57, -126),), ((40, -140), (0, -142))))
        um = p.shape(under, style.accent)
        p.shade(symmetric(path((0, -130), ((30, -130), (44, -126), (50, -120)), ((50, -126),), ((30, -138), (0, -138)))),
                (190, 200, 205), clip=um)
        p.line(path((-47, -112), ((-40, -120), (-20, -123), (0, -120)), ((20, -123), (40, -120), (47, -112))), style.line, INNER_W)
        # hijab edge framing the face
        p.line(path((-52, -126), ((-62, -80), (-52, -30), (-30, -6))), (24, 36, 62), 1.2)
        p.line(path((52, -126), ((62, -80), (52, -30), (30, -6))), (24, 36, 62), 1.2)
    img = p.finish(style.line, LINE_W)
    pivot = ((0 - bbox[0]) * k, (0 - bbox[1]) * k)
    return img, pivot


# Face layer anchors in head units
def face_anchors(kind: str) -> dict[str, tuple[float, float]]:
    if kind == "female":
        return {"eye_r": (23.0, -70.0), "eye_l": (-23.0, -70.0), "brow_r": (23.5, -94.0), "brow_l": (-23.5, -94.0),
                "mouth": (0.0, -33.5)}
    return {"eye_r": (23.0, -70.0), "eye_l": (-23.0, -70.0), "brow_r": (24.0, -89.0), "brow_l": (-24.0, -89.0),
            "mouth": (0.0, -34.0)}


def paint_eye(style: CharacterStyle, k: float, ss: int, *, side: int, lid: str, look: str) -> tuple[Image.Image, tuple[float, float]]:
    """One eye (anchor at the eye centre). ``side`` +1 = viewer-right eye."""
    fem = style.kind == "female"
    bbox = (-22.0, -21.0, 22.0, 17.0)
    p = Part(bbox, k, ss=ss, base=style.skin)
    w, h = (15.0, 13.0) if fem else (14.0, 10.5)

    def sx(pts):
        return pts if side > 0 else mirror_x(pts)

    top = path((-w + 1, 1.5), ((-w * 0.55, -h - 1.5), (w * 0.35, -h - 0.5), (w, -h * 0.45)))
    bottom = path((w, -h * 0.45), ((w * 0.8, h * 0.55), (w * 0.1, h * 0.95), (-w * 0.45, h * 0.75)), ((-w + 1.5, h * 0.4), (-w + 1, 1.5)))
    sclera = sx(top + bottom[1:])
    if lid == "closed":
        # gentle closed-lid curve with a lash flick
        lidline = sx(path((-w + 1, 1.0), ((-w * 0.3, 4.8), (w * 0.4, 4.8), (w, 0.5))))
        p.line(lidline, style.line, 2.3 if fem else 2.0, add=True, taper=True)
        if fem:
            p.line(sx([(w - 0.5, 0.8), (w + 3.0, -1.4)]), style.line, 1.4, add=True)
        img = p.finish(None, 0)
        return img, ((0 - bbox[0]) * k, (0 - bbox[1]) * k)

    sm = p.shape(sclera, (252, 252, 255))
    p.shade(sx(path((-w, -h), ((w + 2, -h - 2),), ((w + 2, -h * 0.1),), ((0, -h * 0.4), (-w, -1)), ((-w, -h),))), (214, 220, 238), clip=sm)
    lx, ly = EYE_LOOKS.get(look, (0.0, 0.0))
    cx, cy = lx * 3.6 * (1 if side > 0 else 1), 0.6 + ly * 2.6
    irx, iry = (9.2, 11.8) if fem else (8.4, 10.4)
    im = p.ellipse(cx, cy, irx, iry, style.iris_dark, add=False, clip=sm)
    inner = p.mask(ellipse_pts(cx, cy + 0.6, irx - 1.6, iry - 1.8))
    inner = ImageChops.multiply(inner, im)
    p.color.paste(tuple(int((a + b) / 2) for a, b in zip(style.iris_dark, style.iris_light)), (0, 0, *p.size), inner)
    p.light(ellipse_pts(cx, cy + iry * 0.45, irx * 0.75, iry * 0.42), style.iris_light, 0.95, clip=inner, soften=1.2)
    p.shade(ellipse_pts(cx, cy - iry * 0.75, irx * 1.3, iry * 0.55), (150, 140, 150), clip=im, soften=0.8)
    p.ellipse(cx, cy + 0.4, irx * 0.42, iry * 0.48, (24, 14, 12), add=False, clip=sm)
    # highlights (same screen side for both eyes)
    p.ellipse(cx - irx * 0.36, cy - iry * 0.42, irx * 0.36, iry * 0.26, (255, 255, 255), add=False, clip=sm)
    p.ellipse(cx + irx * 0.4, cy + iry * 0.42, irx * 0.15, iry * 0.12, (255, 255, 255), add=False, clip=sm)
    if lid == "half":
        lid_pts = sx(path((-w - 2, -h - 3), ((w + 3, -h - 3),), ((w + 3, -0.5),), ((0, 0.5), (-w - 2, 0.2)),))
        p.shape(lid_pts, style.skin, add=False, clip=None)
        p.line(sx(path((-w + 1, 1.3), ((-w * 0.3, -0.4), (w * 0.4, -0.8), (w, -0.6)))), style.line, 2.4 if fem else 2.1,
               add=True, taper=True)
    else:
        lw = 2.8 if fem else 2.3
        p.line(sx(top), style.line, lw, add=True, taper=False)
        # outer lash flick
        p.line(sx([(w - 1.5, -h * 0.5), (w + 2.6, -h * 0.25 + (0.6 if fem else 1.8))]), style.line, lw * 0.75, add=True)
        if fem:
            p.line(sx([(w - 3.5, -h * 0.85), (w + 1.0, -h * 1.05)]), style.line, 1.1, add=True)

    # lower lash (outer half)
    p.line(sx(path((w * 0.85, h * 0.1), ((w * 0.6, h * 0.62), (w * 0.15, h * 0.85)))), (120, 82, 70), 0.9, add=True)
    img = p.finish(None, 0)
    return img, ((0 - bbox[0]) * k, (0 - bbox[1]) * k)


def paint_brow(style: CharacterStyle, k: float, ss: int, *, side: int) -> tuple[Image.Image, tuple[float, float]]:
    bbox = (-17.0, -8.0, 17.0, 8.0)
    p = Part(bbox, k, ss=ss, base=style.brow)
    fem = style.kind == "female"
    thick = 2.7 if fem else 3.2
    top = path((-12, 0.5), ((-4, -4.5), (6, -4.5), (13, 1.5)))
    bot = path((13, 1.5), ((6, -4.5 + thick * 0.6), (-4, -4.5 + thick), (-12, 0.5 + thick)))
    pts = top + bot[1:]
    if side < 0:
        pts = mirror_x(pts)
    p.shape(pts, style.brow)
    img = p.finish(None, 0)
    return img, ((0 - bbox[0]) * k, (0 - bbox[1]) * k)


def paint_mouth(style: CharacterStyle, k: float, ss: int, shape: str) -> tuple[Image.Image, tuple[float, float]]:
    bbox = (-16.0, -10.0, 16.0, 16.0)
    p = Part(bbox, k, ss=ss, base=(110, 40, 44))
    fem = style.kind == "female"
    line = (110, 48, 52) if fem else (88, 40, 36)
    inside = (112, 36, 44)
    tongue = (232, 120, 120)
    if shape == "closed":
        pts = path((-8.5, -0.5), ((-3, 2.6), (3, 2.6), (8.5, -0.5)))
        p.line(pts, line, 1.6 if fem else 1.5, add=True, taper=True)
        p.line([(-8.5, -0.5), (-9.6, -1.6)], line, 0.9, add=True)
        p.line([(8.5, -0.5), (9.6, -1.6)], line, 0.9, add=True)
        if fem:
            p.light(ellipse_pts(0, 4.0, 3.6, 1.1), style.lip, 0.0)
            p.ellipse(0, 4.4, 3.0, 0.9, (236, 150, 150), add=True)
        img = p.finish(None, 0)
        return img, ((0 - bbox[0]) * k, (0 - bbox[1]) * k)
    if shape == "small":
        pts = path((-5.5, -0.5), ((-1.5, -1.6), (1.5, -1.6), (5.5, -0.5)), ((4.2, 4.6), (-4.2, 4.6), (-5.5, -0.5)))
    elif shape == "open":
        pts = path((-8.0, -1.8), ((-2.5, -2.8), (2.5, -2.8), (8.0, -1.8)), ((6.5, 8.5), (-6.5, 8.5), (-8.0, -1.8)))
    elif shape == "wide":
        pts = path((-10.5, -2.6), ((-3.5, -3.8), (3.5, -3.8), (10.5, -2.6)), ((8.5, 11.0), (-8.5, 11.0), (-10.5, -2.6)))
    else:  # "o"
        pts = ellipse_pts(0, 2.6, 4.6, 6.4, 40)
    m = p.shape(pts, inside, stroke=line, stroke_w=1.5)
    ys = [y for _, y in pts]
    y0, y1 = min(ys), max(ys)
    if shape in ("open", "wide"):
        p.shape([(-14, y0 - 2), (14, y0 - 2), (14, y0 + (2.6 if shape == "wide" else 2.0)), (-14, y0 + (2.6 if shape == "wide" else 2.0))],
                (255, 255, 255), add=False, clip=m)
    p.ellipse(0, y1 - (y1 - y0) * 0.12, (y1 - y0) * 0.62, (y1 - y0) * 0.34, tongue, add=False, clip=m)
    p.line(pts + [pts[0]], line, 1.4)
    img = p.finish(None, 0)
    return img, ((0 - bbox[0]) * k, (0 - bbox[1]) * k)


def paint_torso(style: CharacterStyle, k: float, ss: int) -> tuple[Image.Image, tuple[float, float]]:
    """Torso from neck to below the desk line. Pivot = neck base (torso origin)."""
    bbox = (-118.0, -48.0, 118.0, 300.0)
    p = Part(bbox, k, ss=ss, base=style.cloth)
    fem = style.kind == "female"
    sw = style.shoulder
    # neck
    neck = [(-15, -46), (15, -46), (16.5, 6), (-16.5, 6)]
    nm = p.shape(neck, style.skin)
    p.shade([(-16, -46), (16, -46), (16, -24), (-16, -30)], style.skin_shade, clip=nm)
    p.shade([(6, -46), (16, -46), (17, 6), (8, 6)], style.skin_shade, clip=nm)
    # body
    body_half = path((0, 4), ((18, 1),), ((40, 5), (sw * 0.8, 8), (sw - 6, 28)), ((sw, 44), (sw + 2, 90), (sw + 2, 140)),
                     ((sw + 4, 300),), ((0, 300),))
    body = symmetric(body_half)
    bm = p.shape(body, style.cloth)
    p.shade(path((sw * 0.72, 16), ((sw + 14, 40), (sw + 16, 120), (sw + 16, 300)), ((sw * 0.78, 300),),
                 ((sw * 0.8, 160), (sw * 0.86, 80), (sw * 0.72, 16))), style.cloth_shade, clip=bm)
    p.shade(symmetric(path((0, 0), ((40, 0), (70, 6), (84, 18)), ((60, 26), (30, 18), (0, 18)))), style.cloth_shade,
            clip=bm, soften=1.5)
    if fem:
        # abaya sheen + teal front trims
        p.light(path((-sw * 0.6, 60), ((-sw * 0.45, 140), (-sw * 0.5, 220), (-sw * 0.55, 300)), ((-sw * 0.38, 300),),
                     ((-sw * 0.3, 200), (-sw * 0.3, 120), (-sw * 0.6, 60))), style.cloth_light, 0.55, soften=3.0)
        for sx_ in (-1, 1):
            tr = [(sx_ * 5, 40), (sx_ * 11, 40), (sx_ * 14, 300), (sx_ * 6, 300)]
            p.shape(tr, style.accent, add=False, clip=bm)
        # hijab drape over shoulders and chest (cape)
        cape = symmetric(path((0, -30), ((34, -30), (54, -14), (62, 16)), ((68, 50), (60, 86), (40, 104)),
                              ((24, 114), (10, 118), (0, 120))))
        cm = p.shape(cape, style.head_cloth, stroke=style.line, stroke_w=INNER_W)
        p.shade(path((30, 40), ((60, 30), (sw, 40), (sw - 24, 96)), ((40, 112), (14, 118), (0, 120)), ((20, 80), (28, 60), (30, 40))),
                style.head_shade, clip=cm)
        p.light(path((-50, -10), ((-70, 0), (-74, 20), (-70, 40)), ((-58, 30), (-52, 10), (-50, -10))), (90, 112, 158), 0.8,
                clip=cm, soften=1.5)
        for pts in (path((-36, 30), ((-30, 70), (-20, 100), (-8, 116))), path((30, 20), ((34, 60), (30, 90), (22, 110))),
                    path((-62, 40), ((-56, 70), (-46, 90), (-36, 102)))):
            p.line(pts, (24, 36, 62), 1.0, clip=cm)
    else:
        # collar band + placket + buttons
        collar = path((-20, -8), ((0, -3),), ((20, -8),), ((21, 6),), ((0, 11),), ((-21, 6),))
        p.shape(collar, (250, 251, 253), stroke=style.line, stroke_w=INNER_W)
        p.shade([(4, -6), (21, -8), (21, 6), (4, 10)], style.cloth_shade, clip=p.mask(collar))
        plk = [(-6, 9), (6, 9), (6, 118), (-6, 118)]
        p.shape(plk, style.cloth, add=False, clip=bm)
        p.line([(-6, 10), (-6, 118)], (168, 178, 196), 1.0, clip=bm)
        p.line([(6, 10), (6, 118)], (168, 178, 196), 1.0, clip=bm)
        p.line([(-6, 118), (6, 118)], (168, 178, 196), 1.0, clip=bm)
        for by in (26, 50, 74, 98):
            p.ellipse(0, by, 2.4, 2.4, (236, 238, 244), add=False, clip=bm)
            p.line(ellipse_pts(0, by, 2.4, 2.4, 20) + [ellipse_pts(0, by, 2.4, 2.4, 20)[0]], (150, 160, 178), 0.6, clip=bm)
        # chest pocket (left chest = viewer's right) with a pen
        pocket = [(36, 92), (64, 92), (63, 120), (37, 120)]
        p.line(pocket + [pocket[0]], (176, 186, 204), 1.0, clip=bm)
        p.shape([(52, 78), (56, 78), (56, 96), (52, 96)], (40, 56, 90), add=False, clip=bm)
        p.shape([(51.5, 76), (56.5, 76), (56.5, 81), (51.5, 81)], (200, 170, 80), add=False, clip=bm)
        # shemagh front panels over the shoulders
        tile = _shemagh_tile(p.k, style)
        for sx_ in (1, -1):
            flap = path((22, -36), ((44, -28), (70, -10), (78, 22)), ((84, 62), (80, 110), (70, 150)), ((60, 162),),
                        ((52, 128), (44, 84), (36, 46)), ((30, 20), (26, 0), (22, -36)))
            if sx_ < 0:
                flap = mirror_x(flap)
            fm_ = p.pattern(flap, tile)
            inner = path((22, -36), ((30, 0), (34, 40), (44, 90)), ((52, 130), (58, 150), (60, 162)), ((48, 140), (40, 90), (36, 46)),
                         ((30, 20), (26, 0), (22, -36)))
            p.shade(inner if sx_ > 0 else mirror_x(inner), style.head_shade, clip=fm_)
            outer = path((70, 0), ((80, 30), (84, 80), (74, 150)), ((66, 150), (72, 80), (66, 20)), ((70, 0),))
            p.shade(outer if sx_ > 0 else mirror_x(outer), (220, 214, 228), clip=fm_)
            p.line(flap + [flap[0]], style.line, INNER_W)
            fold = path((50, -10), ((60, 40), (62, 90), (60, 130)))
            p.line(fold if sx_ > 0 else mirror_x(fold), (150, 60, 70), 0.9, clip=fm_)
    img = p.finish(style.line, LINE_W)
    return img, ((0 - bbox[0]) * k, (0 - bbox[1]) * k)


def paint_upper_arm(style: CharacterStyle, k: float, ss: int) -> tuple[Image.Image, tuple[float, float]]:
    L = style.arm_l1
    bbox = (-26.0, -26.0, 26.0, L + 22.0)
    p = Part(bbox, k, ss=ss, base=style.cloth)
    r0, r1 = (14.5, 12.0) if style.kind == "female" else (15.5, 12.5)
    m = p.shape(capsule_pts(0, 0, 0, L, r0, r1), style.cloth)
    p.shade([(r0 * 0.35, -30), (30, -30), (30, L + 30), (r1 * 0.3, L + 30)], style.cloth_shade, clip=m)
    if style.kind == "female":
        p.light([(-r0 * 0.7, 6), (-r0 * 0.35, 6), (-r1 * 0.4, L - 6), (-r1 * 0.75, L - 6)], style.cloth_light, 0.6, clip=m, soften=1.5)
    p.line(path((-6, L * 0.62), ((0, L * 0.7), (8, L * 0.66))), (160, 170, 190) if style.kind == "male" else (90, 96, 116), 0.9, clip=m)
    img = p.finish(style.line, LINE_W)
    return img, ((0 - bbox[0]) * k, (0 - bbox[1]) * k)


def paint_forearm(style: CharacterStyle, k: float, ss: int) -> tuple[Image.Image, tuple[float, float]]:
    L = style.arm_l2
    bbox = (-26.0, -22.0, 26.0, L + 16.0)
    p = Part(bbox, k, ss=ss, base=style.cloth)
    fem = style.kind == "female"
    r0, r1 = (12.0, 16.0) if fem else (12.5, 11.0)
    m = p.shape(capsule_pts(0, 0, 0, L + (4 if fem else 0), r0, r1), style.cloth)
    p.shade([(r0 * 0.3, -30), (30, -30), (30, L + 30), (r1 * 0.3, L + 30)], style.cloth_shade, clip=m)
    if fem:
        cuff = [(-24, L - 6), (24, L - 6), (24, L + 26), (-24, L + 26)]
        p.shape(cuff, style.accent, add=False, clip=m)
        p.line([(-r1, L - 6), (r1, L - 6)], style.line, 0.9, clip=m)
    else:
        p.line([(-r1 + 1, L - 9), (r1 - 1, L - 9)], (168, 178, 196), 1.1, clip=m)
        p.line(path((-5, L * 0.35), ((1, L * 0.42), (7, L * 0.38))), (176, 186, 204), 0.8, clip=m)
    img = p.finish(style.line, LINE_W)
    return img, ((0 - bbox[0]) * k, (0 - bbox[1]) * k)


def paint_hand(style: CharacterStyle, k: float, ss: int, shape: str) -> tuple[Image.Image, tuple[float, float]]:
    """Hand drawn with the wrist at the origin and fingers pointing UP (-y); thumb toward -x."""
    s = style.hand_scale
    bbox = (-30.0 * s, -50.0 * s, 30.0 * s, 10.0 * s)
    p = Part(bbox, k, ss=ss, base=style.skin)
    line = style.skin_line
    fw = 3.7 * s

    def finger(bx: float, ang: float, length: float, *, curled: bool = False) -> None:
        by = -21.0 * s
        if curled:
            tip = (bx + 1.0 * s, by - 4.8 * s)
            p.shape(capsule_pts(bx, by + 2 * s, tip[0], tip[1], fw, fw * 0.95), style.skin, stroke=line, stroke_w=INNER_W * 0.85)
            return
        a = math.radians(ang)
        tip = (bx + length * s * math.sin(a), by - length * s * math.cos(a))
        p.shape(capsule_pts(bx, by + 4 * s, tip[0], tip[1], fw, fw * 0.88), style.skin, stroke=line, stroke_w=INNER_W * 0.85)

    bases = (-9.2 * s, -3.1 * s, 3.1 * s, 8.8 * s)
    if shape == "thumb":
        fist = path((-12 * s, -2 * s), ((-13 * s, -14 * s), (-11 * s, -24 * s), (-2 * s, -25 * s)), ((10 * s, -26 * s), (13 * s, -18 * s), (13 * s, -8 * s)),
                    ((12 * s, 2 * s), (0, 3 * s), (-12 * s, -2 * s)))
        fm = p.shape(fist, style.skin)
        for i, fy in enumerate((-20.5, -14.5, -8.5)):
            p.line(path((2 * s, fy * s), ((8 * s, (fy - 1) * s), (13 * s, (fy + 1.2) * s))), line, INNER_W * 0.8, clip=fm)
        p.shade([(4 * s, -30 * s), (20 * s, -30 * s), (20 * s, 6 * s), (4 * s, 6 * s)], style.skin_shade, clip=fm)
        p.shape(capsule_pts(-6 * s, -18 * s, -5 * s, -39 * s, 4.8 * s, 4.0 * s), style.skin, stroke=line, stroke_w=INNER_W * 0.85)
        p.line([(-9.5 * s, -36 * s), (-6 * s, -37.5 * s)], (226, 170, 150), 0.7)
    else:
        if shape == "open":
            for bx, ang, ln in zip(bases, (-11, -3, 5, 13), (17, 19.5, 18, 14.5)):
                finger(bx, ang, ln)
        elif shape == "relax":
            for bx, ang, ln in zip(bases, (-4, -1, 2, 6), (14, 15.5, 14.5, 12)):
                finger(bx, ang, ln)
        elif shape == "point":
            finger(bases[0], -2, 19.5)
            for bx in bases[1:]:
                finger(bx, 0, 0, curled=True)
        elif shape == "count2":
            finger(bases[0], -9, 18.5)
            finger(bases[1], 4, 19.5)
            for bx in bases[2:]:
                finger(bx, 0, 0, curled=True)
        elif shape == "count3":
            finger(bases[0], -12, 17.5)
            finger(bases[1], -1, 19.5)
            finger(bases[2], 9, 18)
            finger(bases[3], 0, 0, curled=True)
        else:  # fist
            for bx in bases:
                finger(bx, 0, 0, curled=True)
        palm = path((-12.5 * s, 2 * s), ((-13.5 * s, -10 * s), (-12.5 * s, -22 * s), (-6 * s, -23.5 * s)),
                    ((6 * s, -24 * s), (12.5 * s, -22 * s), (12.5 * s, -10 * s)), ((12 * s, 2 * s), (0, 4 * s), (-12.5 * s, 2 * s)))
        pm = p.shape(palm, style.skin)
        p.shade([(6 * s, -30 * s), (20 * s, -30 * s), (20 * s, 8 * s), (6 * s, 8 * s)], style.skin_shade, clip=pm)
        if shape == "open":
            p.line(path((-7 * s, -6 * s), ((-2 * s, -12 * s), (5 * s, -14 * s))), (214, 150, 128), 0.75, clip=pm)
        # thumb
        if shape in ("open", "relax"):
            ang = math.radians(-58 if shape == "open" else -30)
            ln = 14.5 * s if shape == "open" else 11 * s
            bx, by = -10.5 * s, -6 * s
            tip = (bx + ln * math.sin(ang), by - ln * math.cos(ang))
            p.shape(capsule_pts(bx, by, tip[0], tip[1], 4.6 * s, 3.9 * s), style.skin, stroke=line, stroke_w=INNER_W * 0.85)
        else:
            p.shape(capsule_pts(-11 * s, -6 * s, 0.5 * s, -17.5 * s, 4.3 * s, 3.8 * s), style.skin, stroke=line,
                    stroke_w=INNER_W * 0.85)
    img = p.finish(style.line, LINE_W * 0.95)
    return img, ((0 - bbox[0]) * k, (0 - bbox[1]) * k)


# --------------------------------------------------------------------------------------------------
# Rig
# --------------------------------------------------------------------------------------------------


@dataclass
class _Sprite:
    img: Image.Image
    pivot: tuple[float, float]


def _scale_sprite(sp: _Sprite, f: float) -> _Sprite:
    if abs(f - 1.0) < 1e-3:
        return sp
    w = max(1, int(round(sp.img.width * f)))
    h = max(1, int(round(sp.img.height * f)))
    return _Sprite(sp.img.resize((w, h), Image.Resampling.LANCZOS), (sp.pivot[0] * w / sp.img.width, sp.pivot[1] * h / sp.img.height))


def _mirror(sp: _Sprite) -> _Sprite:
    return _Sprite(ImageOps.mirror(sp.img), (sp.img.width - sp.pivot[0], sp.pivot[1]))


class _LRU:
    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.d: OrderedDict = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: Any) -> Any:
        with self.lock:
            v = self.d.get(key)
            if v is not None:
                self.d.move_to_end(key)
            return v

    def put(self, key: Any, val: Any) -> None:
        with self.lock:
            self.d[key] = val
            self.d.move_to_end(key)
            while len(self.d) > self.cap:
                self.d.popitem(last=False)


class CharacterRig:
    """Pre-renders all parts once at ``k_max`` (px per unit) and draws posed frames at any k <= k_max."""

    HEAD_PIVOT = (0.0, -24.0)  # in torso units

    def __init__(self, kind: str, *, k_max: float, accent: RGB = (21, 154, 156), ss: int = 3) -> None:
        if kind not in CHARACTER_KINDS:
            raise ValueError(f"Unknown character kind: {kind}")
        self.kind = kind
        self.style = character_style(kind, accent=accent)
        self.k_max = float(k_max)
        st, k = self.style, self.k_max
        ss = 3 if k * 3 <= 7.5 else 2
        self.master: dict[str, _Sprite] = {}
        self.master["torso"] = _Sprite(*paint_torso(st, k, ss))
        self.master["head"] = _Sprite(*paint_head_base(st, k, ss))
        self.master["upper"] = _Sprite(*paint_upper_arm(st, k, ss))
        self.master["fore"] = _Sprite(*paint_forearm(st, k, ss))
        for hs in HAND_SHAPES:
            self.master[f"hand_{hs}"] = _Sprite(*paint_hand(st, k, ss, hs))
        for side, tag in ((1, "r"), (-1, "l")):
            self.master[f"brow_{tag}"] = _Sprite(*paint_brow(st, k, ss, side=side))
            self.master[f"eye_{tag}_closed"] = _Sprite(*paint_eye(st, k, ss, side=side, lid="closed", look="center"))
            for look in EYE_LOOKS:
                for lid in ("open", "half"):
                    self.master[f"eye_{tag}_{lid}_{look}"] = _Sprite(*paint_eye(st, k, ss, side=side, lid=lid, look=look))
        for ms in MOUTH_SHAPES:
            self.master[f"mouth_{ms}"] = _scale_sprite(_Sprite(*paint_mouth(st, k, ss, ms)), 1.2)
        self.anchors = face_anchors(kind)
        self._scaled: dict[float, dict[str, _Sprite]] = {}
        self._lock = threading.Lock()
        self._face_cache = _LRU(96)
        self._torso_cache = _LRU(64)
        self._shadow_cache: dict[float, Image.Image] = {}

    # -- sprite sets per scale
    def sprites(self, k: float) -> dict[str, _Sprite]:
        key = round(k, 4)
        with self._lock:
            got = self._scaled.get(key)
            if got is None:
                f = k / self.k_max
                got = {name: _scale_sprite(sp, f) for name, sp in self.master.items()}
                for name in ("upper", "fore", *[f"hand_{h}" for h in HAND_SHAPES]):
                    got[f"{name}_m"] = _mirror(got[name])
                self._scaled[key] = got
            return got

    def _face(self, k: float, pose: CharacterPose) -> _Sprite:
        import os as _os
        faceless = _os.getenv("ANIMATED_FACELESS", "true").strip().lower() not in ("0", "false", "no", "off")
        if faceless:
            return self.sprites(k)["head"]
        brow_q = round(pose.brow * 4) / 4
        key = (round(k, 4), pose.lid, pose.look, brow_q, pose.mouth)
        got = self._face_cache.get(key)
        if got is not None:
            return got
        sp = self.sprites(k)
        head = sp["head"]
        img = head.img.copy()

        def put(name: str, anchor: tuple[float, float], dy: float = 0.0) -> None:
            s = sp[name]
            dest = (head.pivot[0] + anchor[0] * k, head.pivot[1] + (anchor[1] + dy) * k)
            paste_at(img, s.img, s.pivot, dest)

        for tag in ("r", "l"):
            name = f"eye_{tag}_closed" if pose.lid == "closed" else f"eye_{tag}_{pose.lid}_{pose.look}"
            put(name, self.anchors[f"eye_{tag}"])
            put(f"brow_{tag}", self.anchors[f"brow_{tag}"], dy=-4.5 * brow_q + (1.2 if pose.lid == "half" else 0.0))
        put(f"mouth_{pose.mouth}", self.anchors["mouth"])
        got = _Sprite(img, head.pivot)
        self._face_cache.put(key, got)
        return got

    def _torso(self, k: float, sway_q: float, breath_q: float) -> _Sprite:
        key = (round(k, 4), sway_q, breath_q)
        got = self._torso_cache.get(key)
        if got is not None:
            return got
        base = self.sprites(k)["torso"]
        img, pivot = base.img, base.pivot
        if breath_q > 0:
            sy = 1.0 + 0.012 * breath_q
            sx = 1.0 + 0.006 * breath_q
            img = img.resize((int(round(img.width * sx)), int(round(img.height * sy))), Image.Resampling.BILINEAR)
            pivot = (pivot[0] * sx, pivot[1] * sy)
        img, pivot = rotate_about(img, pivot, sway_q)
        got = _Sprite(img, pivot)
        self._torso_cache.put(key, got)
        return got

    def contact_shadow(self, k: float) -> Image.Image:
        key = round(k, 4)
        img = self._shadow_cache.get(key)
        if img is None:
            img = soft_blob(int(300 * k), int(40 * k), (10, 16, 30), 70)
            self._shadow_cache[key] = img
        return img

    # -- per-frame draw
    def joint_positions(self, pose: CharacterPose) -> dict[str, tuple[float, float]]:
        """Torso-unit positions (after sway about the waist and body offset) of the main joints."""
        waist = (0.0, 200.0)
        breath_up = -2.2 * pose.breath
        a = math.radians(pose.sway)

        def tf(p: tuple[float, float]) -> tuple[float, float]:
            x, y = p[0] - waist[0], p[1] - waist[1]
            # CCW on screen (y down): x' = x cos + y sin, y' = -x sin + y cos
            xr = x * math.cos(a) + y * math.sin(a)
            yr = -x * math.sin(a) + y * math.cos(a)
            return (xr + waist[0] + pose.x, yr + waist[1] + pose.y)

        out = {"neck": tf((0.0, 0.0)), "head": tf((self.HEAD_PIVOT[0], self.HEAD_PIVOT[1] + breath_up + pose.head_dy))}
        for side, arm, tag in ((1, pose.near, "near"), (-1, pose.far, "far")):
            pts = arm_points(self.style, arm, side=side)
            for name, pt in pts.items():
                out[f"{tag}_{name}"] = tf((pt[0], pt[1] + breath_up * 0.6))
        return out

    def draw(self, canvas: Image.Image, pose: CharacterPose, origin: tuple[float, float], k: float) -> dict[str, tuple[float, float]]:
        """Draw the character with its torso origin (neck base, before offsets) at ``origin`` px."""
        sp = self.sprites(k)
        j = self.joint_positions(pose)

        def px(p: tuple[float, float]) -> tuple[float, float]:
            return (origin[0] + p[0] * k, origin[1] + p[1] * k)

        sway_q = round(pose.sway * 5) / 5
        breath_q = round(pose.breath * 4) / 4
        torso = self._torso(k, sway_q, breath_q)
        paste_at(canvas, torso.img, torso.pivot, px(j["neck"]))
        face = self._face(k, pose)
        himg, hpiv = rotate_about(face.img, face.pivot, pose.sway + pose.head_tilt)
        paste_at(canvas, himg, hpiv, px(j["head"]))
        # far arm first (behind), then near arm
        for tag, arm, side in (("far", pose.far, -1), ("near", pose.near, 1)):
            suffix = "" if side > 0 else "_m"
            for part, phi, joint in (("upper", arm.upper, "shoulder"), ("fore", arm.fore, "elbow"),
                                     (f"hand_{arm.shape}", arm.hand, "wrist")):
                s = sp[part + suffix]
                ang = side * phi + pose.sway
                if part.startswith("hand_"):
                    ang -= 180.0  # hand sprites are drawn pointing up
                img, piv = rotate_about(s.img, s.pivot, ang)
                paste_at(canvas, img, piv, px(j[f"{tag}_{joint}"]))
        return {name: px(p) for name, p in j.items()}


def idle_arm() -> ArmPose:
    return ArmPose(14.0, -62.0, -80.0, "relax")


__all__ = [
    "ArmPose",
    "CHARACTER_KINDS",
    "CharacterPose",
    "CharacterRig",
    "CharacterStyle",
    "EYE_LOOKS",
    "HAND_SHAPES",
    "MOUTH_SHAPES",
    "arm_points",
    "character_style",
    "direction",
    "idle_arm",
    "lerp_arm",
    "phi_towards",
    "replace",
    "solve_arm_ik",
]
