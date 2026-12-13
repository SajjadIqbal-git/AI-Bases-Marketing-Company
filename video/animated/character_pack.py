"""3D character packs: one realistic stylised 3D character, rendered once, reused by every video.

A pack is a set of images of the SAME character (generated with an image model, then edited from the
base image so identity, lighting and framing stay locked):

* ``base``      - neutral waist-up pose, mouth closed (also the M/B/P mouth shape and the idle pose)
* visemes       - mouth shapes for lip sync: ah, ee, oh, oo, fv, ss
* ``blink``     - eyes closed
* poses         - gestures: point_left, point_right, explain, wave, count, welcome, thumbs

``build_pack`` generates whatever raw image is missing (each one is paid, so raw images are cached
on disk and a half-finished build resumes for free). ``process_pack`` then aligns every variant to the
base, cleans the cut-out alpha, finds the mouth and eyes from the edit differences, cuts feathered,
colour-matched mouth/eye patches and "face-locks" every pose (pastes the base face) so a mouth patch
always sits perfectly on any pose. ``load_pack`` returns the processed pack for the renderer.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageFilter

from video.animated.character_images import IMAGE_COST_ESTIMATE_USD, CharacterImageError, generate_image
from video.persona import normalize_age_group, normalize_gender, resolve_persona

logger = logging.getLogger("postroom.video.character_pack")

PACK_ROOT = Path(__file__).resolve().parents[2] / "assets" / "characters"
PACK_VERSION = 1

VISEMES: tuple[str, ...] = ("ah", "ee", "oh", "oo", "fv", "ss")
POSES: tuple[str, ...] = ("point_left", "point_right", "explain", "wave", "count", "welcome", "thumbs")
RAW_NAMES: tuple[str, ...] = ("base", *(f"mouth_{v}" for v in VISEMES), "blink", *(f"pose_{p}" for p in POSES))
IMAGES_PER_PACK = len(RAW_NAMES)

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.Lock())


# ------------------------------------------------------------------------------------------ prompt spec

_STYLE = (
    "Premium 3D CGI character render in the style of a modern high-end animated feature film, semi-realistic "
    "proportions (realistic head-to-body ratio, natural-sized eyes, not chibi, not exaggerated), detailed skin "
    "with soft subsurface scattering, finely modelled fabric folds."
)
_FRAMING = (
    "Waist-up medium shot, body and face facing the camera straight on, looking directly into the lens, mouth "
    "gently closed with a slight pleasant smile, both hands loosely clasped in front of the waist. Soft studio "
    "key light from front-left, gentle rim light. The character is isolated on a fully transparent background "
    "(no backdrop, no floor, no shadow, no props). Centered, head in the upper third, generous margin above the "
    "head. No text, no logo."
)


def pack_key(gender: str | None, age_group: str | None) -> str:
    return f"{normalize_gender(gender)}_{normalize_age_group(age_group)}"


def base_prompt(gender: str, age_group: str) -> str:
    persona = resolve_persona(gender, age_group)
    if persona.gender == "male":
        who = (
            f"A friendly, confident Saudi businessman {persona.age_phrase}, wearing a crisp white thobe and a "
            "red-and-white checkered shemagh with a black agal."
        )
        if persona.age_group == "senior":
            who = who.replace("crisp white thobe", "crisp white thobe with an elegant dark bisht over it")
    else:
        who = (
            f"A friendly, confident Saudi businesswoman {persona.age_phrase}, wearing an elegant black abaya with "
            "subtle embroidery and a neatly wrapped modest black hijab that frames her face; face fully visible, "
            "natural light makeup."
        )
    return f"{_STYLE} {who} {_FRAMING}"


def _keep(subject: str, *, keep_mouth: bool = True, keep_eyes: bool = True, keep_arms: bool = True) -> str:
    parts = ["same face"]
    if keep_eyes:
        parts.append("eyes and eyebrows")
    if keep_mouth:
        parts.append("mouth")
    parts += ["head position and angle", "headwear", "clothing"]
    if keep_arms:
        parts.append("arms and hands")
    parts += ["lighting", "framing and the transparent background"]
    return f"Keep everything else exactly identical: {', '.join(parts)}. Same image size, same {subject}."


_VISEME_DESC = {
    "ah": "mid-speech on the vowel 'AH': jaw dropped open naturally, upper teeth and tongue softly visible inside the open mouth",
    "ee": "mid-speech saying 'EE': lips stretched a little wider, teeth visible and almost together, mouth slightly open",
    "oh": "mid-speech saying 'OH': lips rounded into an open oval, jaw moderately open",
    "oo": "mid-speech saying 'OO': lips pushed forward and puckered into a small round opening, jaw nearly closed",
    "fv": "mid-speech saying 'F': upper front teeth gently resting on the lower lip, mouth slightly open",
    "ss": "mid-speech on a soft consonant like 'S' or 'T': lips slightly parted, teeth just visible and nearly together",
}

_POSE_DESC = {
    "point_left": (
        "raises the arm on the viewer's LEFT side of the image and points with the index finger toward the left "
        "edge of the frame at shoulder height, as if presenting information shown next to {obj}; the other arm "
        "stays relaxed"
    ),
    "point_right": (
        "raises the arm on the viewer's RIGHT side of the image and points with the index finger toward the right "
        "edge of the frame at shoulder height, as if presenting information shown next to {obj}; the other arm "
        "stays relaxed"
    ),
    "explain": (
        "both forearms raised to chest height with palms open and facing slightly upward, as if explaining an "
        "idea to the viewer"
    ),
    "wave": (
        "raises the hand on the viewer's right side up beside the shoulder, open palm facing the camera, in a "
        "friendly hello wave; the other arm relaxed"
    ),
    "count": (
        "raises one hand to chest height holding up the index finger as if making the point 'number one'; the "
        "other hand relaxed at the waist"
    ),
    "welcome": (
        "opens both arms outward and slightly down to the sides, palms facing forward, in a warm welcoming gesture"
    ),
    "thumbs": "raises one hand to chest height giving a confident thumbs-up; the other arm relaxed",
}


def edit_prompt(name: str, gender: str) -> str:
    pos = "his" if normalize_gender(gender) == "male" else "her"
    obj = "him" if pos == "his" else "her"
    subj = "he" if pos == "his" else "she"
    if name.startswith("mouth_"):
        v = name.split("_", 1)[1]
        return (
            f"Edit this image. Change ONLY {pos} mouth and jaw: {subj} is {_VISEME_DESC[v]}. "
            + _keep("character", keep_mouth=False)
        )
    if name == "blink":
        return (
            f"Edit this image. Change ONLY {pos} eyes: BOTH eyes (left AND right) fully closed at the same time in a "
            "natural relaxed blink, both upper eyelids completely down, symmetrical, eyelashes resting on the lower "
            "lids. Not a wink. " + _keep("character", keep_eyes=False)
        )
    if name.startswith("pose_"):
        p = name.split("_", 1)[1]
        return (
            f"Edit this image. Change ONLY {pos} arms and hands: {subj} {_POSE_DESC[p].format(obj=obj)}. Keep the head, "
            "face, facial expression, closed mouth, headwear, body position, clothing, lighting, framing and the "
            "transparent background exactly identical. Same image size. Clean crisp cut-out edges: no glow, no "
            "halo, no smoke, no leftover traces of the original arm position; everything outside the character "
            "stays fully transparent."
        )
    raise ValueError(f"unknown pack image {name}")


# ------------------------------------------------------------------------------------------ build (paid)


def pack_dir(key: str) -> Path:
    return PACK_ROOT / key


def missing_raw_images(key: str) -> list[str]:
    raw = pack_dir(key) / "raw"
    return [n for n in RAW_NAMES if not (raw / f"{n}.png").is_file()]


def estimate_pack_cost(key: str) -> float:
    """Up-front cost of the images still missing for this pack (0.0 once the pack exists)."""
    return round(len(missing_raw_images(key)) * IMAGE_COST_ESTIMATE_USD, 3)


def build_pack(
    key: str,
    *,
    max_spend_usd: float | None = None,
    on_cost: Callable[[str, float], None] | None = None,
    workers: int = 4,
) -> float:
    """Generate the missing raw images for a pack. Returns the dollars spent in this call.

    Each generated image is written to disk immediately, so an interrupted or failed build never pays twice.
    ``max_spend_usd`` stops before starting an image that could exceed the budget.
    """
    gender, age = key.split("_", 1)
    raw = pack_dir(key) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    spent = 0.0
    spent_lock = threading.Lock()

    def _gen(name: str, refs: list[bytes] | None) -> None:
        nonlocal spent
        with spent_lock:
            if max_spend_usd is not None and spent + IMAGE_COST_ESTIMATE_USD > max_spend_usd + 1e-9:
                raise CharacterImageError(f"character pack budget ${max_spend_usd:.2f} reached")
        prompt = base_prompt(gender, age) if name == "base" else edit_prompt(name, gender)
        res = generate_image(prompt, reference_images=refs, aspect_ratio="2:3", transparent=True)
        tmp = raw / f"{name}.png.tmp"
        tmp.write_bytes(res.data)
        tmp.replace(raw / f"{name}.png")
        with spent_lock:
            spent += res.cost_usd
        if on_cost:
            on_cost(name, res.cost_usd)
        logger.info("Character pack %s: generated %s ($%.4f via %s)", key, name, res.cost_usd, res.provider)

    with _lock_for(key):
        if not (raw / "base.png").is_file():
            _gen("base", None)
        base_bytes = (raw / "base.png").read_bytes()
        todo = [n for n in missing_raw_images(key) if n != "base"]
        if todo:
            errors: list[Exception] = []
            with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="char-pack") as pool:
                futs = [pool.submit(_gen, n, [base_bytes]) for n in todo]
                for f in futs:
                    try:
                        f.result()
                    except Exception as exc:  # noqa: BLE001
                        errors.append(exc)
            if errors and missing_raw_images(key):
                raise CharacterImageError(f"{len(errors)} pack image(s) failed: {errors[0]}")
    return round(spent, 5)


# ------------------------------------------------------------------------------------------ processing (free)


PAD_X, PAD_TOP = 160, 48  # transparent margin so re-framed edits (raised hands) never get clipped


def _rgba(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGBA")
        if size is not None and im.size != size:
            im = im.resize(size, Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (im.width + 2 * PAD_X, im.height + PAD_TOP), (0, 0, 0, 0))
        canvas.paste(im, (PAD_X, PAD_TOP))
        return np.asarray(canvas).astype(np.float32)


def main_component_mask(alpha: np.ndarray, *, thresh: float = 150.0, step: int = 4) -> np.ndarray:
    """0..1 mask of the opaque region connected to the character's torso (drops stray blotches/haze)."""
    from PIL import ImageDraw

    H, W = alpha.shape
    small = Image.fromarray(((alpha >= thresh) * 255).astype(np.uint8)).resize((W // step, H // step), Image.Resampling.NEAREST)
    sw, sh = small.size
    arr = np.asarray(small)
    # Seed: the most central opaque pixel in the torso band (60-75% height).
    band = arr[int(sh * 0.6) : int(sh * 0.75)]
    ys, xs = np.nonzero(band)
    if xs.size == 0:
        return np.ones_like(alpha, dtype=np.float32)
    i = int(np.argmin(np.abs(xs - sw / 2)))
    seed = (int(xs[i]), int(ys[i]) + int(sh * 0.6))
    ImageDraw.floodfill(small, seed, 128, thresh=0)
    keep = Image.fromarray(((np.asarray(small) == 128) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
    keep = keep.resize((W, H), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(2))
    return np.asarray(keep).astype(np.float32) / 255.0


def clean_alpha(arr: np.ndarray, lo: float = 90.0, hi: float = 230.0) -> np.ndarray:
    """Remove the haze / stray blotches some edits leave around the cut-out; keep edges anti-aliased."""
    out = arr.copy()
    a = out[..., 3]
    a = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    a = a * a * (3 - 2 * a)  # smoothstep keeps anti-aliased edges soft
    a = a * main_component_mask(arr[..., 3])
    out[..., 3] = a * 255.0
    return out


def _gray(arr: np.ndarray) -> np.ndarray:
    a = arr[..., 3:4] / 255.0
    rgb = arr[..., :3] * a + 128.0 * (1 - a)  # compare on a neutral grey so transparent areas match
    return rgb.mean(-1)


def find_shift(img: np.ndarray, ref: np.ndarray, region: tuple[int, int, int, int], search: int = 14) -> tuple[int, int]:
    """Integer (dx, dy) that best moves ``img`` onto ``ref`` inside ``region`` (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = region
    g_img = _gray(img)[::2, ::2]
    g_ref = _gray(ref)[::2, ::2]
    rx0, ry0, rx1, ry1 = x0 // 2, y0 // 2, x1 // 2, y1 // 2
    s = search // 2
    target = g_ref[ry0:ry1, rx0:rx1]
    best, best_d = (0, 0), float("inf")
    H, W = g_img.shape
    for dy in range(-s, s + 1):
        for dx in range(-s, s + 1):
            ys0, xs0 = ry0 - dy, rx0 - dx
            if ys0 < 0 or xs0 < 0 or ys0 + target.shape[0] > H or xs0 + target.shape[1] > W:
                continue
            d = float(np.abs(g_img[ys0 : ys0 + target.shape[0], xs0 : xs0 + target.shape[1]] - target).mean())
            if d < best_d:
                best_d, best = d, (dx, dy)
    return best[0] * 2, best[1] * 2


def scale_about(arr: np.ndarray, s: float, cx: float, cy: float) -> np.ndarray:
    """Scale an RGBA float image by ``s`` about (cx, cy), keeping the canvas size."""
    if abs(s - 1.0) < 1e-4:
        return arr
    H, W = arr.shape[:2]
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    # PIL affine maps output -> input coordinates.
    a = 1.0 / s
    im = im.transform((W, H), Image.Transform.AFFINE, (a, 0, cx - a * cx, 0, a, cy - a * cy), resample=Image.Resampling.BICUBIC)
    return np.asarray(im).astype(np.float32)


def _best_shift(g_img: np.ndarray, target: np.ndarray, ox: int, oy: int, rng: int, cx: int = 0, cy: int = 0) -> tuple[float, int, int]:
    """Exhaustive integer shift search of ``target`` (placed at ox, oy in ref space) inside ``g_img``."""
    th, tw = target.shape
    H, W = g_img.shape
    best = (float("inf"), 0, 0)
    for dy in range(cy - rng, cy + rng + 1):
        for dx in range(cx - rng, cx + rng + 1):
            ys0, xs0 = oy - dy, ox - dx
            if ys0 < 0 or xs0 < 0 or ys0 + th > H or xs0 + tw > W:
                continue
            d = float(np.abs(g_img[ys0 : ys0 + th, xs0 : xs0 + tw] - target).mean())
            if d < best[0]:
                best = (d, dx, dy)
    return best


def find_similarity(img: np.ndarray, ref: np.ndarray, region: tuple[int, int, int, int]) -> tuple[float, int, int, float]:
    """Best (scale, dx, dy, error) aligning ``img`` to ``ref`` on ``region`` (edits sometimes re-frame).

    Coarse-to-fine: scale x shift on 8x-downsampled grey images (shift range +-96 px), then the shift is
    refined at 2x around the winner. Runs in a second or two per image.
    """
    x0, y0, x1, y1 = region
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    H, W = ref.shape[:2]

    def _small_gray(arr: np.ndarray, k: int) -> Image.Image:
        return Image.fromarray(_gray(arr).astype(np.float32), "F").resize((W // k, H // k), Image.Resampling.BILINEAR)

    def _scaled(g: Image.Image, s: float, k: int) -> np.ndarray:
        if abs(s - 1.0) < 1e-4:
            return np.asarray(g)
        a = 1.0 / s
        ccx, ccy = cx / k, cy / k
        return np.asarray(g.transform(g.size, Image.Transform.AFFINE, (a, 0, ccx - a * ccx, 0, a, ccy - a * ccy),
                                      resample=Image.Resampling.BILINEAR))

    k = 8
    ref8 = np.asarray(_small_gray(ref, k))
    img8 = _small_gray(img, k)
    tgt8 = ref8[y0 // k : y1 // k, x0 // k : x1 // k]
    best = (float("inf"), 1.0, 0, 0)
    for s in np.arange(0.84, 1.161, 0.02):
        e, dx, dy = _best_shift(_scaled(img8, float(s), k), tgt8, x0 // k, y0 // k, 12)
        if e < best[0]:
            best = (e, float(s), dx * k, dy * k)
    _, s0, dx0, dy0 = best
    # Refine scale (+-0.01) and shift (+-10 px at 2x) around the coarse answer.
    ref2 = np.asarray(_small_gray(ref, 2))
    img2 = _small_gray(img, 2)
    tgt2 = ref2[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2]
    fine = (float("inf"), s0, dx0, dy0)
    for s in (s0 - 0.01, s0, s0 + 0.01):
        e, dx, dy = _best_shift(_scaled(img2, float(s), 2), tgt2, x0 // 2, y0 // 2, 5, dx0 // 2, dy0 // 2)
        if e < fine[0]:
            fine = (e, float(s), dx * 2, dy * 2)
    return fine[1], fine[2], fine[3], fine[0]


def shift_image(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    if dx == 0 and dy == 0:
        return arr
    out = np.zeros_like(arr)
    H, W = arr.shape[:2]
    xs0, xs1 = max(0, -dx), min(W, W - dx)
    ys0, ys1 = max(0, -dy), min(H, H - dy)
    out[ys0 + dy : ys1 + dy, xs0 + dx : xs1 + dx] = arr[ys0:ys1, xs0:xs1]
    return out


def locate_change(diffs: list[np.ndarray], guess: tuple[float, float], sigma: float, iters: int = 4) -> tuple[float, float, float, float]:
    """Centre and spread (cx, cy, sx, sy) of the region that changed across edits, refined around ``guess``."""
    d = np.sum(diffs, axis=0)
    H, W = d.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = guess
    sx = sy = sigma
    for _ in range(iters):
        w = d * np.exp(-(((xx - cx) ** 2) + ((yy - cy) ** 2)) / (2 * (sigma * 1.2) ** 2))
        w = w * (w > np.percentile(w, 99.0))
        tot = float(w.sum())
        if tot <= 0:
            break
        cx = float((w * xx).sum() / tot)
        cy = float((w * yy).sum() / tot)
        sx = float(np.sqrt((w * (xx - cx) ** 2).sum() / tot))
        sy = float(np.sqrt((w * (yy - cy) ** 2).sum() / tot))
    return cx, cy, max(sx, 6.0), max(sy, 6.0)


def ellipse_mask(shape: tuple[int, int], cx: float, cy: float, rx: float, ry: float, feather: float,
                 power: float = 2.0) -> np.ndarray:
    """Feathered ellipse (power 2) or rounded rectangle / superellipse (power 4+) mask in 0..1."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = (np.abs((xx - cx) / max(rx, 1)) ** power + np.abs((yy - cy) / max(ry, 1)) ** power) ** (1.0 / power)
    edge = max(feather / max(rx, ry, 1), 1e-3)
    m = np.clip((1.0 - r) / edge, 0.0, 1.0)
    return m * m * (3 - 2 * m)


def color_match(patch: np.ndarray, ref: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Scale patch RGB so its average over ``ring`` matches the reference (kills exposure seams)."""
    w = ring[..., None]
    tot = float(ring.sum())
    if tot < 50:
        return patch
    mp = (patch[..., :3] * w).sum((0, 1)) / tot
    mr = (ref[..., :3] * w).sum((0, 1)) / tot
    gain = np.clip(mr / np.maximum(mp, 1.0), 0.88, 1.12)
    out = patch.copy()
    out[..., :3] = np.clip(out[..., :3] * gain, 0, 255)
    return out


@dataclass
class CharacterPack:
    key: str
    gender: str
    age_group: str
    size: tuple[int, int]
    base: Image.Image
    poses: dict[str, Image.Image]
    mouths: dict[str, Image.Image]  # RGBA patches (alpha = blend mask), placed at mouth_box
    blink: Image.Image | None
    mouth_box: tuple[int, int, int, int]
    eye_box: tuple[int, int, int, int]
    head_top: int  # first opaque row of the head (for framing)
    meta: dict = field(default_factory=dict)

    def pose(self, name: str) -> Image.Image:
        return self.poses.get(name) or self.base


def process_pack(key: str) -> dict:
    """Align, clean and cut the raw images into a render-ready pack (free, deterministic)."""
    d = pack_dir(key)
    raw = d / "raw"
    if missing_raw_images(key):
        raise FileNotFoundError(f"character pack {key} is incomplete: {missing_raw_images(key)}")
    out = d / "processed"
    out.mkdir(parents=True, exist_ok=True)
    with Image.open(raw / "base.png") as _b:
        raw_size = _b.size
    base = clean_alpha(_rgba(raw / "base.png"))
    H, W = base.shape[:2]
    alpha_rows = np.nonzero(base[..., 3].max(axis=1) > 128)[0]
    head_top = int(alpha_rows[0]) if alpha_rows.size else 0
    # Head region used for alignment: centred, from the top of the head to ~40% of the image.
    head_region = (int(W * 0.3), max(0, head_top), int(W * 0.7), int(H * 0.42))

    def _aligned(name: str) -> np.ndarray:
        img = clean_alpha(_rgba(raw / f"{name}.png", raw_size))
        s, dx, dy, err = find_similarity(img, base, head_region)
        if abs(s - 1.0) > 1e-4 or dx or dy:
            logger.info("Character pack %s: aligned %s (scale %.2f, shift %d,%d, err %.1f)", key, name, s, dx, dy, err)
        cx, cy = (head_region[0] + head_region[2]) / 2, (head_region[1] + head_region[3]) / 2
        return shift_image(scale_about(img, s, cx, cy), dx, dy)

    def _diff(img: np.ndarray) -> np.ndarray:
        dd = np.abs(img[..., :3] - base[..., :3]).mean(-1) * (np.minimum(img[..., 3], base[..., 3]) / 255.0)
        return np.asarray(Image.fromarray(np.clip(dd, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))).astype(np.float32)

    mouths_raw = {v: _aligned(f"mouth_{v}") for v in VISEMES}
    blink_raw = _aligned("blink")
    head_h = max(60.0, H * 0.42 - head_top)
    # First guesses from typical waist-up framing, refined from the actual edit differences.
    mcx, mcy, msx, msy = locate_change([_diff(m) for m in mouths_raw.values()], (W * 0.5, head_top + head_h * 0.62), sigma=W * 0.06)
    ecx, ecy, esx, esy = locate_change([_diff(blink_raw)], (mcx, mcy - head_h * 0.25), sigma=W * 0.06)
    face_w = max(80.0, raw_size[0] * 0.22)
    mrx = float(np.clip(msx * 2.6, face_w * 0.28, face_w * 0.48))
    mry = float(np.clip(msy * 2.6, face_w * 0.22, face_w * 0.42))
    mcy_adj = mcy + mry * 0.12  # the jaw drops: favour the chin side
    erx = float(np.clip(esx * 2.6, face_w * 0.60, face_w * 0.80))
    ery = float(np.clip(esy * 2.8, face_w * 0.13, face_w * 0.24))

    def _box(cx: float, cy: float, rx: float, ry: float) -> tuple[int, int, int, int]:
        return (max(0, int(cx - rx - 4)), max(0, int(cy - ry - 4)), min(W, int(cx + rx + 4)), min(H, int(cy + ry + 4)))

    mbox = _box(mcx, mcy_adj, mrx, mry)
    ebox = _box(ecx, ecy, erx, ery)
    m_mask = ellipse_mask((H, W), mcx, mcy_adj, mrx, mry, feather=mrx * 0.45)
    m_ring = ellipse_mask((H, W), mcx, mcy_adj, mrx * 1.25, mry * 1.25, feather=4) * (1 - ellipse_mask((H, W), mcx, mcy_adj, mrx * 0.95, mry * 0.95, feather=4))
    e_mask = ellipse_mask((H, W), ecx, ecy, erx, ery, feather=ery * 0.7, power=4.0)
    e_ring = ellipse_mask((H, W), ecx, ecy, erx * 1.15, ery * 1.5, feather=4, power=4.0) * (1 - e_mask)

    def _patch(img: np.ndarray, mask: np.ndarray, ring: np.ndarray, box: tuple[int, int, int, int]) -> Image.Image:
        img = color_match(img, base, ring)
        x0, y0, x1, y1 = box
        crop = img[y0:y1, x0:x1].copy()
        crop[..., 3] = mask[y0:y1, x0:x1] * 255.0 * (base[y0:y1, x0:x1, 3] / 255.0)
        return Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8), "RGBA")

    Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGBA").save(out / "base.png")
    for v, img in mouths_raw.items():
        _patch(img, m_mask, m_ring, mbox).save(out / f"mouth_{v}.png")
    _patch(blink_raw, e_mask, e_ring, ebox).save(out / "blink.png")

    # Face lock: every pose gets the base face (eyes + mouth + cheeks), so patches always line up.
    fcx, fcy = (mcx + ecx) / 2, (mcy_adj + ecy) / 2
    frx = max(mrx, erx) * 1.25
    fry = (mcy_adj + mry - (ecy - ery)) / 2 * 1.2
    f_mask = ellipse_mask((H, W), fcx, fcy, frx, fry, feather=frx * 0.35)
    f_ring = ellipse_mask((H, W), fcx, fcy, frx * 1.2, fry * 1.2, feather=4) * (1 - ellipse_mask((H, W), fcx, fcy, frx, fry, feather=4))
    pose_meta = {}
    # Outside the base silhouette only the moved arms belong to a pose, and they are fully opaque: anything
    # semi-transparent there is edit haze. Inside it (slightly dilated) the normal cleaned alpha is kept.
    inside = np.asarray(
        Image.fromarray((base[..., 3] > 128).astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(2))
    ).astype(np.float32) / 255.0
    for p in POSES:
        img = _aligned(f"pose_{p}")
        a = img[..., 3] / 255.0
        strict = np.clip((a - 0.82) / 0.16, 0.0, 1.0)
        img[..., 3] = (a * inside + strict * a * (1 - inside)) * 255.0
        # Match the pose to the base around the face, then paste the base face in.
        img = color_match(img, base, f_ring)
        fm = f_mask[..., None]
        locked = img.copy()
        locked[..., :3] = base[..., :3] * fm + img[..., :3] * (1 - fm)
        locked[..., 3] = np.maximum(img[..., 3], base[..., 3] * f_mask)
        Image.fromarray(np.clip(locked, 0, 255).astype(np.uint8), "RGBA").save(out / f"pose_{p}.png")
        pose_meta[p] = {"diff": round(float(_diff(img).mean()), 2)}
    meta = {
        "version": PACK_VERSION,
        "key": key,
        "size": [W, H],
        "mouth_box": list(mbox),
        "eye_box": list(ebox),
        "mouth_center": [round(mcx, 1), round(mcy_adj, 1)],
        "eye_center": [round(ecx, 1), round(ecy, 1)],
        "head_top": head_top,
        "poses": pose_meta,
    }
    (out / "pack.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    logger.info("Character pack %s processed: mouth box %s, eye box %s", key, mbox, ebox)
    return meta


_LOADED: dict[str, CharacterPack] = {}


def pack_ready(key: str) -> bool:
    return (pack_dir(key) / "processed" / "pack.json").is_file() or not missing_raw_images(key)


def load_pack(key: str) -> CharacterPack:
    """Load (processing first if needed) a pack. Raises FileNotFoundError when raw images are missing."""
    cached = _LOADED.get(key)
    if cached is not None:
        return cached
    proc = pack_dir(key) / "processed"
    meta_path = proc / "pack.json"
    meta = None
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("version") != PACK_VERSION:
                meta = None
        except ValueError:
            meta = None
    if meta is None:
        meta = process_pack(key)

    def _img(name: str) -> Image.Image:
        with Image.open(proc / f"{name}.png") as im:
            return im.convert("RGBA")

    gender, age = key.split("_", 1)
    pack = CharacterPack(
        key=key,
        gender=gender,
        age_group=age,
        size=(int(meta["size"][0]), int(meta["size"][1])),
        base=_img("base"),
        poses={p: _img(f"pose_{p}") for p in POSES},
        mouths={v: _img(f"mouth_{v}") for v in VISEMES},
        blink=_img("blink"),
        mouth_box=tuple(meta["mouth_box"]),
        eye_box=tuple(meta["eye_box"]),
        head_top=int(meta.get("head_top", 0)),
        meta=meta,
    )
    _LOADED[key] = pack
    return pack


def ensure_pack(
    gender: str | None,
    age_group: str | None,
    *,
    max_spend_usd: float | None = None,
    on_cost: Callable[[str, float], None] | None = None,
) -> tuple[CharacterPack, float]:
    """Build (if needed) and load the pack for this persona. Returns (pack, dollars spent now)."""
    key = pack_key(gender, age_group)
    spent = 0.0
    if missing_raw_images(key):
        if os.getenv("VIDEO_TEST_MODE", "false").strip().lower() in ("1", "true", "yes", "on"):
            raise CharacterImageError(
                f"Character '{key}' has not been created yet and test mode blocks paid image generation."
            )
        spent = build_pack(key, max_spend_usd=max_spend_usd, on_cost=on_cost)
    return load_pack(key), spent


__all__ = [
    "CharacterPack",
    "IMAGES_PER_PACK",
    "PACK_ROOT",
    "POSES",
    "VISEMES",
    "build_pack",
    "ensure_pack",
    "estimate_pack_cost",
    "load_pack",
    "missing_raw_images",
    "pack_key",
    "pack_ready",
    "process_pack",
]
