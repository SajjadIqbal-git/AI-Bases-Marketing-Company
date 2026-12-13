"""Realistic style: real stock footage per scene, a free FLUX still when nothing matches, Ken Burns camera
moves, crossfades and drifting light particles.

Visual search, per scene, best first (:func:`realistic_visuals`):

1. Pixabay clips whose tags match one of the scene's stock queries (:func:`stock_queries` asks the free LLM
   for 3 short queries a stock site would tag);
2. clips downloaded once by hand into ``assets/footage`` (matched by file-name words);
3. a free Cloudflare AI still for niche scenes (FLUX.1 schnell, then two backup image models);
4. photos already in ``assets/scenes``.

If no visual can be found at all, :class:`~video_engine.errors.FreeVideoError` is raised and the pipeline
renders the video in the 2D style instead.
"""

from __future__ import annotations

import json
import logging
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from video_engine import ai_clients
from video_engine.ai_clients import ChatFn, Footage
from video_engine.config import FOOTAGE_DIR, SCENES_DIR, limits
from video_engine.errors import FreeVideoError
from video_engine.renderers.base import BgStream, Opener, SceneFeeder, ease

logger = logging.getLogger("postroom.video_engine.realistic")

XFADE = 0.5  # seconds of background crossfade after each cut
OVERSCAN = 1.16  # source is scaled to cover the frame * this, leaving room for zoom and pan

# Camera / framing words the planner writes ("A medium shot of ...") that no stock site tags clips with.
_SHOT_WORDS = frozenset("medium shot close closeup up wide angle over shoulder aerial view pov cinematic footage "
                        "establishing tracking slow motion".split())


# ------------------------------------------------------------------------------------ footage matching

def search_terms(text: str, *, max_words: int = 4) -> str:
    """Short stock-footage query from a scene description ("Saudi accountant reviewing invoices at a desk")."""
    words = [w for w in re.findall(r"[A-Za-z]+", text or "")
             if w.lower() not in ai_clients.STOPWORDS | _SHOT_WORDS]
    return " ".join(words[:max_words]) or "business office"


def local_footage(query: str, aspect: str, *, skip: set[str] | None = None) -> Footage | None:
    """A hand-downloaded clip in ``assets/footage`` whose file name shares the most words with ``query``
    (orientation words in the name - "portrait" / "vertical" / "landscape" - break ties)."""
    if not FOOTAGE_DIR.is_dir():
        return None
    want = {w.lower() for w in re.findall(r"[A-Za-z]+", query) if w.lower() not in ai_clients.STOPWORDS}
    if not want:
        return None
    orient = {"portrait", "vertical"} if aspect == "9:16" else {"landscape", "horizontal"}
    best: tuple[int, int, Path] | None = None
    for p in sorted(FOOTAGE_DIR.rglob("*")):
        if p.suffix.lower() not in (".mp4", ".mov", ".webm") or (skip and f"library:{p.stem}" in skip):
            continue
        name = {w.lower() for w in re.findall(r"[A-Za-z]+", p.stem)}
        score = len(want & name)
        if score and (best is None or (score, len(orient & name)) > best[:2]):
            best = (score, len(orient & name), p)
    return Footage(best[2], "video", "library", "", uid=f"library:{best[2].stem}") if best else None


def library_images(aspect: str = "") -> list[Path]:
    """Photoreal stills in ``assets/scenes`` (the last-resort, always-free source); images whose orientation
    matches ``aspect`` come first."""
    if not SCENES_DIR.is_dir():
        return []
    imgs = sorted(p for p in SCENES_DIR.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    if not aspect:
        return imgs
    want_portrait = aspect == "9:16"

    def portrait(p: Path) -> bool:
        try:
            with Image.open(p) as im:
                return im.height > im.width
        except OSError:
            return False

    match = [p for p in imgs if portrait(p) == want_portrait]
    return match + [p for p in imgs if p not in match]


def find_footage(query: str, aspect: str, *, image_prompt: str = "", skip: set[str] | None = None,
                 min_seconds: float = 4.0, allow_ai: bool = True) -> Footage | None:
    """Real footage first (Pixabay - one retry on rate limits - then ``assets/footage``), then a free AI still
    (Cloudflare) when ``allow_ai``. None if no source works."""
    for fn in (ai_clients.search_pixabay_video,):
        hit = None
        for attempt in range(2):
            try:
                hit = fn(query, aspect, min_seconds=min_seconds, skip=skip)
                break
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429 and attempt == 0:
                    time.sleep(ai_clients.retry_after(exc.response))
                    continue
                logger.warning("%s failed for %r: %s", fn.__name__, query, ai_clients.safe_error(exc))
                break
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                logger.warning("%s failed for %r: %s", fn.__name__, query, ai_clients.safe_error(exc))
                if attempt == 0 and isinstance(exc, httpx.TransportError):
                    time.sleep(2.0)
                    continue
                break
        if hit is not None:
            return hit
    hit = local_footage(query, aspect, skip=skip)
    if hit is not None or not allow_ai:
        return hit
    try:
        return ai_clients.cloudflare_image(image_prompt or query, aspect)
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.warning("Cloudflare image failed: %s", ai_clients.safe_error(exc))
    return None


_QUERY_SYSTEM = (
    "You pick stock-footage search queries. For each scene, give 3 short queries (2-3 common English words) "
    "that stock video sites such as Pixabay tag their clips with: concrete people, places, objects and actions "
    "(e.g. 'businessman laptop', 'city traffic night', 'office meeting', 'cashier shop', 'calculator invoice'). "
    "No brand names, no city names, no abstract words (compliance, growth, solution). Most specific first, most "
    'generic last. Reply as JSON: {"scenes": [["q1", "q2", "q3"], ...]} with one entry per scene, in order.'
)


def stock_queries(plan: Any, chat: ChatFn | None = None) -> list[list[str]]:
    """Stock-site search queries per scene (one free LLM call); falls back to words from the scene text."""
    fallback = [[search_terms(b.visual or b.say, max_words=3), search_terms(b.visual or b.say, max_words=2),
                 "business office"] for b in plan.beats]
    lines = "\n".join(f"{i + 1}. shows: {b.visual or '-'} | narration: {b.say}" for i, b in enumerate(plan.beats))
    try:
        raw = (chat or ai_clients.free_chat())(_QUERY_SYSTEM, f"Scenes:\n{lines}")
        m = re.search(r"\{.*\}", raw or "", re.DOTALL)
        scenes = json.loads(m.group(0)).get("scenes") if m else None
    except (FreeVideoError, ValueError, AttributeError) as exc:
        logger.warning("Stock query planner failed, using scene words: %s", exc)
        scenes = None
    out = []
    for i, fb in enumerate(fallback):
        got = scenes[i] if isinstance(scenes, list) and i < len(scenes) and isinstance(scenes[i], list) else []
        qs = [re.sub(r"[^A-Za-z ]", " ", str(q)).strip() for q in got]
        qs = [" ".join(q.split()[:4]) for q in qs if q]
        out.append(list(dict.fromkeys(qs + fb[1:]))[:5] if qs else fb)
    return out


def realistic_visuals(plan: Any, aspect_ratio: str, work: Path) -> tuple[list[Footage], dict[str, Path]]:
    """Per scene: tag-matched stock footage (every query), else a free FLUX still, else a library photo.
    Returns (footage per scene, ``set_name -> file``). Cached in ``work/visuals.json`` / ``queries.json``."""
    vis_file = work / "visuals.json"
    cached = json.loads(vis_file.read_text(encoding="utf-8")) if vis_file.is_file() else {}
    used: set[str] = set()
    footage: list[Footage] = []
    backdrops: dict[str, Path] = {}
    library = library_images(aspect_ratio)
    q_file = work / "queries.json"
    queries: list[list[str]] | None = None
    if any(f"scene{i}" not in cached for i in range(len(plan.beats))):
        if q_file.is_file():
            queries = json.loads(q_file.read_text(encoding="utf-8"))
        else:
            queries = stock_queries(plan)
            q_file.write_text(json.dumps(queries, indent=1), encoding="utf-8")
        logger.info("Stock queries: %s", queries)
    for i, b in enumerate(plan.beats):
        key = f"scene{i}"
        if key in cached and Path(cached[key]["path"]).is_file():
            c = cached[key]
            f = Footage(Path(c["path"]), c["kind"], c["source"], c["credit"], uid=c.get("uid", ""))
        else:
            desc = b.visual or b.say
            f = None
            qs = queries[i] if queries and i < len(queries) else [search_terms(desc, max_words=3), "business office"]
            for q in qs:  # real footage for every query first; only then a free AI still for niche scenes
                f = find_footage(q, aspect_ratio, skip=used, allow_ai=False)
                if f is not None:
                    break
            if f is None:
                try:
                    f = ai_clients.cloudflare_image(f"Photorealistic cinematic film still, {desc}. Saudi Arabia, modern "
                                                    "Riyadh setting, natural light. No text, no logos, no watermark.",
                                                    aspect_ratio)
                except Exception as exc:  # noqa: BLE001 - fall through to the photo library
                    logger.warning("Cloudflare still failed for scene %d: %s", i, ai_clients.safe_error(exc))
            if f is None and library:
                f = Footage(library[i % len(library)], "image", "library", "")
            if f is None:
                raise FreeVideoError("No visual source: add a free PIXABAY_API_KEY (or Cloudflare keys) to .env, "
                                     "or put clips in assets/footage / photos in assets/scenes.")
            cached[key] = {"path": str(f.path), "kind": f.kind, "source": f.source, "credit": f.credit, "uid": f.key()}
            vis_file.write_text(json.dumps(cached, indent=1), encoding="utf-8")
        used.add(f.key())
        footage.append(f)
        backdrops[key] = f.path
    logger.info("Free scene visuals: %s", [f.source for f in footage])
    return footage, backdrops


def credits_line(items: list[Footage]) -> str:
    """Unique credits of the footage used, joined for ``<name>_credits.txt``."""
    seen: list[str] = []
    for f in items:
        if f.credit and f.credit not in seen:
            seen.append(f.credit)
    return "; ".join(seen)


# ------------------------------------------------------------------------------------ camera motion

def ken_burns_params(index: int) -> tuple[float, float, tuple[float, float], tuple[float, float]]:
    """(zoom at start, zoom at end, pan start, pan end) for scene ``index``. Pan values are fractions of the
    free margin (-1..1). Alternates zoom in / zoom out and rotates the pan direction so cuts feel varied."""
    zoom_in = index % 2 == 0
    z0, z1 = (1.0, 1.12) if zoom_in else (1.12, 1.02)
    dirs = [((-0.6, 0.0), (0.6, 0.0)), ((0.0, 0.5), (0.0, -0.5)), ((0.6, -0.3), (-0.6, 0.3)),
            ((-0.4, -0.5), (0.4, 0.4))]
    p0, p1 = dirs[index % len(dirs)]
    return z0, z1, p0, p1


class KenBurns:
    """Multi-axis camera move (zoom + pan) over one scene."""

    def __init__(self, W: int, H: int, t0: float, t1: float, index: int, strength: float = 1.0) -> None:
        self.W, self.H, self.t0 = W, H, t0
        self.dur = max(0.5, t1 - t0 + XFADE)
        z0, z1, p0, p1 = ken_burns_params(index)
        self.z0, self.z1 = 1.0 + (z0 - 1.0) * strength, 1.0 + (z1 - 1.0) * strength
        self.p0 = (p0[0] * strength, p0[1] * strength)
        self.p1 = (p1[0] * strength, p1[1] * strength)

    def apply(self, src: Image.Image, t: float) -> Image.Image:
        """Crop-resize window of ``src`` (already >= frame * OVERSCAN) for time ``t``; sub-pixel smooth."""
        p = ease((t - self.t0) / self.dur)
        zoom = self.z0 + (self.z1 - self.z0) * p
        px = self.p0[0] + (self.p1[0] - self.p0[0]) * p
        py = self.p0[1] + (self.p1[1] - self.p0[1]) * p
        base = min(src.width / self.W, src.height / self.H)  # src px per frame px when the frame covers src
        a = base / max(1.0, zoom)  # zoom 1 = widest view; pan room grows as the camera pushes in
        vw, vh = self.W * a, self.H * a  # visible window in src px
        mx, my = (src.width - vw) / 2, (src.height - vh) / 2
        cx = src.width / 2 + px * mx
        cy = src.height / 2 + py * my
        return src.transform((self.W, self.H), Image.Transform.AFFINE,
                             (a, 0, cx - vw / 2, 0, a, cy - vh / 2), resample=Image.Resampling.BILINEAR)


def _cover(img: Image.Image, W: int, H: int, overscan: float = OVERSCAN) -> Image.Image:
    k = max(W / img.width, H / img.height) * overscan
    return img.resize((max(1, int(img.width * k)), max(1, int(img.height * k))), Image.Resampling.LANCZOS)


class ImageStream:
    """A still with a Ken Burns move."""

    def __init__(self, path: Path, W: int, H: int, t0: float, t1: float, index: int) -> None:
        with Image.open(path) as im:
            self.src = _cover(im.convert("RGB"), W, H)
        self.kb = KenBurns(W, H, t0, t1, index)

    def get(self, t: float) -> Image.Image:
        return self.kb.apply(self.src, t)

    def close(self) -> None:
        pass


class VideoStream:
    """Sequential FFmpeg decode of a clip (looped if shorter than the scene) + a gentle camera move."""

    def __init__(self, clip: Path, ffmpeg_exe: str, W: int, H: int, fps: int, t0: float, t1: float, index: int,
                 overscan: float = 1.08) -> None:
        self.W, self.H = W, H
        self.sw = int(math.ceil(W * overscan / 2) * 2)
        self.sh = int(math.ceil(H * overscan / 2) * 2)
        self.kb = KenBurns(W, H, t0, t1, index, strength=0.5)
        dur = max(0.5, t1 - t0 + XFADE + 0.5)
        self.proc: subprocess.Popen | None = subprocess.Popen(
            [ffmpeg_exe, "-v", "error", "-threads", str(limits().ffmpeg_threads), "-stream_loop", "-1", "-i", str(clip),
             "-t", f"{dur:.2f}", "-an",
             "-vf", f"scale={self.sw}:{self.sh}:force_original_aspect_ratio=increase:flags=bicubic,"
                    f"crop={self.sw}:{self.sh},fps={fps},eq=saturation=1.05:contrast=1.03",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.last: Image.Image | None = None

    def get(self, t: float) -> Image.Image | None:
        if self.proc is not None and self.proc.stdout is not None:
            n = self.sw * self.sh * 3
            buf = self.proc.stdout.read(n)
            if len(buf) == n:
                self.last = Image.frombuffer("RGB", (self.sw, self.sh), buf).copy()
        if self.last is None:
            return None
        return self.kb.apply(self.last, t)

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:  # noqa: BLE001 - already gone
                pass
            self.proc = None


def realistic_opener(tl: Any, ffmpeg_exe: str) -> Opener:
    """Per scene: footage (VideoStream) or a still (ImageStream); None = the timeline's own gradient."""
    def open_beat(bi: int) -> BgStream | None:
        st = tl.beats[bi]
        name = st.beat.set_name
        clip = tl.video_bgs.get(name)
        if clip is not None:
            return VideoStream(clip, ffmpeg_exe, tl.W, tl.H, tl.fps, st.t0, st.t1, bi)
        path = tl._backdrops.get(name)
        if path is not None:
            return ImageStream(Path(path), tl.W, tl.H, st.t0, st.t1, bi)
        return None

    return open_beat


def realistic_feeder(tl: Any, ffmpeg_exe: str) -> SceneFeeder:
    """Background feeder for the realistic style; also turns on the drifting light particles."""
    tl.fx_light = True
    return SceneFeeder(tl, realistic_opener(tl, ffmpeg_exe), xfade=XFADE)


__all__ = [
    "ImageStream", "KenBurns", "VideoStream", "XFADE", "credits_line", "find_footage", "ken_burns_params",
    "library_images", "local_footage", "realistic_feeder", "realistic_opener", "realistic_visuals", "search_terms",
    "stock_queries",
]
