"""Free sample footage for test mode (VIDEO_TEST_MODE=true).

Two sources, best first:

1. Pixabay stock video (free API key from https://pixabay.com/api/docs/, ``PIXABAY_API_KEY``): real moving
   footage matching each scene's visual prompt. Search results and downloads are cached in the job
   folder; every Pixabay error (auth, 429 rate limit, network, no results) makes the caller fall back.
2. A local layered render: an out-of-focus "room" with camera drift, people-like silhouettes passing at
   mid depth and bokeh lights sliding the other way (parallax). Built from the prompt so every scene
   looks different. Never mistaken for real output: the caller tags it "TEST MODE - sample footage".
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import threading
from pathlib import Path
from typing import Any

import httpx

from video.providers.base import VideoProviderError
from video.providers.stock_provider import pick_best_mp4, search_videos, stock_configured

logger = logging.getLogger("postroom.video.sample_footage")

_LOCK = threading.Lock()
MAX_STOCK_BYTES = 80 * 1024 * 1024
_ASPECT_SIZE = {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (720, 720)}

# Camera/film/production words that describe HOW to shoot, not WHAT is in frame (useless for search).
_NOISE_WORDS = {
    "slow", "slowly", "dolly", "dollies", "tracking", "track", "shot", "shots", "camera", "orbit", "orbits",
    "gimbal", "handheld", "crane", "drone", "aerial", "close", "closeup", "medium", "wide", "macro", "angle",
    "depth", "field", "shallow", "natural", "light", "lighting", "motion", "movement", "smooth", "text",
    "readable", "film", "look", "cinematic", "photoreal", "realistic", "footage", "scene", "frame", "focus",
    "soft", "warm", "warmly", "gentle", "gently", "over", "shoulder", "push", "pushes", "glides", "gliding",
    "moving", "forward", "sideways", "slides", "the", "and", "with", "from", "into", "onto", "through", "while",
    "his", "her", "their", "its", "who", "one", "others", "other", "each", "then", "very", "toward", "towards",
    "after", "before", "around", "across", "past", "under", "above", "behind", "near", "for", "on", "in", "at",
    "a", "an", "of", "to", "as", "is", "are", "no", "on-screen", "logos", "watermarks", "letters", "words",
    "35mm", "mood", "confident", "celebratory", "briskly", "brisk", "bright", "modern", "golden", "hour",
    "forties", "thirties", "fifties", "twenties", "seconds", "second", "continuous", "vivid", "specific",
    "absolutely", "screen", "screens", "style", "tone",
}


def stock_available() -> bool:
    """True when free stock footage (Pixabay) is configured."""
    return stock_configured()


def stock_query(prompt: str) -> str:
    """Turn a cinematic visual prompt into a short stock-footage search ("saudi businessman office lobby")."""
    words = re.findall(r"[a-z]{3,}", (prompt or "").lower())
    picked: list[str] = []
    for w in words:
        if w in _NOISE_WORDS or w in picked:
            continue
        picked.append(w)
        if len(picked) >= 4:
            break
    return " ".join(picked) or "business office meeting"


def _search_cached(query: str, cache_dir: Path) -> list[dict[str, Any]]:
    key = hashlib.sha1(f"pixabay|{query}".encode()).hexdigest()[:16]
    cache = cache_dir / f"search_{key}.json"
    if cache.is_file():
        try:
            return list(json.loads(cache.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    videos = search_videos(query, per_page=15)
    slim = [{"id": v["id"], "files": v["files"]} for v in videos]
    try:
        cache.write_text(json.dumps(slim), encoding="utf-8")
    except OSError:
        pass
    return slim


def _download(url: str, dest: Path) -> None:
    part = dest.with_suffix(".part")
    total = 0
    try:
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            with client.stream("GET", url) as r:
                if r.status_code != 200:
                    raise VideoProviderError(f"Stock clip download failed: HTTP {r.status_code}")
                with part.open("wb") as fh:
                    for chunk in r.iter_bytes(65536):
                        total += len(chunk)
                        if total > MAX_STOCK_BYTES:
                            raise VideoProviderError("Stock clip is too large.")
                        fh.write(chunk)
        if total == 0:
            raise VideoProviderError("Stock clip download was empty.")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)


def fetch_stock_clip(prompt: str, aspect: str, *, cache_dir: Path) -> Path | None:
    """A real stock clip for this scene (downloaded once per job), or None when nothing matches.

    Scenes of one job get different clips where possible. Raises on Pixabay/network errors so the caller
    can fall back to the local render.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    tw, th = _ASPECT_SIZE.get(aspect, (1280, 720))
    query = stock_query(prompt)
    short = " ".join(query.split()[:2])
    queries = [q for q in dict.fromkeys([query, short, "business office people"]) if q]
    used_file = cache_dir / "used.json"

    chosen: tuple[int, str] | None = None
    for q in queries:
        videos = _search_cached(q, cache_dir)
        candidates = [(int(v["id"]), pick_best_mp4(v, tw, th)) for v in videos]
        candidates = [(vid, url) for vid, url in candidates if url]
        if not candidates:
            continue
        with _LOCK:
            try:
                used = set(json.loads(used_file.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                used = set()
            fresh = [c for c in candidates if c[0] not in used]
            chosen = fresh[0] if fresh else candidates[len(used) % len(candidates)]
            used.add(chosen[0])
            try:
                used_file.write_text(json.dumps(sorted(used)), encoding="utf-8")
            except OSError:
                pass
        break
    if chosen is None:
        return None
    vid, url = chosen
    dest = cache_dir / f"stock_{vid}.mp4"
    if not dest.is_file():
        _download(url, dest)
    logger.info("TEST MODE: Pixabay clip %s for query %r", vid, query)
    return dest


# --------------------------------------------------------------------------------------------------
# Local moving placeholder
# --------------------------------------------------------------------------------------------------

_PALETTES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
    # (top, bottom, light) colours
    "golden": ((62, 44, 30), (196, 140, 84), (255, 205, 140)),
    "dusk": ((18, 22, 48), (92, 60, 110), (255, 170, 120)),
    "office": ((34, 46, 58), (150, 162, 170), (235, 240, 245)),
    "boardroom": ((26, 34, 44), (118, 104, 92), (250, 226, 190)),
    "night": ((8, 12, 26), (34, 52, 88), (120, 180, 255)),
    "daylight": ((96, 128, 150), (214, 220, 222), (255, 250, 236)),
}


def _palette_for(prompt: str, rng: random.Random) -> tuple[tuple[int, int, int], ...]:
    low = (prompt or "").lower()
    for key, words in (
        ("golden", ("golden", "sunset", "sunrise", "warm")),
        ("dusk", ("dusk", "evening")),
        ("night", ("night", "neon")),
        ("boardroom", ("boardroom", "meeting", "handshake", "shaking hands")),
        ("daylight", ("daylight", "window light", "bright", "skyline", "aerial", "drone")),
        ("office", ("office", "lobby", "desk", "laptop")),
    ):
        if any(w in low for w in words):
            return _PALETTES[key]
    return _PALETTES[rng.choice(sorted(_PALETTES))]


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))  # type: ignore[return-value]


def placeholder_layers(prompt: str, w: int, h: int, tmp: Path) -> tuple[Path, Path, Path]:
    """Background room (wider than the frame), mid-depth silhouettes and foreground bokeh, as PNGs."""
    from PIL import Image, ImageDraw, ImageFilter

    rng = random.Random(int(hashlib.sha1((prompt or "scene").encode()).hexdigest()[:12], 16))
    top, bottom, light = _palette_for(prompt, rng)

    # 1) Background: out-of-focus interior - gradient, tall windows with light, floor, furniture blocks.
    bw, bh = int(w * 1.5), int(h * 1.3)
    bg = Image.new("RGB", (bw, bh))
    d = ImageDraw.Draw(bg)
    for y in range(bh):
        d.line([(0, y), (bw, y)], fill=_mix(top, bottom, y / bh))
    horizon = int(bh * rng.uniform(0.55, 0.68))
    x = rng.randint(-40, 40)
    while x < bw:
        win_w = rng.randint(bw // 14, bw // 7)
        bright = rng.uniform(0.35, 0.9)
        d.rectangle([x, int(bh * 0.08), x + win_w, horizon], fill=_mix(bottom, light, bright))
        x += win_w + rng.randint(bw // 60, bw // 22)
    d.rectangle([0, horizon, bw, bh], fill=_mix(top, bottom, 0.35))
    for _ in range(rng.randint(4, 7)):  # desks / sofas / planters
        fx = rng.randint(0, bw)
        fw = rng.randint(bw // 12, bw // 5)
        fh = rng.randint(bh // 14, bh // 6)
        d.rounded_rectangle([fx, horizon - fh // 2, fx + fw, horizon + fh], radius=fh // 4,
                            fill=_mix(top, (0, 0, 0), rng.uniform(0.1, 0.5)))
    bg = bg.filter(ImageFilter.GaussianBlur(max(6, w // 70)))

    # 2) Mid layer: people-like silhouettes walking past (soft focus), wider so they travel across frame.
    mw, mh = int(w * 2.0), int(h * 1.0)
    mid = Image.new("RGBA", (mw, mh), (0, 0, 0, 0))
    for i in range(rng.randint(4, 6)):
        cx = int(mw * (i + rng.uniform(0.2, 0.8)) / 6)
        scale = rng.uniform(0.55, 0.95)
        ph = int(mh * scale)
        pw = int(ph * 0.28)
        base = mh + int(mh * rng.uniform(0.02, 0.2))
        tone = _mix(top, (0, 0, 0), rng.uniform(0.45, 0.8))
        alpha = rng.randint(170, 235)
        head = int(pw * 0.42)
        top_y = base - ph
        layer = Image.new("RGBA", (mw, mh), (0, 0, 0, 0))  # one opaque figure, then blended at `alpha`
        ld = ImageDraw.Draw(layer)
        ld.ellipse([cx - head // 2, top_y, cx + head // 2, top_y + int(head * 1.15)], fill=(*tone, 255))
        ld.ellipse([cx - int(pw * 0.62), top_y + int(head * 1.1), cx + int(pw * 0.62), top_y + int(head * 2.2)],
                   fill=(*tone, 255))  # shoulders
        ld.rounded_rectangle([cx - pw // 2, top_y + int(head * 1.5), cx + pw // 2, base], radius=pw // 4,
                             fill=(*tone, 255))
        layer.putalpha(layer.getchannel("A").point(lambda v, a=alpha: v * a // 255))
        mid.alpha_composite(layer)
    mid = mid.filter(ImageFilter.GaussianBlur(max(4, w // 110)))

    # 3) Foreground: bokeh light discs drifting the other way.
    fw_, fh_ = int(w * 2.2), int(h * 1.2)
    fg = Image.new("RGBA", (fw_, fh_), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fg)
    for _ in range(rng.randint(26, 40)):
        r = rng.randint(max(6, w // 60), max(12, w // 14))
        cx, cy = rng.randint(0, fw_), rng.randint(0, fh_)
        col = _mix(light, (255, 255, 255), rng.uniform(0.0, 0.4))
        fd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*col, rng.randint(40, 120)))
    fg = fg.filter(ImageFilter.GaussianBlur(max(3, w // 160)))

    paths = (tmp / "ph_bg.png", tmp / "ph_mid.png", tmp / "ph_fg.png")
    bg.save(paths[0])
    mid.save(paths[1])
    fg.save(paths[2])
    return paths


__all__ = ["fetch_stock_clip", "placeholder_layers", "stock_available", "stock_query"]
