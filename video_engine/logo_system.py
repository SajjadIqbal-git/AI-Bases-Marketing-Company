"""Centralized transparent brand-logo preparation and compositing system.

Guarantees:
- Genuine RGBA PNG with transparent alpha channel (corner flood-fill removes
  unwanted near-white/uniform backgrounds WITHOUT erasing interior white strokes).
- Excess transparent margins trimmed cleanly; aspect ratio always preserved.
- Zero hardcoded company/brand names: strictly resolves the active tenant logo.
- Supports Pillow compositing for images (1:1, 16:9, 9:16) and CPU-only FFmpeg
  overlay filter expressions for videos.
"""

from __future__ import annotations

import io
import logging
from collections import deque
from pathlib import Path
from typing import Any

from PIL import Image

logger = logging.getLogger("postroom.video_engine.logo_system")
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _is_bg_pixel(r: int, g: int, b: int, a: int, white_threshold: int) -> bool:
    if a <= 12:
        return True
    # Near-white / very light neutral background pixels only
    return r >= white_threshold and g >= white_threshold and b >= white_threshold and (max(r, g, b) - min(r, g, b)) <= 22


def prepare_transparent_logo(
    logo_path: str | Path,
    output_path: str | Path | None = None,
    *,
    white_threshold: int = 238,
    margin_px: int = 4,
) -> Path:
    """Create a trimmed, genuine-alpha transparent PNG from an uploaded brand logo.

    Uses edge-connected BFS flood-fill so interior white elements (e.g., white
    letter interiors or highlights inside the mark) remain intact.
    """
    src = Path(logo_path)
    if not src.is_file():
        raise FileNotFoundError(f"Brand logo not found: {src}")

    im = Image.open(src).convert("RGBA")
    w, h = im.size
    px = im.load()
    assert px is not None

    # Seed BFS from every border pixel that looks transparent or near-white background.
    visited = bytearray(w * h)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        for y in (0, h - 1):
            r, g, b, a = px[x, y]
            if _is_bg_pixel(r, g, b, a, white_threshold):
                idx = y * w + x
                if not visited[idx]:
                    visited[idx] = 1
                    q.append((x, y))
    for y in range(h):
        for x in (0, w - 1):
            r, g, b, a = px[x, y]
            if _is_bg_pixel(r, g, b, a, white_threshold):
                idx = y * w + x
                if not visited[idx]:
                    visited[idx] = 1
                    q.append((x, y))

    while q:
        cx, cy = q.popleft()
        r, g, b, a = px[cx, cy]
        px[cx, cy] = (r, g, b, 0)
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if 0 <= nx < w and 0 <= ny < h:
                nidx = ny * w + nx
                if not visited[nidx]:
                    nr, ng, nb, na = px[nx, ny]
                    if _is_bg_pixel(nr, ng, nb, na, white_threshold):
                        visited[nidx] = 1
                        q.append((nx, ny))

    # Trim excess transparent margins cleanly
    bbox = im.getbbox()
    if bbox is not None:
        x0 = max(0, bbox[0] - margin_px)
        y0 = max(0, bbox[1] - margin_px)
        x1 = min(w, bbox[2] + margin_px)
        y1 = min(h, bbox[3] + margin_px)
        im = im.crop((x0, y0, x1, y1))

    out = Path(output_path) if output_path is not None else src.with_name(f"{src.stem}_transparent.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, format="PNG")
    return out


def verify_transparent_logo(logo_path: str | Path) -> dict[str, Any]:
    """Inspect a PNG logo and report alpha-channel and corner-transparency facts."""
    p = Path(logo_path)
    im = Image.open(p)
    rgba = im.convert("RGBA")
    w, h = rgba.size
    corners = [rgba.getpixel((x, y))[3] for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))]
    alpha_band = rgba.getchannel("A")
    extrema = alpha_band.getextrema()
    return {
        "path": str(p),
        "mode": im.mode,
        "has_alpha": "A" in im.getbands(),
        "size": [w, h],
        "aspect_ratio": round(w / max(1, h), 4),
        "alpha_min_max": [extrema[0], extrema[1]],
        "transparent_corners": sum(1 for a in corners if a == 0),
    }


def _resolve_corner_pos(
    canvas_w: int,
    canvas_h: int,
    logo_w: int,
    logo_h: int,
    corner: str,
    margin_ratio: float,
) -> tuple[int, int]:
    mx = max(12, int(canvas_w * margin_ratio))
    my = max(12, int(canvas_h * margin_ratio))
    c = (corner or "top_right").lower()
    if c == "top_left":
        return mx, my
    if c == "bottom_left":
        return mx, max(0, canvas_h - logo_h - my)
    if c == "bottom_right":
        return max(0, canvas_w - logo_w - mx), max(0, canvas_h - logo_h - my)
    if c == "center":
        return (canvas_w - logo_w) // 2, (canvas_h - logo_h) // 2
    return max(0, canvas_w - logo_w - mx), my


def composite_logo_on_image(
    base_image: Image.Image,
    logo_path: str | Path,
    *,
    corner: str = "top_right",
    width_ratio: float = 0.18,
    max_height_ratio: float = 0.12,
    margin_ratio: float = 0.04,
) -> Image.Image:
    """Composite the official transparent PNG logo onto an image with zero distortion or box."""
    src = Path(logo_path)
    if not src.is_file():
        return base_image
    canvas = base_image.convert("RGBA").copy()
    logo = Image.open(src).convert("RGBA")

    cw, ch = canvas.size
    target_w = max(24, cw * width_ratio)
    target_h = max(16, ch * max_height_ratio)
    ratio = min(target_w / max(1, logo.width), target_h / max(1, logo.height))
    lw = max(1, int(round(logo.width * ratio)))
    lh = max(1, int(round(logo.height * ratio)))
    logo_resized = logo.resize((lw, lh), Image.Resampling.LANCZOS)

    x, y = _resolve_corner_pos(cw, ch, lw, lh, corner, margin_ratio)
    canvas.alpha_composite(logo_resized, dest=(x, y))
    return canvas


def composite_logo_on_image_bytes(
    image_bytes: bytes,
    logo_path: str | Path,
    *,
    corner: str = "top_right",
    width_ratio: float = 0.18,
    max_height_ratio: float = 0.12,
    margin_ratio: float = 0.04,
) -> bytes:
    """Composite a transparent PNG logo onto raw image bytes and return PNG bytes."""
    if not image_bytes or not logo_path or not Path(logo_path).is_file():
        return image_bytes
    base = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    out = composite_logo_on_image(
        base,
        logo_path,
        corner=corner,
        width_ratio=width_ratio,
        max_height_ratio=max_height_ratio,
        margin_ratio=margin_ratio,
    )
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def build_ffmpeg_logo_overlay_filter(
    video_w: int,
    video_h: int,
    *,
    logo_width_ratio: float = 0.16,
    margin_ratio: float = 0.04,
    corner: str = "top_right",
    alpha: float = 1.0,
) -> str:
    """Return a Windows CPU-safe FFmpeg filtergraph expression preserving PNG alpha transparency."""
    lw = max(24, int(round(video_w * logo_width_ratio)))
    mx = max(12, int(round(video_w * margin_ratio)))
    my = max(12, int(round(video_h * margin_ratio)))
    c = (corner or "top_right").lower()
    if c == "top_left":
        pos = f"{mx}:{my}"
    elif c == "bottom_left":
        pos = f"{mx}:H-h-{my}"
    elif c == "bottom_right":
        pos = f"W-w-{mx}:H-h-{my}"
    elif c == "center":
        pos = "(W-w)/2:(H-h)/2"
    else:
        pos = f"W-w-{mx}:{my}"
    a = max(0.0, min(1.0, float(alpha)))
    if a < 0.999:
        return f"[1:v]format=rgba,scale={lw}:-1,colorchannelmixer=aa={a:.2f}[lg];[0:v][lg]overlay={pos}:format=auto"
    return f"[1:v]format=rgba,scale={lw}:-1[lg];[0:v][lg]overlay={pos}:format=auto"


def resolve_company_transparent_logo(company_id: int | None, explicit_path: str = "") -> str:
    """Resolve and return the active tenant's transparent logo PNG path (zero cross-tenant fallback)."""
    candidate = ""
    if explicit_path and Path(explicit_path).is_file():
        candidate = str(Path(explicit_path).resolve())
    elif company_id is not None:
        try:
            import db

            asset = db.get_active_brand_asset(int(company_id), "logo")
            if asset and int(asset.get("company_id", -1)) == int(company_id):
                raw = Path(str(asset.get("storage_key") or ""))
                p = raw if raw.is_file() else (_REPO_ROOT / raw)
                if p.is_file():
                    candidate = str(p.resolve())
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not lookup brand logo for company_id=%s: %s", company_id, exc)
    if not candidate:
        return ""
    cand_path = Path(candidate)
    if cand_path.stem.endswith("_transparent"):
        return str(cand_path)
    trans = cand_path.with_name(f"{cand_path.stem}_transparent.png")
    if trans.is_file():
        return str(trans)
    return str(prepare_transparent_logo(candidate, trans))


__all__ = [
    "build_ffmpeg_logo_overlay_filter",
    "composite_logo_on_image",
    "composite_logo_on_image_bytes",
    "prepare_transparent_logo",
    "resolve_company_transparent_logo",
    "verify_transparent_logo",
]
