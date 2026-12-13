"""Free realistic stock video for the app: Pixabay Videos API + local FFmpeg formatting ($0).

Pixabay footage is free for commercial use. The API key travels in the query string, so error messages
here never include the request URL or the response body.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

import httpx

from video.composer import ASPECT_DIMENSIONS, check_ffmpeg_available, probe_media_file
from video.providers.base import (
    VideoAuthError,
    VideoProviderError,
    VideoRateLimitError,
    VideoTimeoutError,
    VideoValidationError,
)

STOCK_PROVIDER = "stock"
STOCK_MODEL_ID = "stock/realistic-v1"
PIXABAY_VIDEOS_URL = "https://pixabay.com/api/videos/"


def pixabay_api_key() -> str:
    return os.getenv("PIXABAY_API_KEY", "").strip()


def stock_configured() -> bool:
    """True when free stock footage (Pixabay) can be searched."""
    return bool(pixabay_api_key())


def extract_search_query(prompt: str, company: dict[str, Any] | None = None) -> str:
    """A concise English search query (up to 4 keywords) from the prompt or the company profile."""
    raw = f"{prompt or ''} {(company or {}).get('what_they_do') or ''}".lower()
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "your", "our",
        "create", "video", "about", "professional", "promotional", "social",
        "media", "post", "avoid", "claims", "make", "business", "company",
    }
    seen: list[str] = []
    for w in re.findall(r"[a-z]{3,}", raw):
        if w not in stop and w not in seen:
            seen.append(w)
        if len(seen) >= 4:
            break
    return " ".join(seen) or "corporate office meeting"


def search_videos(query: str, *, per_page: int = 15) -> list[dict[str, Any]]:
    """Pixabay video hits as ``{"id", "tags", "duration", "files": [{"url", "width", "height"}]}``."""
    key = pixabay_api_key()
    if not key:
        raise VideoAuthError("PIXABAY_API_KEY is not configured in .env.")
    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(PIXABAY_VIDEOS_URL, params={"key": key, "q": query[:100], "safesearch": "true",
                                                          "per_page": max(3, min(200, per_page))})
    except httpx.TimeoutException as exc:
        raise VideoTimeoutError("Pixabay API request timed out.") from exc
    except httpx.HTTPError as exc:
        raise VideoProviderError(f"Pixabay network error ({type(exc).__name__}).") from exc
    if resp.status_code in (400, 401, 403) and "key" in resp.text.lower():
        raise VideoAuthError("Pixabay rejected PIXABAY_API_KEY. Check the key in .env.")
    if resp.status_code == 429:
        raise VideoRateLimitError("Pixabay rate limit reached (429). Please retry shortly.")
    if resp.status_code != 200:
        raise VideoProviderError(f"Pixabay API error {resp.status_code}.")
    out = []
    for v in (resp.json() or {}).get("hits") or []:
        files = [
            {"url": f.get("url"), "width": int(f.get("width") or 0), "height": int(f.get("height") or 0)}
            for f in (v.get("videos") or {}).values() if isinstance(f, dict) and f.get("url")
        ]
        if v.get("id") and files:
            out.append({"id": int(v["id"]), "tags": str(v.get("tags") or ""),
                        "duration": float(v.get("duration") or 0), "files": files})
    return out


def pick_best_mp4(video: dict[str, Any], target_w: int, target_h: int) -> str | None:
    """URL of the rendition closest to the target size (anything over 1920 px is avoided: slow on a CPU)."""
    files = [f for f in video.get("files") or [] if f.get("url")]
    if not files:
        return None

    def score(f: dict[str, Any]) -> tuple[int, int]:
        w, h = int(f.get("width") or 0), int(f.get("height") or 0)
        return (1 if max(w, h) > 1920 else 0, abs(w - target_w) + abs(h - target_h))

    return str(min(files, key=score)["url"])


class StockVideoProvider:
    """Fetches a royalty-free Pixabay clip for the prompt and formats it with local FFmpeg."""

    def render_realistic_video(
        self,
        *,
        prompt: str,
        company: dict[str, Any] | None,
        duration: int,
        aspect_ratio: str,
        output_path: Path,
        work_dir: Path,
        cancel_check: Callable[[], bool] | None = None,
    ) -> Path:
        if aspect_ratio not in ASPECT_DIMENSIONS:
            raise VideoValidationError(f"Unsupported aspect_ratio: {aspect_ratio}")
        if not (5 <= int(duration) <= 60):
            raise VideoValidationError(f"Unsupported duration {duration}s (allowed 5-60s).")

        ff, _ = check_ffmpeg_available()
        tw, th = ASPECT_DIMENSIONS[aspect_ratio]
        videos = search_videos(extract_search_query(prompt, company)) or search_videos("corporate office business")
        mp4_url = next((u for u in (pick_best_mp4(v, tw, th) for v in videos) if u), None)
        if not mp4_url:
            raise VideoProviderError("No matching stock videos found for this prompt.")

        work_dir.mkdir(parents=True, exist_ok=True)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        raw_clip = work_dir / "stock_raw.mp4"
        tmp_out = output_path.with_name(f"{output_path.stem}.stock.tmp.mp4")
        try:
            with httpx.Client(timeout=60.0, follow_redirects=True) as client:
                with client.stream("GET", mp4_url) as r:
                    if r.status_code != 200:
                        raise VideoProviderError(f"Failed to download the stock clip: HTTP {r.status_code}")
                    with raw_clip.open("wb") as fh:
                        for chunk in r.iter_bytes(65536):
                            if cancel_check and cancel_check():
                                raise VideoProviderError("Cancelled during stock clip download.")
                            if chunk:
                                fh.write(chunk)

            vf = f"scale={tw}:{th}:force_original_aspect_ratio=increase,crop={tw}:{th},setsar=1,fps=25"
            cmd = [
                ff, "-y", "-stream_loop", "-1", "-i", str(raw_clip), "-t", f"{int(duration)}", "-vf", vf, "-an",
                "-c:v", "libx264", "-preset", os.getenv("FFMPEG_PRESET", "veryfast"),
                "-threads", os.getenv("FFMPEG_THREADS", "2"), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(tmp_out),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if proc.returncode != 0:
                raise VideoProviderError(f"FFmpeg stock formatting failed: {proc.stderr[-300:]}")
            probe_media_file(tmp_out, expect_audio=False)
            tmp_out.replace(output_path)
            return output_path
        finally:
            raw_clip.unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)


__all__ = [
    "PIXABAY_VIDEOS_URL", "STOCK_MODEL_ID", "STOCK_PROVIDER", "StockVideoProvider", "extract_search_query",
    "pick_best_mp4", "search_videos", "stock_configured",
]
