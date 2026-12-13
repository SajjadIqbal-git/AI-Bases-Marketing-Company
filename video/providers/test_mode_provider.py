"""Free test mode: a drop-in fal.ai provider that renders sample footage locally and never calls fal.ai.

Enable with ``VIDEO_TEST_MODE=true``. Every request is still validated and built exactly like a real
fal.ai request (same models, durations, payloads, approval checks), so the whole pipeline - queue,
progress, voiceover, presenter reel editing, captions, music, end card, history - can be exercised
end to end at $0. The rendered clips carry a "TEST MODE" tag so they are never mistaken for real output.
"""

from __future__ import annotations

import base64
import itertools
import logging
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from video.providers.base import (
    CleanupReport,
    DownloadResult,
    ProviderJobResult,
    ProviderJobStatus,
    VideoProviderError,
)
from video.providers import sample_footage
from video.providers.fal_provider import TALKING_AVATAR_MODELS, FalVideoProvider

logger = logging.getLogger("postroom.video.test_mode")

_TEST_HOST = "https://test-mode.postroom.local"
# The "TEST MODE" tag sits right of centre, clear of the top headline banner and the bottom captions.
_TAG_OVERLAY = "overlay=W-w-20:H*0.62"


def test_mode_enabled() -> bool:
    return os.getenv("VIDEO_TEST_MODE", "false").strip().lower() in ("1", "true", "yes", "on")


def make_fal_provider() -> FalVideoProvider:
    """The fal provider to use right now: the free local stand-in when test mode is on."""
    return TestModeFalProvider() if test_mode_enabled() else FalVideoProvider()


_ASPECT_SIZE = {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (720, 720)}


class TestModeFalProvider(FalVideoProvider):
    """Same validation and payloads as FalVideoProvider; uploads/queue/results are served locally."""

    __test__ = False  # not a pytest test class

    _lock = threading.Lock()
    _ids = itertools.count(1)
    _uploads: dict[str, bytes] = {}
    _requests: dict[str, tuple[str, dict[str, Any]]] = {}

    def __init__(self) -> None:
        super().__init__(api_key="test-mode")

    # ---- "network" -------------------------------------------------------------------------
    def _upload_bytes(self, data: bytes, content_type: str) -> str:
        with self._lock:
            url = f"{_TEST_HOST}/upload/{next(self._ids)}"
            self._uploads[url] = bytes(data)
        return url

    def _submit_queue(self, model: str, payload: dict[str, Any]) -> str:
        with self._lock:
            rid = f"test-{next(self._ids)}"
            self._requests[rid] = (model, dict(payload))
        logger.info("TEST MODE: %s request %s rendered locally (no fal.ai call, $0).", model, rid)
        return rid

    def get_job_status(self, model: str, request_id: str) -> ProviderJobStatus:
        return ProviderJobStatus(provider=self.name, model=model, request_id=request_id, state="completed")

    def get_job_result(self, model: str, request_id: str) -> ProviderJobResult:
        if request_id not in self._requests:
            raise VideoProviderError(f"Unknown test-mode request {request_id}.")
        return ProviderJobResult(provider=self.name, model=model, request_id=request_id,
                                 video_url=f"{_TEST_HOST}/result/{request_id}.mp4", actual_cost_usd=0.0,
                                 provider_metadata={"test_mode": True})

    def cancel_job(self, model: str, request_id: str) -> bool:
        return True

    def cleanup_provider_media(self, urls: Any, *, max_retries: int = 2) -> CleanupReport:
        clean = tuple(u for u in urls if u)
        with self._lock:
            for u in clean:
                self._uploads.pop(u, None)
        return CleanupReport(attempted_urls=clean, deleted_urls=clean)

    # ---- local rendering ---------------------------------------------------------------------
    def download_result(self, result: ProviderJobResult, dest_path: Path, *, max_bytes: int = 0) -> DownloadResult:
        model, payload = self._requests[result.request_id]
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            if model in TALKING_AVATAR_MODELS:
                self._render_presenter(payload, tmp, dest_path)
            elif payload.get("image_url"):
                self._render_still_motion(payload, tmp, dest_path)
            else:
                self._render_broll(payload, tmp, dest_path)
        return DownloadResult(local_path=dest_path, size_bytes=dest_path.stat().st_size, content_type="video/mp4")

    def _media(self, url: str, tmp: Path, name: str) -> Path:
        if url.startswith("data:"):
            data = base64.b64decode(url.split(",", 1)[1])
        else:
            data = self._uploads.get(url, b"")
        if not data:
            raise VideoProviderError("Test mode could not find the uploaded media.")
        p = tmp / name
        p.write_bytes(data)
        return p

    @staticmethod
    def _tag_png(tmp: Path, width: int) -> Path:
        from PIL import Image, ImageDraw

        from video.animated.branding import load_font

        font = load_font(max(14, width // 44))
        label = "TEST MODE - sample footage"
        w = int(font.getlength(label)) + 28
        h = int(font.size * 1.7)
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=(196, 30, 58, 230))
        d.text((14, (h - font.size) // 2 - 2), label, font=font, fill=(255, 255, 255, 255))
        p = tmp / "tag.png"
        img.save(p)
        return p

    @staticmethod
    def _ffmpeg(args: list[str]) -> None:
        from video.composer import check_ffmpeg_available

        ff, _ = check_ffmpeg_available()
        proc = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", *args],
                              capture_output=True, timeout=300)
        if proc.returncode != 0:
            raise VideoProviderError(f"Test-mode render failed: {proc.stderr.decode(errors='replace')[-400:]}")

    def _render_presenter(self, payload: dict[str, Any], tmp: Path, dest: Path) -> None:
        """Portrait with a slow push-in, timed to the narration (no lip sync in test mode)."""
        from PIL import Image

        from video.reel import media_duration

        img_p = self._media(str(payload["image_url"]), tmp, "portrait")
        aud_p = self._media(str(payload["audio_url"]), tmp, "voice.mp3")
        with Image.open(img_p) as im:
            iw, ih = im.size
        w = 720
        h = int(round(w * ih / max(1, iw) / 2)) * 2
        secs = max(1.0, media_duration(aud_p))
        frames = int(secs * 30) + 1
        tag = self._tag_png(tmp, w)
        self._ffmpeg([
            "-loop", "1", "-i", str(img_p), "-i", str(aud_p), "-i", str(tag),
            "-filter_complex",
            f"[0:v]scale={w * 2}:{h * 2},zoompan=z='1+0.06*on/{frames}':x='iw/2-(iw/zoom/2)':"
            f"y='ih/2-(ih/zoom/2)':d=1:s={w}x{h}:fps=30[v];[v][2:v]{_TAG_OVERLAY},format=yuv420p[out]",
            "-map", "[out]", "-map", "1:a", "-t", f"{secs:.3f}", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "23", "-c:a", "aac", "-b:a", "128k", str(dest),
        ])

    @staticmethod
    def _seconds(payload: dict[str, Any]) -> float:
        try:
            return float(payload.get("duration") or 5)
        except (TypeError, ValueError):
            return 5.0

    def _render_broll(self, payload: dict[str, Any], tmp: Path, dest: Path) -> None:
        """Sample footage for a text-to-video scene.

        With PIXABAY_API_KEY set, real stock footage matching the scene's visual prompt is used (free,
        cached per job). Otherwise - or if Pixabay fails / rate-limits - a layered, continuously moving
        local render (camera drift, parallax silhouettes, bokeh, light flicker, grain) is used.
        """
        w, h = _ASPECT_SIZE.get(str(payload.get("aspect_ratio") or "16:9"), (1280, 720))
        secs = self._seconds(payload)
        tag = self._tag_png(tmp, w)
        stock: Path | None = None
        if sample_footage.stock_available():
            try:
                stock = sample_footage.fetch_stock_clip(
                    str(payload.get("prompt") or ""), str(payload.get("aspect_ratio") or "16:9"),
                    cache_dir=dest.parent / "stock_cache",
                )
            except Exception as exc:  # noqa: BLE001 - any Pixabay problem falls back to the local render
                logger.warning("TEST MODE: stock footage unavailable (%s); using the local sample render.", exc)
        if stock is not None:
            self._ffmpeg([
                "-stream_loop", "-1", "-i", str(stock), "-i", str(tag),
                "-filter_complex",
                f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1,fps=30[v];"
                f"[v][1:v]{_TAG_OVERLAY},format=yuv420p[out]",
                "-map", "[out]", "-an", "-t", f"{secs:.3f}", "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "23", str(dest),
            ])
            return
        self._render_motion_placeholder(str(payload.get("prompt") or ""), w, h, secs, tmp, tag, dest)

    def _render_motion_placeholder(
        self, prompt: str, w: int, h: int, secs: float, tmp: Path, tag: Path, dest: Path
    ) -> None:
        bg, mid, fg = sample_footage.placeholder_layers(prompt, w, h, tmp)
        d = max(1.0, secs)
        self._ffmpeg([
            "-loop", "1", "-framerate", "30", "-t", f"{secs:.3f}", "-i", str(bg),
            "-loop", "1", "-framerate", "30", "-t", f"{secs:.3f}", "-i", str(mid),
            "-loop", "1", "-framerate", "30", "-t", f"{secs:.3f}", "-i", str(fg),
            "-i", str(tag),
            "-filter_complex",
            # Camera drift on the room, people passing at mid depth, bokeh sliding the other way (parallax).
            f"[0:v]crop={w}:{h}:x='(iw-ow)*(0.1+0.8*t/{d:.3f})':y='(ih-oh)*(0.5+0.4*sin(t*0.7))',setsar=1[b];"
            f"[1:v]format=rgba,crop={w}:{h}:x='(iw-ow)*(0.95-0.9*t/{d:.3f})':y='(ih-oh)*0.5'[m];"
            f"[2:v]format=rgba,crop={w}:{h}:x='(iw-ow)*(0.05+0.9*t/{d:.3f})':y='(ih-oh)*(0.5+0.5*sin(t*0.5))'[f];"
            f"[b][m]overlay=0:0[bm];[bm][f]overlay=0:0,"
            f"eq=brightness='0.035*sin(t*1.7)':eval=frame,noise=alls=7:allf=t,vignette=PI/5[v];"
            f"[v][3:v]{_TAG_OVERLAY},format=yuv420p[out]",
            "-map", "[out]", "-t", f"{secs:.3f}", "-r", "30", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "23", str(dest),
        ])

    def _render_still_motion(self, payload: dict[str, Any], tmp: Path, dest: Path) -> None:
        from PIL import Image

        img_p = self._media(str(payload["image_url"]), tmp, "still")
        with Image.open(img_p) as im:
            iw, ih = im.size
        w = 1280 if iw >= ih else 720
        h = int(round(w * ih / max(1, iw) / 2)) * 2
        secs = self._seconds(payload)
        frames = int(secs * 30) + 1
        tag = self._tag_png(tmp, w)
        self._ffmpeg([
            "-loop", "1", "-i", str(img_p), "-i", str(tag),
            "-filter_complex",
            f"[0:v]scale={w * 2}:{h * 2},zoompan=z='1+0.08*on/{frames}':x='iw/2-(iw/zoom/2)':"
            f"y='ih/2-(ih/zoom/2)':d=1:s={w}x{h}:fps=30[v];[v][1:v]{_TAG_OVERLAY},format=yuv420p[out]",
            "-map", "[out]", "-t", f"{secs:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(dest),
        ])


__all__ = ["TestModeFalProvider", "make_fal_provider", "test_mode_enabled"]
