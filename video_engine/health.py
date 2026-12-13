"""``make_free_video.py check``: one small request per free service (never a paid call). Key values are never
included in the report."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import httpx

from video_engine import ai_clients
from video_engine.config import FOOTAGE_DIR, USER_AGENT, has_keys, secret, validate_env


def _ffmpeg() -> str:
    from video_engine.compositor import ffmpeg_exe

    try:
        filters = subprocess.run([ffmpeg_exe(), "-hide_banner", "-filters"], capture_output=True, text=True,
                                 timeout=30).stdout
    except Exception as exc:  # noqa: BLE001
        return f"FAILED: {exc}"
    missing = [f for f in ("qrencodesrc", "quirc", "sidechaincompress", "subtitles") if f" {f} " not in filters]
    return "ok" if not missing else f"ok, but missing filters: {', '.join(missing)} (install the gyan.dev FULL build)"


def _gemini() -> str:
    key = secret("GEMINI_API_KEY")
    if not key:
        return "not set (needed for script + voice)"
    try:
        r = httpx.get("https://generativelanguage.googleapis.com/v1beta/models", params={"pageSize": 200},
                      headers={"x-goog-api-key": key}, timeout=20.0)
        r.raise_for_status()
    except httpx.HTTPError as exc:
        return f"FAILED: {ai_clients.safe_error(exc)}"
    names = [m.get("name", "") for m in r.json().get("models", [])]
    tts = [n.split("/")[-1] for n in names if "tts" in n]
    return f"ok ({len(names)} models; TTS: {', '.join(tts[:4]) or 'none listed'})"


def _pixabay() -> str:
    key = secret("PIXABAY_API_KEY")
    if not key:
        return "not set (free key: https://pixabay.com/api/docs/)"
    try:
        r = httpx.get("https://pixabay.com/api/videos/", params={"key": key, "q": "office", "per_page": 3},
                      headers={"User-Agent": USER_AGENT}, timeout=20.0)
        r.raise_for_status()
    except httpx.HTTPError as exc:
        return f"FAILED: {type(exc).__name__}"  # the request URL carries the key: never echo the exception
    left = r.headers.get("x-ratelimit-remaining", "?")
    return f"ok ({r.json().get('totalHits', 0)} 'office' clips; {left} requests left this minute)"


def _cloudflare(deep: bool) -> dict[str, str]:
    if not has_keys("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"):
        return {"cloudflare": "not set (optional: AI stills, backup script writer, backup English voice)"}
    out: dict[str, str] = {}
    acct, tok = secret("CLOUDFLARE_ACCOUNT_ID"), secret("CLOUDFLARE_API_TOKEN")
    try:
        r = httpx.get(f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/models/search",
                      params={"per_page": 1}, headers={"Authorization": f"Bearer {tok}"}, timeout=20.0)
        r.raise_for_status()
        out["cloudflare"] = "ok (Workers AI reachable)"
    except httpx.HTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", type(exc).__name__)
        return {"cloudflare": f"FAILED: {status} (token needs the 'Workers AI: Read' + 'Workers AI: Edit' permissions)"}
    if not deep:
        return out
    try:
        t0 = time.perf_counter()
        reply = ai_clients.cloudflare_chat("Reply with one JSON object only.", 'Return {"ok": true}.', max_tokens=40)
        out["cloudflare llm"] = f"ok ({ai_clients.cloudflare_models()[0]}, {time.perf_counter() - t0:.1f}s): {reply.strip()[:40]!r}"
    except Exception as exc:  # noqa: BLE001
        out["cloudflare llm"] = f"FAILED: {ai_clients.safe_error(exc)}"
    try:
        from PIL import Image

        t0 = time.perf_counter()
        img = ai_clients.cloudflare_image("Flat vector illustration of a tidy modern office desk with a laptop, soft "
                                          f"pastel colours, no text {int(time.time())}", "1:1")
        if img is None:
            raise RuntimeError("no image returned")
        with Image.open(img.path) as im:
            size = im.size
        img.path.unlink(missing_ok=True)
        out["cloudflare image"] = f"ok ({size[0]}x{size[1]}, {time.perf_counter() - t0:.1f}s)"
    except Exception as exc:  # noqa: BLE001
        out["cloudflare image"] = f"FAILED: {ai_clients.safe_error(exc)}"
    return out


def _voice_backups() -> str:
    """Which voices can take over when the Gemini TTS quota runs out (no request is made)."""
    parts = ["cloudflare aura (English): " + ("ready" if has_keys("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN") else "not set")]
    import importlib

    try:
        importlib.import_module("piper_tts.espeakbridge")  # the native part Windows Application Control may block
        parts.append("piper (offline): ready")
    except Exception as exc:  # noqa: BLE001
        parts.append(f"piper (offline): unavailable ({type(exc).__name__})")
    return "; ".join(parts)


def _browser(deep: bool) -> str:
    from video_engine.renderers.render_3d import ThreeRenderer, find_browser

    try:
        browser = find_browser()
        if not browser:
            return "not found (install Edge or Chrome for --style 3d)"
        status = f"ok ({Path(browser).name})"
        if deep:
            t0 = time.perf_counter()
            r = ThreeRenderer(360, 640, {
                "portrait": True, "brand": {"accent": "#159a9c", "navy": "#142b4a", "light": "#e9eef4"},
                "character": {"kind": "male", "glb": None}, "envModels": {},
                "scenes": [{"index": 0, "env": "office", "shot": "medium", "start": 0, "end": 3, "charX": 0,
                            "facing": "center", "prop": "", "propT": 0, "kind": "hook", "textBottom": 0,
                            "gestures": []}]})
            try:
                r.frame(0, 1.0)
                status += f", frame ok in {time.perf_counter() - t0:.1f}s via {r.info.get('gpu', '?')[:40]}"
            finally:
                r.close()
        return status
    except Exception as exc:  # noqa: BLE001
        return f"FAILED: {exc}"


def check_services(*, deep: bool = False) -> dict[str, str]:
    """Status of every free service, name -> "ok ..." / "not set ..." / "FAILED ...".

    ``deep``: also one Cloudflare text reply, one AI image (deleted afterwards) and one headless-browser
    3D frame - all inside the free allowances."""
    from video_engine.renderers.realistic import library_images

    out: dict[str, str] = {"ffmpeg": _ffmpeg(), "gemini": _gemini(), "pixabay": _pixabay()}
    out.update(_cloudflare(deep))
    out["voice backups"] = _voice_backups()
    out["3d browser"] = _browser(deep)
    n = len([p for p in FOOTAGE_DIR.rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".webm")]) if FOOTAGE_DIR.is_dir() else 0
    out["local footage"] = f"{n} clips in assets/footage" + ("" if n else " (optional)")
    out["local stills"] = f"{len(library_images())} images in assets/scenes"
    problems = validate_env()
    out["config"] = "ok" if not problems else "; ".join(problems)
    return out


__all__ = ["check_services"]
