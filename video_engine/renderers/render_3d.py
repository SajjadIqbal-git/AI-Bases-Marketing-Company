"""Stylized 3D scene backgrounds rendered on the CPU: Three.js in headless Chromium (Edge or Chrome) with
software WebGL (SwiftShader). No GPU, no paid API, no extra Python package (the DevTools protocol is spoken
over ``websockets``, already a dependency).

* ``assets/3d/scene.html`` + ``scene.js`` build low-poly sets (office, street with moving cars, shop with a
  receipt printer, airport with a taxiing plane) and a faceless low-poly character (thobe + ghutra, or abaya +
  hijab) that gestures (wave, point, count, explain, welcome) and "talks" with its body - no lip sync.
* Optional models: ``assets/3d/models/character.glb`` replaces the procedural character (its animation clips
  are matched by name: idle / talk / wave / point / ...; CC0 Quaternius / Mixamo-style rigs work), and
  ``assets/3d/models/<env>.glb`` replaces a procedural set.
* Every frame is a pure function of time: Python asks for frame (scene, t), the page poses the scene,
  renders and returns a JPEG. One browser per video, closed afterwards (~300-500 MB RAM).

Browser: env BROWSER_PATH, else Edge, else Chrome / Chromium in the usual Windows / Linux places.
"""

from __future__ import annotations

import base64
import functools
import http.server
import io
import json
import logging
import os
import shutil
import socketserver
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image

from video_engine.config import ASSETS_3D, browser_path, limits
from video_engine.renderers.base import SceneFeeder
from video_engine.renderers.choreography import plan_performance

logger = logging.getLogger("postroom.video_engine.render_3d")


class ThreeRenderError(RuntimeError):
    """The headless browser or the 3D page failed."""


def find_browsers() -> list[str]:
    """All usable Chromium browsers in priority order (BROWSER_PATH, Chrome, Edge, Chromium)."""
    found: list[str] = []
    def _add(p: str | Path | None) -> None:
        if not p:
            return
        s = str(p)
        if Path(s).is_file() and s not in found:
            found.append(s)

    _add(browser_path())
    cands = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft/Edge/Application/msedge.exe",
    ]
    for c in cands:
        _add(c)
    for name in ("google-chrome", "chrome", "chromium", "chromium-browser", "msedge", "microsoft-edge"):
        _add(shutil.which(name))
    return found


def find_browser() -> str | None:
    """Path of a Chromium browser for headless rendering (BROWSER_PATH, Chrome, Edge, Chromium), or None."""
    browsers = find_browsers()
    return browsers[0] if browsers else None


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:  # noqa: D401
        pass

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class ThreeRenderer:
    """One headless browser page rendering the Three.js scene at ``width`` x ``height``."""

    def __init__(self, width: int, height: int, config: dict[str, Any], *, timeout: float = 60.0) -> None:
        from websockets.sync.client import connect

        browsers = find_browsers()
        if not browsers:
            raise ThreeRenderError("No Chromium browser found (install Chrome or Edge, or set BROWSER_PATH).")
        if not (ASSETS_3D / "vendor" / "three.module.min.js").is_file():
            raise ThreeRenderError("assets/3d/vendor/three.module.min.js is missing.")
        self.width, self.height = width, height
        # Software WebGL cost scales with pixels: render the 3D layer at THREE3D_SCALE (default 0.75) and
        # upscale; text, captions and the invoice are drawn afterwards at full resolution.
        scale = limits().three3d_scale
        rw, rh = int(round(width * scale / 2) * 2), int(round(height * scale / 2) * 2)
        self.render_size = (rw, rh)
        handler = functools.partial(_QuietHandler, directory=str(ASSETS_3D))
        self.httpd = _Server(("127.0.0.1", 0), handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        port = self.httpd.server_address[1]
        self.profile = None
        self.proc = None
        self.ws = None
        self._stderr_path: Path | None = None
        self._id = 0
        last_err: Exception | None = None
        for exe in browsers:
            self.profile = Path(tempfile.mkdtemp(prefix="three3d-"))
            self._stderr_path = self.profile / "browser_stderr.log"
            args = [
                exe, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={self.profile}",
                "--no-sandbox", "--disable-gpu-sandbox", "--disable-dev-shm-usage",
                "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
                "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--mute-audio",
                "--hide-scrollbars", "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
                f"--window-size={rw},{rh}", "about:blank",
            ]
            try:
                self._stderr_file = open(self._stderr_path, "wb")
                self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=self._stderr_file)
                dt_port = self._devtools_port(timeout)
                page_ws = self._page_ws(dt_port, timeout)
                # Entered as a context manager (websockets >= 17.1 warns otherwise); close() closes it.
                self.ws = connect(page_ws, max_size=None, open_timeout=timeout).__enter__()
                self._call("Page.enable")
                self._call("Emulation.setDeviceMetricsOverride",
                           {"width": rw, "height": rh, "deviceScaleFactor": 1, "mobile": False})
                self._call("Page.navigate", {"url": f"http://127.0.0.1:{port}/scene.html"})
                deadline = time.monotonic() + timeout
                while self._eval("window.__ready === true") is not True:
                    if time.monotonic() > deadline:
                        raise ThreeRenderError(f"3D page did not load: {self._eval('window.__error || null')}")
                    time.sleep(0.1)
                cfg = dict(config, width=rw, height=rh)
                err = self._eval(f"window.initScene({json.dumps(cfg)})", await_promise=True)
                if err:
                    raise ThreeRenderError(f"3D scene init failed: {err}")
                self.info = self._eval("window.sceneInfo()") or {}
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                logger.warning("3D browser %s failed (%s); trying next if available.", exe, exc)
                self._close_browser_only()
        if last_err is not None:
            self.close()
            raise last_err

    def _stderr_snippet(self) -> str:
        p = getattr(self, "_stderr_path", None)
        if p and p.is_file():
            try:
                txt = p.read_text(encoding="utf-8", errors="replace").strip()
                return f" stderr: {txt[-300:]}" if txt else ""
            except Exception:  # noqa: BLE001
                pass
        return ""

    # -- DevTools plumbing
    def _devtools_port(self, timeout: float) -> int:
        f = self.profile / "DevToolsActivePort"
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise ThreeRenderError(f"Browser exited early (code {self.proc.returncode}).{self._stderr_snippet()}")
            if f.is_file():
                txt = f.read_text(encoding="utf-8", errors="replace").split()
                if txt and txt[0].isdigit():
                    return int(txt[0])
            time.sleep(0.05)
        raise ThreeRenderError(f"Browser did not open its DevTools port.{self._stderr_snippet()}")

    def _page_ws(self, port: int, timeout: float) -> str:
        import httpx

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                targets = httpx.get(f"http://127.0.0.1:{port}/json/list", timeout=5.0).json()
                for t in targets:
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        return t["webSocketDebuggerUrl"]
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.1)
        raise ThreeRenderError("No browser page target.")

    def _call(self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 120.0) -> dict[str, Any]:
        assert self.ws is not None
        self._id += 1
        mid = self._id
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise ThreeRenderError(f"DevTools call {method} timed out.")
            msg = json.loads(self.ws.recv(timeout=left))
            if msg.get("id") == mid:
                if "error" in msg:
                    raise ThreeRenderError(f"{method}: {msg['error'].get('message')}")
                return msg.get("result", {})

    def _eval(self, expr: str, *, await_promise: bool = False) -> Any:
        res = self._call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": await_promise})
        if res.get("exceptionDetails"):
            d = res["exceptionDetails"]
            raise ThreeRenderError(f"JS error: {(d.get('exception') or {}).get('description') or d.get('text')}")
        return (res.get("result") or {}).get("value")

    # -- frames
    def frame(self, scene: int, t: float, talk: float = 0.0) -> Image.Image:
        """Scene ``scene`` at time ``t`` (``talk`` 0..1 = voice loudness), upscaled to the output size."""
        url = self._eval(f"window.renderFrame({int(scene)}, {t:.4f}, {talk:.3f})")
        if not isinstance(url, str) or "," not in url:
            raise ThreeRenderError("3D frame was empty.")
        img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
        img.load()
        if img.size != (self.width, self.height):
            img = img.resize((self.width, self.height), Image.Resampling.BICUBIC)
        return img.convert("RGB")

    def _close_browser_only(self) -> None:
        try:
            if self.ws is not None:
                self.ws.close()
        except Exception:  # noqa: BLE001
            pass
        self.ws = None
        proc = getattr(self, "proc", None)
        if proc is not None and proc.poll() is None:
            if os.name == "nt":
                try:
                    subprocess.run(
                        ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10,
                    )
                except Exception:  # noqa: BLE001
                    pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
            try:
                proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                pass
        self.proc = None
        sf = getattr(self, "_stderr_file", None)
        if sf is not None:
            try:
                sf.close()
            except Exception:  # noqa: BLE001
                pass
            self._stderr_file = None
        profile = getattr(self, "profile", None)
        if profile is not None:
            shutil.rmtree(profile, ignore_errors=True)
            self.profile = None

    def close(self) -> None:
        """Close the page, kill the browser, stop the file server and delete the temporary profile."""
        self._close_browser_only()
        try:
            self.httpd.shutdown()
            self.httpd.server_close()
        except Exception:  # noqa: BLE001
            pass


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % tuple(int(c) for c in rgb[:3])


def scene_config(tl: Any, character_kind: str) -> dict[str, Any]:
    """JSON config for scene.js from a timeline with ``tl.performance`` planned."""
    models = ASSETS_3D / "models"
    glb_char = "models/character.glb" if (models / "character.glb").is_file() else None
    envs = {p.stem: f"models/{p.name}" for p in models.glob("*.glb") if p.stem != "character"} if models.is_dir() else {}
    return {
        "portrait": bool(tl.portrait),
        "brand": {"accent": _hex(tl.brand.accent), "navy": _hex(tl.brand.bg_top), "light": _hex(tl.brand.bg_bottom)},
        "character": {"kind": character_kind if character_kind in ("male", "female") else "male", "glb": glb_char},
        "envModels": envs,
        # textBottom: lowest row of the headline / end card + chips (fraction of the height); the camera keeps
        # the character's head below it on the call to action.
        "scenes": [dict(p.to_json(), textBottom=round(tl.text_bottom(i) / tl.H, 4) if tl.portrait else 0.0)
                   for i, p in enumerate(tl.performance)],
    }


class _ThreeStream:
    def __init__(self, world: "ThreeWorld", bi: int) -> None:
        self.world, self.bi = world, bi

    def get(self, t: float) -> Image.Image:
        tl = self.world.tl
        k = min(len(tl.env) - 1, max(0, int(round(t * tl.fps))))
        return self.world.renderer.frame(self.bi, t, float(tl.env[k]) if len(tl.env) else 0.0)

    def close(self) -> None:
        pass


class ThreeWorld:
    """Scene-feeder opener for the 3D style (one browser for the whole video)."""

    def __init__(self, tl: Any, character_kind: str = "male") -> None:
        self.tl = tl
        t0 = time.perf_counter()
        self.renderer = ThreeRenderer(tl.W, tl.H, scene_config(tl, character_kind))
        logger.info("3D scene ready in %.1fs (%s)", time.perf_counter() - t0, self.renderer.info)

    def open(self, bi: int) -> _ThreeStream:
        return _ThreeStream(self, bi)

    def close(self) -> None:
        self.renderer.close()


def three_feeder(tl: Any, character: str = "male", *, print_seconds: float = 1.5) -> SceneFeeder:
    """Background feeder for the 3D style: plans the choreography, starts one headless browser for the whole
    video (closed with the feeder); cuts are brand-coloured wipes."""
    tl.performance = plan_performance(tl, print_seconds=print_seconds)
    world = ThreeWorld(tl, character)
    return SceneFeeder(tl, world.open, xfade=0.4, transition="wipe", accent=tuple(tl.brand.accent[:3]),
                       on_close=world.close)


__all__ = ["ThreeRenderError", "ThreeRenderer", "ThreeWorld", "find_browser", "scene_config", "three_feeder"]
