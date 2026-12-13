"""What every scene renderer shares: the per-scene background stream protocol and the feeder that streams
backgrounds into the timeline, with a crossfade (footage) or a brand-coloured wipe (2D / 3D) at each cut."""

from __future__ import annotations

from typing import Any, Callable, Protocol

from PIL import Image, ImageDraw


class BgStream(Protocol):
    """One scene's background: ``get(t)`` returns the frame at absolute time ``t`` (or None)."""

    def get(self, t: float) -> Image.Image | None: ...

    def close(self) -> None: ...


Opener = Callable[[int], "BgStream | None"]


def ease(p: float) -> float:
    """Smoothstep on [0, 1]."""
    p = max(0.0, min(1.0, p))
    return p * p * (3 - 2 * p)


def wipe(old: Image.Image, new: Image.Image, p: float, accent: tuple[int, int, int]) -> Image.Image:
    """Left-to-right reveal of ``new`` over ``old`` (``p`` 0..1) behind a slanted accent bar."""
    W, H = new.size
    bar = int(W * 0.06)
    edge = int(-bar - H * 0.2 + p * (W + 2 * bar + H * 0.2))
    mask = Image.new("L", (W, H), 0)
    slant = int(H * 0.2)
    ImageDraw.Draw(mask).polygon([(0, 0), (edge + slant, 0), (edge, H), (0, H)], fill=255)
    out = Image.composite(new, old, mask)
    ImageDraw.Draw(out).polygon([(edge + slant, 0), (edge + slant + bar, 0), (edge + bar, H), (edge, H)], fill=accent)
    return out


class SceneFeeder:
    """Fills ``tl._vbg[frame] = background`` for a window of frames, in order (main thread only).

    ``transition``: "fade" (crossfade; footage) or "wipe" (the new scene slides in behind a brand-coloured
    bar; used when both scenes contain a character, where a crossfade would show two at once).
    ``on_close``: also called by :meth:`close` (e.g. to shut down the 3D browser)."""

    def __init__(self, tl: Any, opener: Opener, *, xfade: float = 0.5, transition: str = "fade",
                 accent: tuple[int, int, int] = (21, 154, 156), on_close: Callable[[], None] | None = None) -> None:
        self.tl = tl
        self.opener = opener
        self.xfade = xfade
        self.transition = transition
        self.accent = accent
        self.on_close = on_close
        self.cur_i = -1
        self.cur: BgStream | None = None
        self.prev: BgStream | None = None
        self.prev_last: Image.Image | None = None

    def _switch(self, bi: int) -> None:
        if self.prev is not None:
            self.prev.close()
        self.prev, self.cur, self.cur_i = self.cur, None, bi
        self.cur = self.opener(bi)

    def fill(self, idxs: range) -> None:
        """Stream the backgrounds of frames ``idxs`` into ``tl._vbg`` (replacing the previous window)."""
        tl = self.tl
        tl._vbg.clear()
        for i in idxs:
            t = i / tl.fps
            bi = tl._beat_index(t)
            if bi != self.cur_i:
                self._switch(bi)
            img = self.cur.get(t) if self.cur is not None else None
            lt = t - tl.beats[bi].t0
            if self.prev is not None:
                if lt < self.xfade and img is not None:
                    old = self.prev.get(t) or self.prev_last
                    if old is not None:
                        self.prev_last = old
                        p = ease(lt / self.xfade)
                        if self.transition == "wipe":
                            img = wipe(old.convert("RGB"), img.convert("RGB"), p, self.accent)
                        else:
                            img = Image.blend(old.convert("RGB"), img.convert("RGB"), p)
                else:
                    self.prev.close()
                    self.prev, self.prev_last = None, None
            if img is not None:
                tl._vbg[i] = img

    def close(self) -> None:
        """Close the open streams (and run ``on_close``). Safe to call twice."""
        for s in (self.prev, self.cur):
            if s is not None:
                s.close()
        self.prev = self.cur = None
        if self.on_close is not None:
            cb, self.on_close = self.on_close, None
            cb()


__all__ = ["BgStream", "Opener", "SceneFeeder", "ease", "wipe"]
