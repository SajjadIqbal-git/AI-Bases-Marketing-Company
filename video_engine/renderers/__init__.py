"""Scene renderers, one per ``--style``. Each produces a :class:`~video_engine.renderers.base.SceneFeeder` that
streams the moving background (and, for 2D / 3D, the gesturing character) into the voice-locked timeline;
titles, chips, captions, the invoice and the end card are drawn over it by the timeline itself.

* ``realistic`` - :mod:`video_engine.renderers.realistic` (stock footage / stills, Ken Burns, light particles)
* ``2d``        - :mod:`video_engine.renderers.render_2d` (Pillow flat-vector sets + 2D character)
* ``3d``        - :mod:`video_engine.renderers.render_3d` (Three.js in headless Edge / Chrome, CPU)
"""

from __future__ import annotations

from typing import Any

from video_engine.config import STYLES
from video_engine.errors import FreeVideoError
from video_engine.renderers.base import SceneFeeder


def make_feeder(style: str, tl: Any, *, character: str = "male", ffmpeg_exe: str = "ffmpeg",
                print_seconds: float = 1.5) -> SceneFeeder:
    """Background feeder for ``style`` on timeline ``tl`` (built by :func:`video_engine.timeline.build_scene_timeline`).
    ``print_seconds``: how long the invoice takes to print (the character points at it afterwards)."""
    if style == "realistic":
        from video_engine.renderers.realistic import realistic_feeder

        return realistic_feeder(tl, ffmpeg_exe)
    if style == "2d":
        from video_engine.renderers.render_2d import flat2d_feeder

        return flat2d_feeder(tl, character, print_seconds=print_seconds)
    if style == "3d":
        from video_engine.renderers.render_3d import three_feeder

        return three_feeder(tl, character, print_seconds=print_seconds)
    raise FreeVideoError(f"Unknown style {style!r}: use {', '.join(STYLES)}.")


__all__ = ["SceneFeeder", "make_feeder"]
