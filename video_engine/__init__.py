"""$0 marketing-video engine (CPU only, free tiers only).

Modules:

* :mod:`~video_engine.config`      - paths, ``.env`` loading / validation, 8 GB-server limits, brand presets
* :mod:`~video_engine.ai_clients`  - Gemini (script, TTS), Cloudflare Workers AI (Llama, Aura voice, FLUX), Pixabay
* :mod:`~video_engine.timeline`    - voice-locked scene timeline, word timings, ``.ass`` / ``.srt``, Arabic shaping
* :mod:`~video_engine.renderers`   - ``realistic`` / ``2d`` / ``3d`` scene backgrounds and characters
* :mod:`~video_engine.compositor`  - FFmpeg encode, audio mix, platform sizes, invoice QR check, cleanup
* :mod:`~video_engine.captions`    - per-platform captions and hashtags
* :mod:`~video_engine.pipeline`    - brief -> finished MP4 (:func:`render_scene_video`)
* :mod:`~video_engine.health`      - service check (``make_free_video.py check``)

The shared drawing primitives (titles, captions, invoice, presenter timeline) stay in :mod:`video.animated`,
which the web app also uses; nothing in :mod:`video` imports this package.
"""

from video_engine.errors import FreeVideoError

__all__ = ["FreeVideoError"]
