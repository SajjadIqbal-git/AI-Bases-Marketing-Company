"""3D character studio: a realistic 3D presenter that narrates with hand gestures (no lip sync by default;
see ``render_character3d_video(mouth=...)``) and presents on-screen callouts exactly when they are said,
over a moving 3D-rendered set. A beat about invoices shows a printed ZATCA invoice with a working QR code.

Inputs: a character pack (video.animated.character_pack), cached set images (video.animated.backdrops),
the job voiceover and its word timings (video.animated.visemes). Everything here is rendered locally.

Timeline per "beat" (one idea of the script):
* the camera cuts to a new shot (wide / medium / close), the set slowly pushes in with parallax;
* the headline card slides in beside the presenter;
* every callout pops in at the moment its words are spoken, and the presenter points at it;
* word-by-word captions run at the bottom, the spoken word highlighted in the brand accent;
* the last beat is the end card (logo, call to action, website) with a welcoming gesture.
"""

from __future__ import annotations

import json
import logging
import math
import random
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from video.animated.branding import AnimatedBrandAssets, load_scaled_logo, load_weighted_font, resolve_animated_brand
from video.animated.character_pack import PAD_TOP, CharacterPack
from video.animated.renderer import (
    AnimatedCancelledError,
    AnimatedRenderError,
    AnimatedRenderResult,
    _render_workers,
    _stop,
    build_frame_pipe_command,
)
from video.animated.typography import contains_arabic, shape_for_pillow, text_width
from video.animated.visemes import TimedWord, VisemeTrack, build_viseme_track, normalise_word
from video.composer import ASPECT_DIMENSIONS, _ffmpeg_timeout_seconds, _get_semaphore, check_ffmpeg_available, probe_media_file

logger = logging.getLogger("postroom.video.studio3d")

FPS = 25
POSE_BLEND = 0.24  # seconds to move between two gestures
BEAT_XFADE = 0.0  # hard cuts between beats (a dissolve showed two presenters at once)
END_HOLD = 1.6  # seconds the end card stays after the last word
PORTRAIT_HEAD_TOP = 0.455  # portrait: top of the presenter's head; text lives above this line
PORTRAIT_TEXT_BOTTOM = 0.425  # portrait: lowest pixel any text may use (fraction of height)
PRINT_SECONDS = 1.5  # the invoice prop prints out over this long, then its QR is "scanned"
MIN_RECEIPT_W = 266  # px: keeps every QR module >= 3 px (0.56 x 266 / 49 modules incl. quiet zone)
RGB = tuple[int, int, int]


# ============================================================================================ planning


@dataclass(frozen=True)
class Beat:
    say: str
    headline: str
    callouts: tuple[str, ...] = ()
    kind: str = "point"  # hook | point | cta
    set_name: str = "office"
    visual: str = ""  # scene mode: what the background photo shows
    prop: str = ""  # on-screen prop for this beat: "invoice" (printed ZATCA invoice with QR) or ""


@dataclass(frozen=True)
class StudioPlan:
    beats: tuple[Beat, ...]
    language: str = "en"
    cta: str = ""
    website: str = ""

    @property
    def script(self) -> str:
        return " ".join(b.say.strip() for b in self.beats if b.say.strip())

    def to_json(self) -> str:
        return json.dumps(
            {
                "language": self.language,
                "cta": self.cta,
                "website": self.website,
                "beats": [b.__dict__ for b in self.beats],
            },
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, raw: str) -> "StudioPlan":
        d = json.loads(raw)
        beats = tuple(
            Beat(
                say=str(b.get("say") or ""),
                headline=str(b.get("headline") or ""),
                callouts=tuple(str(c) for c in (b.get("callouts") or ())),
                kind=str(b.get("kind") or "point"),
                set_name=str(b.get("set_name") or "office"),
                visual=str(b.get("visual") or ""),
                prop=str(b.get("prop") or ""),
            )
            for b in d.get("beats") or []
        )
        return cls(beats=beats, language=str(d.get("language") or "en"), cta=str(d.get("cta") or ""),
                   website=str(d.get("website") or ""))


_SETS_CYCLE = ("office", "meeting", "lobby", "office", "meeting")


def beat_count_for(seconds: float) -> int:
    return int(max(3, min(7, round(seconds / 6.0))))


def _limit_words(text: str, n: int) -> str:
    w = text.split()
    return " ".join(w[:n])


def _clean_line(s: str) -> str:
    s = re.sub(r"\s+", " ", str(s or "")).strip().strip('"“”')
    return s


def _spoken(text: str, language: str) -> str:
    """Symbols the voice reads as words must be words in the captions too ("A & B" -> "A and B")."""
    return re.sub(r"\s*&\s*", " و " if language == "ar" else " and ", text).strip()


def plan_from_llm_json(raw: str, *, language: str, website: str, cta_fallback: str) -> StudioPlan:
    """Validate the model's JSON beats (callouts must be words the presenter actually says)."""
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not m:
        raise ValueError("no JSON object in planner reply")
    data = json.loads(m.group(0))
    items = data.get("beats") or []
    beats: list[Beat] = []
    for i, it in enumerate(items[:8]):
        say = _spoken(_clean_line(it.get("say")), language)
        if not say:
            continue
        head = _limit_words(_clean_line(it.get("headline")) or _limit_words(say, 5), 6)
        norm_say = " " + " ".join(normalise_word(w) for w in say.split()) + " "
        calls: list[str] = []
        for c in it.get("callouts") or []:
            c = _limit_words(_spoken(_clean_line(c), language), 5)
            nc = " ".join(normalise_word(w) for w in c.split())
            if c and nc and f" {nc} " in norm_say and c not in calls:
                calls.append(c)
        beats.append(Beat(say=say, headline=head, callouts=tuple(calls[:3]), kind="point",
                          set_name=_SETS_CYCLE[i % len(_SETS_CYCLE)], visual=_clean_line(it.get("visual"))[:400]))
    if len(beats) < 2:
        raise ValueError("planner returned fewer than 2 beats")
    from dataclasses import replace

    beats[0] = replace(beats[0], kind="hook", set_name="office")
    beats[-1] = replace(beats[-1], kind="cta", set_name="lobby")
    cta = _clean_line(data.get("cta") or "") or cta_fallback or beats[-1].headline
    return StudioPlan(beats=tuple(beats), language=language, cta=_limit_words(cta, 7), website=website)


def plan_beats(
    *,
    chat: Callable[[str, str], str] | None,
    company: dict[str, Any] | None,
    prompt: str,
    seconds: float,
    language: str = "en",
    words_per_second: float = 2.3,
    fallback_script: str = "",
    fallback_headlines: list[str] | None = None,
    fallback_callouts: list[list[str]] | None = None,
    with_visuals: bool = False,
) -> StudioPlan:
    """Script + beats. Uses the LLM (one cheap call) when available; otherwise derives beats from the
    fallback script (split into sentences) and the animated planner's headlines/bullets.

    ``with_visuals`` (scene videos, no presenter): each beat also gets a 'visual' line describing the
    photorealistic background shot."""
    from video.animated.planner import strip_url_scheme

    company = company or {}
    website = strip_url_scheme(str(company.get("website") or ""))
    n = beat_count_for(seconds)
    words = max(12, min(170, int(round(max(4.0, seconds - END_HOLD - 0.3) * words_per_second))))
    min_words = max(8, int(words * 0.88))
    cta_fallback = str(company.get("cta") or "") or ("تواصل معنا اليوم" if language == "ar" else "Talk to us today")
    if chat is not None:
        lang_name = "Modern Standard Arabic" if language == "ar" else "English"
        system = (
            "You write short promotional videos where ONE presenter talks straight to camera. Reply with JSON only: "
            '{"beats":[{"say":"...","headline":"...","callouts":["..."]}],"cta":"..."}. '
            f"Exactly {n} beats, all text in {lang_name}. 'say' = the exact words spoken (natural, warm, confident, "
            "contractions, no stage directions, no hashtags, no URLs, no emojis). The whole script must be "
            f"{min_words}-{words} words in total (it has to fill the video). Beat 1 is a hook, the last beat is a clear call to action. 'headline' = 2-5 word "
            "on-screen title for that beat. 'callouts' = 0-3 short key phrases (1-4 words) that appear WORD-FOR-WORD "
            "inside that beat's 'say' (they pop up on screen as the presenter says them). 'cta' = 2-6 word button "
            "text. The brief may contain production notes or timings: never read those aloud."
        )
        if with_visuals:
            system = system.replace("ONE presenter talks straight to camera", "a voiceover narrates over cinematic footage")
            system = system.replace('"callouts":["..."]}', '"callouts":["..."],"visual":"..."}')
            system += (
                " 'visual' = one sentence describing a photorealistic film shot for that beat, set in Saudi Arabia "
                "(people, place, action, lighting, camera angle) that illustrates what is said; no text, screens "
                "with readable words, or logos in the shot."
            )
        user = (
            f"Company: {company.get('company_name') or ''}\nWhat they do: {company.get('what_they_do') or ''}\n"
            f"Offer: {company.get('offer') or ''}\nAudience: {company.get('audience') or ''}\n"
            f"Video length: {int(round(seconds))} seconds\nBrief:\n{(prompt or '')[:2500]}"
        )
        best: StudioPlan | None = None
        for attempt in range(3):
            try:
                ask = user
                if best is not None:
                    have = len(best.script.split())
                    ask += (f"\n\nYour previous script had {have} words; it MUST have {min_words}-{words} words. "
                            "Rewrite it to that length.")
                plan = plan_from_llm_json(chat(system, ask), language=language, website=website, cta_fallback=cta_fallback)
                total_words = len(plan.script.split())
                if min_words <= total_words <= words + 12:
                    return plan
                logger.info("Planner script length %d words outside %d-%d, retrying", total_words, min_words, words)
                # Keep the closest usable plan in case every attempt misses the range.
                if best is None or abs(total_words - words) < abs(len(best.script.split()) - words):
                    best = plan
            except Exception as exc:  # noqa: BLE001
                logger.warning("Character beat planning attempt %d failed: %s", attempt + 1, exc)
        if best is not None and len(best.script.split()) <= words + 25:
            return best
    # ---- fallback: split the fallback script into sentences and group them into beats
    script = fallback_script.strip() or (
        f"{company.get('company_name') or 'We'} help you grow with confidence. {cta_fallback}."
    )
    sentences = [s.strip() for s in re.split(r"(?<=[.!?؟])\s+", script) if s.strip()]
    n = max(2, min(n, len(sentences)))
    groups: list[list[str]] = [[] for _ in range(n)]
    for i, s in enumerate(sentences):
        groups[min(n - 1, i * n // len(sentences))].append(s)
    heads = list(fallback_headlines or [])
    calls = list(fallback_callouts or [])
    beats = []
    for i, g in enumerate(groups):
        say = _spoken(" ".join(g), language)
        head = heads[i] if i < len(heads) and heads[i] else _limit_words(say, 4)
        norm_say = " " + " ".join(normalise_word(w) for w in say.split()) + " "
        c_ok = tuple(
            c for c in (calls[i] if i < len(calls) else [])
            if " ".join(normalise_word(w) for w in c.split()) and f" {' '.join(normalise_word(w) for w in c.split())} " in norm_say
        )[:3]
        kind = "hook" if i == 0 else ("cta" if i == n - 1 else "point")
        beats.append(Beat(say=say, headline=_limit_words(head, 6), callouts=c_ok, kind=kind,
                          set_name="lobby" if kind == "cta" else _SETS_CYCLE[i % len(_SETS_CYCLE)]))
    return StudioPlan(beats=tuple(beats), language=language, cta=_limit_words(cta_fallback, 7), website=website)


# ============================================================================================ timeline


def _ease(p: float) -> float:
    p = max(0.0, min(1.0, p))
    return p * p * (3 - 2 * p)


def _ease_out(p: float) -> float:
    p = max(0.0, min(1.0, p))
    return 1 - (1 - p) ** 3


def _ease_back(p: float) -> float:
    p = max(0.0, min(1.0, p))
    c1 = 1.70158
    return 1 + (c1 + 1) * (p - 1) ** 3 + c1 * (p - 1) ** 2


@dataclass
class _Seg:
    t0: float
    t1: float
    pose: str  # "base" or a pack pose name


@dataclass
class _BeatState:
    beat: Beat
    t0: float
    t1: float
    shot: str
    char_side: str  # "left" | "right" | "center"
    panel_side: str  # "left" | "right" | "top"
    words: list[TimedWord]
    callout_times: list[float]
    segs: list[_Seg] = field(default_factory=list)
    headline_sprite: Image.Image | None = None
    callout_sprites: list[Image.Image] = field(default_factory=list)
    panel_xy: tuple[int, int] = (0, 0)
    callout_xy: list[tuple[int, int]] = field(default_factory=list)
    bg: Image.Image | None = None
    prop: str = ""  # "invoice" when this beat shows the printed invoice
    char_x: float | None = None  # presenter x (fraction of width) override for this beat
    prop_sprite: Image.Image | None = None
    prop_xy: tuple[int, int] = (0, 0)
    prop_t: float = 0.0  # when the invoice starts printing


def _rounded(w: int, h: int, r: int, fill: tuple[int, ...], *, shadow: bool = True) -> Image.Image:
    pad = 14 if shadow else 0
    img = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    if shadow:
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle((pad, pad + 5, pad + w, pad + h + 5), r, fill=(0, 0, 0, 90))
        img = Image.alpha_composite(img, sh.filter(ImageFilter.GaussianBlur(8)))
    ImageDraw.Draw(img).rounded_rectangle((pad, pad, pad + w, pad + h), r, fill=fill)
    return img


def _fit_wrap(text: str, font_fn: Any, base_size: float, max_w: float, max_lines: int = 2, min_scale: float = 0.68) -> tuple[Any, list[str]]:
    """Shrink font size gracefully so headlines/CTAs fit cleanly without trailing ellipsis truncation."""
    size = base_size
    min_size = max(14.0, base_size * min_scale)
    while True:
        f = font_fn(size)
        words = (text or "").split()
        lines: list[str] = []
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip()
            if text_width(f, shape_for_pillow(cand)) <= max_w or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        fits_w = all(text_width(f, shape_for_pillow(ln)) <= max_w for ln in lines) if lines else True
        if (len(lines) <= max_lines and fits_w) or size <= min_size:
            return f, lines if len(lines) <= max_lines else _wrap(text, f, max_w, max_lines)
        size = max(min_size, size * 0.91)


def _transparent_logo_path(path: Path | None) -> Path | None:
    if not path:
        return None
    try:
        from video_engine.logo_system import resolve_company_transparent_logo

        resolved = resolve_company_transparent_logo(None, str(path))
        return Path(resolved) if resolved else path
    except Exception:  # noqa: BLE001
        return path


def _wrap(text: str, font: Any, max_w: float, max_lines: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if text_width(font, shape_for_pillow(cand)) <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(".,;:") + "…"
    return lines


class Studio3DTimeline:
    """Precomputes everything; ``frame(i)`` is then pure and thread-safe."""

    def __init__(
        self,
        *,
        plan: StudioPlan,
        words: list[TimedWord],
        loudness: np.ndarray,
        pack: CharacterPack | None,
        backdrops: dict[str, Path],
        brand: AnimatedBrandAssets,
        width: int,
        height: int,
        audio_seconds: float,
        fps: int = FPS,
        seed: int = 7,
        face_track: Any = None,
        mouth: str | None = None,
        bg_character: bool = False,
        target_seconds: float | None = None,
    ) -> None:
        self.plan = plan
        # Scene videos whose moving background has its own character (2D / 3D styles): the invoice goes to
        # the side the character points at instead of the middle of the frame.
        self.bg_character = bg_character
        # Hooks set by the scene renderers in :mod:`video_engine.renderers`:
        self.fx_light = False  # drifting light particles over streamed footage (realistic style)
        self.scene_style = "realistic"  # recorded in the timeline JSON
        self.performance: list[Any] | None = None  # per-scene choreography (2D / 3D styles)
        self.face_track = face_track  # neural_lipsync.FaceTrack: real lip sync patches
        # "still": the presenter narrates with gestures and body motion, mouth untouched (no lip sync at all);
        # "shapes": mouth-shape (viseme) animation; "neural": the face_track patches.
        # Default: neural when a face track was built, otherwise still.
        if mouth not in ("still", "shapes", "neural"):
            mouth = "neural" if face_track is not None else "still"
        self.mouth = mouth
        self.words = words
        self.pack = pack
        self.brand = brand
        self.W, self.H = width, height
        self.audio_seconds = audio_seconds
        self.fps = fps
        self.rng = random.Random(seed)
        self.portrait = height > width * 1.2
        self.square = abs(width - height) < 10
        self.arabic = plan.language == "ar" or contains_arabic(plan.script)
        last_end = words[-1].end if words else audio_seconds
        voice_end = max(audio_seconds, last_end)
        if target_seconds is not None:
            # Keep the CTA hold inside the requested target duration whenever possible.
            self.total = min(voice_end + END_HOLD, float(target_seconds)) if voice_end < float(target_seconds) else voice_end + 0.35
        else:
            self.total = voice_end + END_HOLD
        self.n_frames = int(math.ceil(self.total * fps))
        env = np.zeros(self.n_frames, dtype=np.float32)
        env[: min(self.n_frames, len(loudness))] = loudness[: self.n_frames]
        # Smoothed loudness drives the small "talking" body motion.
        sm = np.zeros_like(env)
        acc = 0.0
        for i, v in enumerate(env):
            acc += (v - acc) * 0.25
            sm[i] = acc
        self.env = sm
        self.visemes: VisemeTrack = build_viseme_track(words, env, fps=fps, n_frames=self.n_frames)
        self.blinks = self._blink_track()
        self._backdrop_cache: dict[str, Image.Image] = {}
        # Scene videos: set_name -> .mp4 stock clip. Frames are streamed into ``_vbg`` by a feeder
        # (see :func:`encode_timeline`).
        self._backdrops = {k: v for k, v in backdrops.items() if Path(v).suffix.lower() not in (".mp4", ".mov", ".webm")}
        self.video_bgs = {k: Path(v) for k, v in backdrops.items() if Path(v).suffix.lower() in (".mp4", ".mov", ".webm")}
        self._vbg: dict[int, Image.Image] = {}
        self._scaled_cache: dict[float, dict[str, Any]] = {}
        self.beats = self._build_beats()
        self._caption_chunks = self._build_captions()
        self._logo = self._logo_badge()
        self._particles = self._make_particles()

    # ------------------------------------------------------------------ structure

    def _shot_for(self, i: int, kind: str) -> str:
        if kind == "hook":
            return "medium"
        if kind == "cta":
            return "wide"
        return ("wide", "close", "medium")[i % 3]

    def _build_beats(self) -> list[_BeatState]:
        beats = list(self.plan.beats)
        states: list[_BeatState] = []
        idx = 0
        ranges: list[list[TimedWord]] = []
        for b in beats:
            n = len([w for w in b.say.split() if normalise_word(w)])
            ranges.append(self.words[idx : idx + n])
            idx += n
        bounds: list[float] = [0.0]
        for i in range(1, len(beats)):
            prev, cur = ranges[i - 1], ranges[i]
            if prev and cur:
                cut = max(prev[-1].end + 0.02, cur[0].start - 0.18)
                cut = min(cut, cur[0].start)
            elif cur:
                cut = cur[0].start - 0.15
            else:
                cut = bounds[-1] + 2.0
            bounds.append(max(bounds[-1] + 0.8, cut))
        bounds.append(self.total)
        # One beat may show the printed invoice: the one the plan marks, else the (non-CTA) beat that talks
        # about invoices most directly - "invoice" / "FATOORA" / "receipt" beat a bare "ZATCA", and a point
        # beat beats the hook (which usually sets the scene), earliest first on a tie.
        from video.animated.invoice_card import INVOICE_WORDS, mentions_invoice

        prop_i = next((i for i, b in enumerate(beats) if b.prop == "invoice"), None)
        if prop_i is None:
            def _invoice_score(b: Beat) -> int:
                hits = [m.group(0).lower() for m in INVOICE_WORDS.finditer(b.say or "")]
                if not hits:
                    return 0
                strong = any(h not in ("zatca", "زاتكا") for h in hits)
                return 1 + 2 * strong + (b.kind != "hook")

            scores = [(_invoice_score(b) if b.kind != "cta" else 0, -i) for i, b in enumerate(beats)]
            best = max(scores, default=(0, 0))
            prop_i = -best[1] if best[0] > 0 else None
        side_flip = False
        for i, b in enumerate(beats):
            t0, t1 = bounds[i], bounds[i + 1]
            if self.portrait:
                char_side, panel_side = "right", "left"
            else:
                char_side = "left" if side_flip else "right"
                panel_side = "right" if side_flip else "left"
                if b.kind not in ("hook", "cta"):
                    side_flip = not side_flip
            words = ranges[i]
            norm = [w.norm for w in words]
            ctimes: list[float] = []
            for k, c in enumerate(b.callouts):
                toks = [normalise_word(x) for x in c.split() if normalise_word(x)]
                hit = None
                for j in range(len(norm) - len(toks) + 1):
                    if norm[j : j + len(toks)] == toks:
                        hit = words[j].start
                        break
                if hit is None:  # never seen: spread evenly through the beat
                    hit = t0 + (t1 - t0) * (0.3 + 0.5 * k / max(1, len(b.callouts)))
                ctimes.append(max(t0 + 0.35, hit - 0.08))
            st = _BeatState(beat=b, t0=t0, t1=t1, shot=self._shot_for(i, b.kind), char_side=char_side,
                            panel_side=panel_side, words=words, callout_times=ctimes)
            if i == prop_i:
                st.prop = "invoice"
                st.callout_times = []  # the invoice is this beat's visual; no chips competing with it
                if self.portrait:
                    st.shot, st.char_x = "far", 0.84  # presenter steps right, the receipt prints on his left
                else:
                    st.shot = "wide"
                # Start printing as the word "invoice" (or similar) is said, else shortly into the beat.
                hit = next((w.start for w in words if mentions_invoice(w.text)), None)
                st.prop_t = max(t0 + 0.3, min((hit if hit is not None else t0 + 0.6) - 0.25, t1 - 3.0))
            self._layout_panel(st)  # first: it may drop callouts that do not fit, gestures follow what is shown
            st.segs = self._gestures(st, first=(i == 0))
            states.append(st)
        return states

    def _gestures(self, st: _BeatState, *, first: bool) -> list[_Seg]:
        """Gesture plan for one beat: wave hello, point at each callout as it appears, explain while
        talking, welcome + thumbs-up on the call to action."""
        t0, t1 = st.t0, st.t1
        speak0 = st.words[0].start if st.words else t0
        speak1 = st.words[-1].end if st.words else t1
        point = "point_left" if st.panel_side in ("left", "top") else "point_right"
        if self.portrait:
            point = "count"  # the text is above the head in portrait: a raised finger reads better than a side point
        events: list[tuple[float, float, str]] = []
        if first and st.beat.kind == "hook":
            events.append((t0 + 0.1, min(t1 - 0.3, t0 + 1.9), "wave"))
        if st.beat.kind == "cta":
            events.append((t0 + 0.15, min(t1 - 0.2, t0 + 2.2), "welcome"))
            if speak1 - 1.5 > t0 + 2.6:
                events.append((speak1 - 1.4, min(t1, speak1 + 1.0), "thumbs"))
        cyc = ("count", "explain", "count") if self.portrait else (point, "count", point)
        for k, ct in enumerate(st.callout_times):
            events.append((ct - 0.22, ct + 1.5, cyc[k % len(cyc)]))
        if st.prop == "invoice":
            # Point at the receipt once it has printed (it is on the presenter's left in portrait).
            # Explain while it prints and the QR is scanned (the code stays fully visible), then point at it.
            toward = "point_left" if (self.portrait or st.panel_side in ("left", "top")) else "point_right"
            done = st.prop_t + PRINT_SECONDS
            events.append((st.prop_t, done + 1.4, "explain"))
            events.append((done + 1.4, min(t1 - 0.2, done + 3.2), toward))
        events.sort()
        segs: list[_Seg] = []
        cursor = t0
        fill_toggle = self.rng.random() < 0.5
        for e0, e1, pose in events:
            e0 = max(e0, cursor)
            if e1 - e0 < 0.7:
                continue
            # Fill the time before this event with idle / explaining.
            while e0 - cursor > 1.6:
                dur = min(e0 - cursor, self.rng.uniform(1.6, 2.6))
                talking = speak0 <= cursor + dur * 0.5 <= speak1
                segs.append(_Seg(cursor, cursor + dur, "explain" if (talking and fill_toggle) else "base"))
                fill_toggle = not fill_toggle
                cursor += dur
            if segs and e0 > cursor:
                segs[-1].t1 = e0
            elif e0 > cursor:
                segs.append(_Seg(cursor, e0, "base"))
            segs.append(_Seg(e0, e1, pose))
            cursor = e1
        while t1 - cursor > 0.05:
            dur = min(t1 - cursor, self.rng.uniform(1.8, 2.8))
            if t1 - (cursor + dur) < 0.9:
                dur = t1 - cursor
            talking = speak0 <= cursor + dur * 0.5 <= speak1
            segs.append(_Seg(cursor, cursor + dur, "explain" if (talking and fill_toggle) else "base"))
            fill_toggle = not fill_toggle
            cursor += dur
        # Merge consecutive identical poses.
        merged: list[_Seg] = []
        for s in segs:
            if merged and merged[-1].pose == s.pose:
                merged[-1].t1 = s.t1
            else:
                merged.append(s)
        return merged

    def _blink_track(self) -> np.ndarray:
        w = np.zeros(self.n_frames, dtype=np.float32)
        t = self.rng.uniform(0.8, 2.0)
        prof = (0.55, 1.0, 1.0, 0.5)
        while t < self.total:
            f = int(t * self.fps)
            for k, v in enumerate(prof):
                if 0 <= f + k < self.n_frames:
                    w[f + k] = v
            t += self.rng.uniform(2.4, 5.0)
        return w

    # ------------------------------------------------------------------ geometry

    def _shot_params(self, shot: str) -> tuple[float, float]:
        """(character display height as a fraction of frame height, eye line as a fraction of height).

        Portrait: the second value is where the TOP OF THE HEAD sits; everything above it is the text band, so
        no text ever covers the presenter."""
        if self.portrait:
            return {"far": (0.66, PORTRAIT_HEAD_TOP), "wide": (0.80, PORTRAIT_HEAD_TOP), "medium": (0.98, PORTRAIT_HEAD_TOP),
                    "close": (1.16, PORTRAIT_HEAD_TOP)}[shot]
        if self.square:
            return {"far": (0.98, 0.29), "wide": (0.98, 0.29), "medium": (1.16, 0.31), "close": (1.36, 0.33)}[shot]
        return {"far": (1.02, 0.27), "wide": (1.02, 0.27), "medium": (1.28, 0.29), "close": (1.56, 0.31)}[shot]

    def _char_x(self, side: str) -> float:
        if self.portrait:
            return 0.5
        if side == "center":
            return 0.5
        return 0.735 if side == "right" else 0.265

    def _text_column(self, side: str) -> tuple[int, int]:
        """(x, width) of the text area: the band above the head (portrait) or the half away from the presenter."""
        W = self.W
        if self.portrait:
            return int(W * 0.05), int(W * 0.90)
        if side == "right":
            return int(W * 0.525), int(W * 0.43)
        return int(W * 0.045), int(W * 0.43)

    def _scaled_pack(self, scale: float) -> dict[str, Any]:
        """Pack images resized for one display scale (shared by beats using the same shot)."""
        key = round(scale, 4)
        hit = self._scaled_cache.get(key)
        if hit is not None:
            return hit
        p = self.pack
        Wp, Hp = p.size
        sw, sh = max(1, int(Wp * scale)), max(1, int(Hp * scale))
        poses = {"base": p.base.resize((sw, sh), Image.Resampling.LANCZOS)}
        for name, im in p.poses.items():
            poses[name] = im.resize((sw, sh), Image.Resampling.LANCZOS)

        def _box(b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
            x0, y0 = int(round(b[0] * scale)), int(round(b[1] * scale))
            return (x0, y0, x0 + max(1, int(round((b[2] - b[0]) * scale))), y0 + max(1, int(round((b[3] - b[1]) * scale))))

        mbox = _box(p.mouth_box)
        ebox = _box(p.eye_box)
        mouths = {
            v: np.asarray(im.resize((mbox[2] - mbox[0], mbox[3] - mbox[1]), Image.Resampling.LANCZOS)).astype(np.float32)
            for v, im in p.mouths.items()
        }
        blink = (
            np.asarray(p.blink.resize((ebox[2] - ebox[0], ebox[3] - ebox[1]), Image.Resampling.LANCZOS)).astype(np.float32)
            if p.blink is not None
            else None
        )
        eye_c = p.meta.get("eye_center") or [(p.eye_box[0] + p.eye_box[2]) / 2, (p.eye_box[1] + p.eye_box[3]) / 2]
        fbox = _box(self.face_track.box) if self.face_track is not None else None
        out = {
            "fbox": fbox,
            "scale": scale,
            "size": (sw, sh),
            "poses": poses,
            "mbox": mbox,
            "ebox": ebox,
            "mouths": mouths,
            "blink": blink,
            "eye": (eye_c[0] * scale, eye_c[1] * scale),
        }
        self._scaled_cache[key] = out
        return out

    # ------------------------------------------------------------------ panel / overlays

    def _font(self, size: float, weight: str = "bold") -> Any:
        return load_weighted_font(int(size), weight=weight, arabic=self.arabic)

    def _panel_box(self, st: _BeatState) -> tuple[int, int, int]:
        """(x, y, max_width) of the text panel for a beat."""
        x, w = self._text_column(st.panel_side)
        if self.portrait:
            return x, int(self.H * 0.075), w
        return x, int(self.H * 0.12), w

    def text_bottom(self, bi: int) -> int:
        """Lowest pixel row covered by beat ``bi``'s headline / end card and its callout chips (0 = none).
        Scene renderers keep the character's head below this on the call-to-action beat."""
        st = self.beats[bi]
        bottom = 0
        if st.headline_sprite is not None:
            bottom = st.panel_xy[1] + st.headline_sprite.height - 14  # sprites carry a 14px shadow pad
        for spr, (_, y) in zip(st.callout_sprites, st.callout_xy):
            bottom = max(bottom, y + spr.height - 14)
        return bottom

    def _caption_top(self) -> int:
        """Highest pixel the (at most two-line) caption block can reach; chips must stay above it."""
        f = self._caption_font()
        return self._caption_bottom() - 2 * int(f.size * 1.32) - int(min(self.W, self.H) * 0.02)

    def _caption_bottom(self) -> int:
        if self.portrait and self.pack is None:
            return int(self.H * 0.90)  # scene video: captions in the lower third, title at the top
        return int(self.H * (PORTRAIT_TEXT_BOTTOM if self.portrait else 0.90))

    def _caption_font(self) -> Any:
        unit = min(self.W, self.H)
        return self._font(unit * (0.056 if self.portrait else 0.05), "bold")

    def _layout_panel(self, st: _BeatState) -> None:
        W, H = self.W, self.H
        x, y, max_w = self._panel_box(st)
        unit = min(W, H)
        navy = self.brand.bg_top
        accent = self.brand.accent
        if st.beat.kind == "cta":
            card = self._end_card(int(W * 0.74) if self.portrait else max_w)
            room = self._caption_top() - y + 14
            if card.height > room > 40:
                k = room / card.height
                card = card.resize((max(1, int(card.width * k)), room), Image.Resampling.LANCZOS)
            st.headline_sprite = card
        else:
            f, lines = _fit_wrap(
                st.beat.headline,
                lambda sz: self._font(sz, "display" if not self.arabic else "bold"),
                unit * (0.066 if self.portrait else 0.062),
                max_w - unit * 0.12,
                2,
            )
            lh = int(f.size * 1.18)
            pad = int(unit * 0.035)
            tw = int(max(text_width(f, shape_for_pillow(ln)) for ln in lines)) if lines else 10
            bw, bh = tw + pad * 2 + int(unit * 0.018), lh * len(lines) + pad * 2 - int(f.size * 0.12)
            card = _rounded(bw, bh, int(unit * 0.022), (*navy, 238))
            d = ImageDraw.Draw(card)
            o = 14  # shadow pad
            bar_x0 = o if not self.arabic else o + bw - int(unit * 0.012)
            d.rounded_rectangle((bar_x0, o + pad * 0.6, bar_x0 + int(unit * 0.012), o + bh - pad * 0.6), 4, fill=accent)
            for k, ln in enumerate(lines):
                s = shape_for_pillow(ln)
                lx = o + pad + int(unit * 0.018) if not self.arabic else o + bw - pad - int(unit * 0.018) - int(text_width(f, s))
                d.text((lx, o + pad + k * lh - int(f.size * 0.08)), s, font=f, fill=(255, 255, 255))
            st.headline_sprite = card
        if self.portrait:
            hx = (W - st.headline_sprite.width) // 2  # centred in the band above the presenter
        else:
            hx = x - 14 if not self.arabic else x + max_w - st.headline_sprite.width + 14
        st.panel_xy = (hx, y)
        if st.prop == "invoice":
            self._layout_invoice(st)
            return
        # Callout chips under the headline, always inside the text area and above the captions.
        cf = self._font(unit * (0.046 if self.portrait else 0.044), "semibold")
        limit = self._caption_top()
        gap = int(unit * 0.012)
        top = y + st.headline_sprite.height - 14 + gap
        chips = [self._chip(c, cf, int(max_w * (0.62 if self.portrait else 1.0))) for c in st.beat.callouts]
        if self.portrait:
            # Flow layout: rows of chips, each row centred.
            rows: list[list[Image.Image]] = [[]]
            for ch in chips:
                row_w = sum(c.width - 28 + gap for c in rows[-1]) + ch.width - 28
                if rows[-1] and row_w > max_w:
                    rows.append([])
                rows[-1].append(ch)
            cy = top
            for row in rows:
                if not row:
                    continue
                rh = max(c.height for c in row) - 28
                if cy + rh > limit:
                    break  # never spill into the captions or onto the presenter
                total = sum(c.width - 28 for c in row) + gap * (len(row) - 1)
                cx = (W - total) // 2
                for ch in row:
                    st.callout_sprites.append(ch)
                    st.callout_xy.append((cx - 14, cy - 14 + (rh - (ch.height - 28)) // 2))
                    cx += ch.width - 28 + gap
                cy += rh + gap
        else:
            cy = top
            for ch in chips:
                if cy + ch.height - 28 > limit:
                    break
                cx = x - 14 if not self.arabic else x + max_w - ch.width + 14
                st.callout_sprites.append(ch)
                st.callout_xy.append((cx, cy - 14))
                cy += ch.height - 28 + gap
        st.callout_times = st.callout_times[: len(st.callout_sprites)]

    def _layout_invoice(self, st: _BeatState) -> None:
        """Size and place the printed invoice: portrait = lower left beside the presenter (who moves right);
        landscape/square = the text column (the headline steps aside for it). Never over the presenter."""
        from video.animated.invoice_card import InvoiceData, render_receipt, with_shadow

        W, H = self.W, self.H
        probe = render_receipt(InvoiceData(), 200, accent=self.brand.accent)
        ratio = probe.height / probe.width
        if self.portrait and self.pack is None and self.bg_character:
            # 2D / 3D scene: the receipt prints on the left; the character steps right and points at it.
            top = int(H * 0.27)
            bottom = self._caption_top() - int(min(W, H) * 0.03)
            rw = int(min(W * 0.46, (bottom - top) / ratio))
            x = int(W * 0.03)
        elif self.portrait and self.pack is None:
            # Scene video: title at the top, captions in the lower third, the receipt centred between them.
            top = int(H * 0.27)
            bottom = self._caption_top() - int(min(W, H) * 0.03)
            rw = int(min(W * 0.56, (bottom - top) / ratio))
            x = (W - rw) // 2
        elif self.portrait:
            top = int(H * (PORTRAIT_TEXT_BOTTOM + 0.035))
            bottom = int(H * 0.965)
            rw = int(min(W * 0.44, (bottom - top) / ratio))
            x = int(W * 0.02)
        else:
            col_x, col_w = self._text_column(st.panel_side)
            top = int(H * 0.03)
            bottom = self._caption_top() - int(min(W, H) * 0.02)
            rw = int(min(col_w * 0.78, (bottom - top) / ratio))
            st.headline_sprite = None  # the receipt is the visual; the captions carry the words
            x = col_x + (col_w - rw) // 2
        rw = max(rw, min(MIN_RECEIPT_W, int(W * 0.44)))
        card = with_shadow(render_receipt(InvoiceData(), rw, accent=self.brand.accent), blur=max(6, rw // 30))
        st.prop_sprite = card
        pad = card.info.get("pad", 0)
        y = top if not (self.portrait and self.pack is not None) else max(top, bottom - (card.height - 2 * pad))
        st.prop_xy = (x - pad, y - pad)
        st.callout_sprites, st.callout_xy, st.callout_times = [], [], []

    def _draw_invoice(self, frame: Image.Image, st: _BeatState, t: float) -> None:
        """Printer slot + receipt unrolling out of it, then a scan line over the QR and a compliance badge."""
        card = st.prop_sprite
        if card is None or t < st.prop_t:
            return
        unit = min(self.W, self.H)
        pad = card.info.get("pad", 0)
        x, y = st.prop_xy
        p = _ease_out((t - st.prop_t) / PRINT_SECONDS)
        fade_out = _ease((st.t1 - t) / 0.25)
        # Printer slot (dark bar the paper comes out of).
        slot_h = max(8, int(unit * 0.018))
        slot = _rounded(card.width - pad * 2 + int(unit * 0.03), slot_h, slot_h // 2, (24, 30, 44, 240), shadow=False)
        sy = y + pad - slot_h // 2
        if fade_out < 1:
            slot = _fade(slot, fade_out)
        # Paper: revealed from the top down (printing), with a tiny feed jitter while it prints.
        vis_h = max(1, int(card.height * p))
        jitter = int(math.sin(t * 60) * 1.5) if p < 1 else 0
        paper = card.crop((0, 0, card.width, vis_h))
        if fade_out < 1:
            paper = _fade(paper, fade_out)
        frame.alpha_composite(paper, _clip_xy(x, y + jitter, paper, self.W, self.H))
        frame.alpha_composite(slot, _clip_xy(x + pad - int(unit * 0.015), sy, slot, self.W, self.H))
        if p < 1:
            return
        qb = card.info.get("qr_box")
        if not qb:
            return
        q0x, q0y, q1x, q1y = qb
        # Scan line sweeping the QR twice.
        ts = t - st.prop_t - PRINT_SECONDS
        accent = self.brand.accent
        if 0 <= ts < 1.3:
            k = (ts / 0.65) % 1.0
            ly = int(y + q0y + (q1y - q0y) * k)
            glow = Image.new("RGBA", (q1x - q0x + 16, 18), (0, 0, 0, 0))
            gd = ImageDraw.Draw(glow)
            for i in range(9):
                a = int(150 * (1 - i / 9))
                gd.line((0, 9 - i, glow.width, 9 - i), fill=(*accent, a // 3))
                gd.line((0, 9 + i, glow.width, 9 + i), fill=(*accent, a // 3))
            gd.line((0, 9, glow.width, 9), fill=(*accent, 255), width=3)
            frame.alpha_composite(glow, _clip_xy(x + q0x - 8, ly - 9, glow, self.W, self.H))
        # Compliance badge pops in after the scan.
        if ts >= 1.1:
            kb = _ease_back((ts - 1.1) / 0.35)
            f = self._font(min(unit * 0.034, card.width * 0.062), "bold")
            label = "ZATCA-compliant"
            tw = int(text_width(f, label))
            ic = int(f.size * 1.1)
            bw, bh = tw + ic + int(unit * 0.05), int(f.size * 1.9)
            badge = _rounded(bw, bh, bh // 2, (22, 140, 80, 245))
            bd = ImageDraw.Draw(badge)
            cx, cy = 14 + int(unit * 0.018) + ic // 2, 14 + bh // 2
            bd.ellipse((cx - ic // 2, cy - ic // 2, cx + ic // 2, cy + ic // 2), fill=(255, 255, 255))
            r = ic / 2
            bd.line([(cx - r * 0.45, cy), (cx - r * 0.1, cy + r * 0.38), (cx + r * 0.5, cy - r * 0.38)],
                    fill=(22, 140, 80), width=max(2, int(ic * 0.14)))
            bd.text((cx + ic // 2 + int(unit * 0.014), 14 + (bh - f.size * 1.2) / 2), label, font=f, fill=(255, 255, 255))
            sc = max(0.05, min(1.15, kb))
            if abs(sc - 1) > 0.01:
                badge = badge.resize((max(1, int(badge.width * sc)), max(1, int(badge.height * sc))), Image.Resampling.BILINEAR)
            if fade_out < 1:
                badge = _fade(badge, fade_out)
            bx = x + (card.width - badge.width) // 2
            # In the slot the receipt leaves free under the QR: the code itself stays scannable.
            by = y + int(card.info.get("badge_y", q1y + badge.height // 2)) - badge.height // 2
            frame.alpha_composite(badge, _clip_xy(bx, by, badge, self.W, self.H))

    def _chip(self, text: str, font: Any, max_w: int) -> Image.Image:
        unit = min(self.W, self.H)
        icon = int(font.size * 1.25)
        pad = int(unit * 0.022)
        lines = _wrap(text, font, max_w - icon - pad * 3, 2)
        lh = int(font.size * 1.22)
        tw = int(max(text_width(font, shape_for_pillow(ln)) for ln in lines))
        bw = pad * 3 + icon + tw
        bh = max(icon, lh * len(lines)) + pad * 2 - int(font.size * 0.1)
        card = _rounded(bw, bh, bh // 2 if len(lines) == 1 else int(unit * 0.025), (255, 255, 255, 246))
        d = ImageDraw.Draw(card)
        o = 14
        ix = o + pad if not self.arabic else o + bw - pad - icon
        iy = o + (bh - icon) // 2
        d.ellipse((ix, iy, ix + icon, iy + icon), fill=self.brand.accent)
        # Tick mark
        d.line(
            [(ix + icon * 0.27, iy + icon * 0.52), (ix + icon * 0.44, iy + icon * 0.69), (ix + icon * 0.74, iy + icon * 0.33)],
            fill=(255, 255, 255), width=max(3, icon // 8), joint="curve",
        )
        ty = o + (bh - lh * len(lines)) // 2 - int(font.size * 0.06)
        for k, ln in enumerate(lines):
            s = shape_for_pillow(ln)
            tx = ix + icon + pad if not self.arabic else ix - pad - int(text_width(font, s))
            d.text((tx, ty + k * lh), s, font=font, fill=self.brand.bg_top)
        return card

    def _end_card(self, max_w: int) -> Image.Image:
        unit = min(self.W, self.H)
        pad = int(unit * 0.045)
        inner = max_w - pad * 2
        logo = None
        if self.brand.logo_path:
            try:
                lp = _transparent_logo_path(self.brand.logo_path)
                if lp is not None:
                    logo = load_scaled_logo(lp, int(inner * 0.8), int(unit * 0.16))
            except OSError:
                logo = None
        f_web = self._font(unit * 0.038, "semibold")
        f_cta, cta_lines = _fit_wrap(
            self.plan.cta or self.plan.beats[-1].headline,
            lambda sz: self._font(sz, "display" if not self.arabic else "bold"),
            unit * 0.062,
            inner,
            2,
        )
        web = self.plan.website
        h = pad
        if logo is not None:
            h += logo.height + int(unit * 0.03)
        lh = int(f_cta.size * 1.15)
        h += lh * len(cta_lines) + int(unit * 0.02)
        pill_h = int(f_web.size * 2.0)
        if web:
            h += pill_h + int(unit * 0.01)
        h += pad
        card = _rounded(max_w, h, int(unit * 0.03), (255, 255, 255, 248))
        d = ImageDraw.Draw(card)
        o = 14
        y = o + pad
        if logo is not None:
            card.alpha_composite(logo, (o + (max_w - logo.width) // 2, y))
            y += logo.height + int(unit * 0.03)
        for ln in cta_lines:
            s = shape_for_pillow(ln)
            d.text((o + (max_w - text_width(f_cta, s)) // 2, y), s, font=f_cta, fill=self.brand.bg_top)
            y += lh
        y += int(unit * 0.02)
        if web:
            s = shape_for_pillow(web)
            pw = int(text_width(f_web, s)) + pill_h
            px = o + (max_w - pw) // 2
            d.rounded_rectangle((px, y, px + pw, y + pill_h), pill_h // 2, fill=self.brand.accent)
            d.text((px + pill_h // 2, y + (pill_h - f_web.size * 1.2) / 2), s, font=f_web, fill=(255, 255, 255))
        return card

    def _logo_badge(self) -> Image.Image | None:
        if not self.brand.logo_path:
            return None
        unit = min(self.W, self.H)
        try:
            lp = _transparent_logo_path(self.brand.logo_path)
            if lp is None:
                return None
            logo = load_scaled_logo(lp, int(unit * 0.28), int(unit * 0.085))
        except OSError:
            return None
        # Render transparent logo directly with NO opaque white rectangular box.
        pad = 14
        out = Image.new("RGBA", (logo.width + pad * 2, logo.height + pad * 2), (0, 0, 0, 0))
        out.alpha_composite(logo, (pad, pad))
        return out

    # ------------------------------------------------------------------ captions

    def _build_captions(self) -> list[tuple[float, float, list[TimedWord], list[tuple[int, int, int]], Any]]:
        """Chunks of words: (start, end, words, word boxes (x, w, line), font)."""
        f = self._caption_font()
        space = text_width(f, " ")
        max_w = self._text_column("left")[1] - min(self.W, self.H) * 0.03

        def _lines(ws: list[TimedWord]) -> int:
            line, x = 1, 0.0
            for w in ws:
                ww = text_width(f, shape_for_pillow(w.text))
                if x > 0 and x + ww > max_w:
                    line += 1
                    x = 0.0
                x += ww + space
            return line

        chunks: list[list[TimedWord]] = []
        cur: list[TimedWord] = []
        for w in self.words:
            gap = (w.start - cur[-1].end) if cur else 0.0
            if cur and (_lines(cur + [w]) > 2 or gap > 0.55 or len(cur) >= 9):
                chunks.append(cur)
                cur = []
            cur.append(w)
            if re.search(r"[.!?؟]$", w.text) and len(cur) >= 3:
                chunks.append(cur)
                cur = []
        if cur:
            chunks.append(cur)
        out = []
        for i, ch in enumerate(chunks):
            start = ch[0].start - 0.06
            nxt = chunks[i + 1][0].start - 0.06 if i + 1 < len(chunks) else ch[-1].end + 0.8
            end = min(nxt, ch[-1].end + 0.45)
            boxes = []
            line, x = 0, 0.0
            for w in ch:
                ww = text_width(f, shape_for_pillow(w.text))
                if x > 0 and x + ww > max_w:
                    line += 1
                    x = 0.0
                boxes.append((int(x), int(ww), line))
                x += ww + space
            out.append((start, end, ch, boxes, f))
        return out

    def _draw_captions(self, frame: Image.Image, t: float, side: str = "left") -> None:
        chunk = next((c for c in self._caption_chunks if c[0] <= t < c[1]), None)
        if chunk is None:
            return
        start, _end, words, boxes, f = chunk
        W, H = self.W, self.H
        n_lines = max(b[2] for b in boxes) + 1
        lh = int(f.size * 1.32)
        line_w = [0] * n_lines
        for (x, w, ln) in boxes:
            line_w[ln] = max(line_w[ln], x + w)
        # Bottom-anchored inside the text area (never over the presenter).
        base_y = self._caption_bottom() - n_lines * lh
        col_x, col_w = self._text_column(side)
        pad_x = int(min(W, H) * 0.015)
        appear = _ease_out((t - start) / 0.12)
        layer = Image.new("RGBA", (W, n_lines * lh + 30), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        active = None
        for k, w in enumerate(words):
            if w.start - 0.03 <= t:
                active = k
        # Soft dark plate behind the block keeps the words readable on any set.
        block_w = max(line_w) + pad_x * 2 + int(f.size * 0.5)
        if self.portrait:
            bx0 = (W - block_w) // 2
        elif self.arabic:
            bx0 = col_x + col_w - block_w + int(f.size * 0.25)
        else:
            bx0 = col_x - int(f.size * 0.25)
        d.rounded_rectangle((bx0, 0, bx0 + block_w, n_lines * lh + 22), int(f.size * 0.4), fill=(*self.brand.bg_top, 150))
        for k, (w, (x, ww, ln)) in enumerate(zip(words, boxes)):
            lw = line_w[ln]
            if self.arabic:
                x = lw - x - ww
            if self.portrait:
                lx = (W - lw) // 2 + x
            elif self.arabic:
                lx = col_x + col_w - pad_x - lw + x
            else:
                lx = col_x + pad_x + x
            ly = ln * lh + 10
            s = shape_for_pillow(w.text)
            if k == active:
                pad = int(f.size * 0.22)
                d.rounded_rectangle((lx - pad, ly - pad * 0.45, lx + ww + pad, ly + f.size * 1.18 + pad * 0.2), int(f.size * 0.25),
                                    fill=(*self.brand.accent, 255))
                d.text((lx, ly), s, font=f, fill=(255, 255, 255))
            else:
                spoken = active is not None and k < active
                d.text((lx, ly), s, font=f, fill=(255, 255, 255) if spoken else (236, 240, 246),
                       stroke_width=max(2, f.size // 12), stroke_fill=(10, 18, 32))
        if appear < 1:
            layer = _fade(layer, appear)
        frame.alpha_composite(layer, (0, base_y - 10 + int((1 - appear) * 12)))

    # ------------------------------------------------------------------ background

    def _backdrop(self, set_name: str) -> Image.Image:
        cached = self._backdrop_cache.get(set_name)
        if cached is not None:
            return cached
        path = self._backdrops.get(set_name) or next(iter(self._backdrops.values()), None)
        if path is None:
            # Every set is footage (or none given): a brand gradient covers any frame the decoder missed.
            g = np.linspace(0.0, 1.0, self.H, dtype=np.float32)[:, None, None]
            top, bot = np.array(self.brand.bg_top, np.float32), np.array(self.brand.bg_bottom, np.float32)
            arr = np.broadcast_to(top * (1 - g) + bot * g, (self.H, self.W, 3)).astype(np.uint8)
            img = Image.fromarray(np.ascontiguousarray(arr), "RGB")
        else:
            with Image.open(path) as im:
                img = im.convert("RGB")
        # Cover the frame with 14% overscan for the camera drift.
        k = max(self.W / img.width, self.H / img.height) * 1.14
        img = img.resize((max(1, int(img.width * k)), max(1, int(img.height * k))), Image.Resampling.LANCZOS)
        self._backdrop_cache[set_name] = img
        return img

    def _bg_for(self, st: _BeatState) -> Image.Image:
        if st.bg is None:
            img = self._backdrop(st.beat.set_name)
            if self.pack is None:
                st.bg = img  # scene videos: the photo IS the subject, keep it sharp
            else:
                blur = {"far": 1.0, "wide": 1.2, "medium": 2.4, "close": 4.0}[st.shot] * min(self.W, self.H) / 720
                st.bg = img.filter(ImageFilter.GaussianBlur(blur))
        return st.bg

    def _make_particles(self) -> list[tuple[float, float, float, float, Image.Image]]:
        parts = []
        unit = min(self.W, self.H)
        for _ in range(14):
            r = int(self.rng.uniform(unit * 0.008, unit * 0.03))
            spr = Image.new("RGBA", (r * 4, r * 4), (0, 0, 0, 0))
            col = (255, 244, 220) if self.rng.random() < 0.7 else self.brand.accent
            ImageDraw.Draw(spr).ellipse((r, r, r * 3, r * 3), fill=(*col, int(self.rng.uniform(40, 90))))
            spr = spr.filter(ImageFilter.GaussianBlur(r * 0.6))
            parts.append((self.rng.random(), self.rng.random(), self.rng.uniform(0.006, 0.02), self.rng.uniform(0, 6.28), spr))
        return parts

    # ------------------------------------------------------------------ frame

    def _pose_at(self, st: _BeatState, t: float) -> tuple[str, str, float]:
        """(previous pose, current pose, blend 0..1 toward current)."""
        segs = st.segs
        for k, s in enumerate(segs):
            if s.t0 <= t < s.t1 or k == len(segs) - 1:
                prev = segs[k - 1].pose if k > 0 else s.pose
                p = (t - s.t0) / POSE_BLEND
                return prev, s.pose, _ease(p)
        return "base", "base", 1.0

    def _beat_index(self, t: float) -> int:
        for i, st in enumerate(self.beats):
            if t < st.t1:
                return i
        return len(self.beats) - 1

    def _render_beat(self, st: _BeatState, t: float, frame_idx: int) -> Image.Image:
        W, H = self.W, self.H
        lt = t - st.t0
        dur = max(0.5, st.t1 - st.t0)
        push = _ease(lt / dur)
        # ---------------- background: slow push-in + lateral drift (parallax against the presenter)
        scene = self.pack is None
        vbg = self._vbg.get(frame_idx) if scene else None
        if vbg is not None:
            # Streamed background (footage / still with camera move / 2D / 3D scene): scrim and overlays.
            frame = vbg.convert("RGBA")
            if self.fx_light:
                self._draw_particles(frame, t)
            frame.alpha_composite(self._text_scrim(st.panel_side))
            self._draw_invoice(frame, st, t)
            return self._draw_panel(frame, st, t, lt)
        bg = self._bg_for(st)
        # Scene videos (no presenter): a stronger, Ken Burns-style camera move carries the shot.
        zoom_b = 1.0 + (0.10 if scene else 0.035) * push
        drift = (0.5 - push) * (0.05 if scene else 0.035) * W * (1 if st.char_side == "right" else -1)
        cx, cy = bg.width / 2 + drift, bg.height / 2
        a = 1.0 / zoom_b
        frame = bg.transform((W, H), Image.Transform.AFFINE, (a, 0, cx - a * W / 2, 0, a, cy - a * H / 2),
                             resample=Image.Resampling.BILINEAR).convert("RGBA")
        # ---------------- ambient light particles
        self._draw_particles(frame, t)
        if scene:
            frame.alpha_composite(self._text_scrim(st.panel_side))
            self._draw_invoice(frame, st, t)
        else:
            # The invoice goes in BEHIND the presenter: if his pointing arm reaches it, he is in front.
            self._draw_invoice(frame, st, t)
            frame.alpha_composite(self._presenter_layer(st, t, frame_idx, push))
        return self._draw_panel(frame, st, t, lt)

    def _draw_particles(self, frame: Image.Image, t: float) -> None:
        W, H = self.W, self.H
        for (px, py, sp, ph, spr) in self._particles:
            x = int((px * W + math.sin(t * 0.4 + ph) * W * 0.02) % W)
            y = int(((py - t * sp) % 1.0) * H)
            frame.alpha_composite(spr, (max(0, min(W - spr.width, x)), max(0, min(H - spr.height, y))))

    def _text_scrim(self, side: str) -> Image.Image:
        """Scene videos: a soft darkening behind the text area so white text reads on any photo."""
        key = f"scrim_{side}"
        hit = self._backdrop_cache.get(key)
        if hit is not None:
            return hit
        W, H = self.W, self.H
        a = np.zeros((H, W), dtype=np.float32)
        if self.portrait:
            yy = np.linspace(0, 1, H)[:, None]
            a += np.clip(1 - yy / 0.45, 0, 1) ** 1.5 * 0.62 + np.clip((yy - 0.66) / 0.34, 0, 1) ** 1.5 * 0.72
        else:
            xx = np.linspace(0, 1, W)[None, :]
            v = np.clip(1 - xx / 0.62, 0, 1) if side == "left" else np.clip((xx - 0.38) / 0.62, 0, 1)
            a += v ** 1.4 * 0.70
        navy = self.brand.bg_top
        img = Image.new("RGBA", (W, H), (*navy, 0))
        img.putalpha(Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8)))
        self._backdrop_cache[key] = img  # type: ignore[assignment]
        return img

    def _presenter_layer(self, st: _BeatState, t: float, frame_idx: int, push: float) -> Image.Image:
        W, H = self.W, self.H
        h_frac, eye_frac = self._shot_params(st.shot)
        Wp, Hp = self.pack.size
        raw_h = Hp - PAD_TOP
        scale = H * h_frac / raw_h
        work = self._scaled_pack(scale * 1.06)
        zoom = 1.0 + 0.05 * push
        prev_pose, cur_pose, bl = self._pose_at(st, t)
        poses = work["poses"]
        img = poses.get(cur_pose, poses["base"])
        if bl < 1.0 and prev_pose != cur_pose:
            img = Image.blend(poses.get(prev_pose, poses["base"]), img, bl)
        else:
            img = img.copy()
        # Mouth: untouched in "still" mode; neural lip sync patches, or mouth shapes, otherwise.
        face = self.face_track.at(frame_idx) if (self.face_track is not None and self.mouth == "neural") else None
        weights = self.visemes.at(frame_idx) if self.mouth == "shapes" else {}
        if face is not None and work["fbox"] is not None:
            x0, y0, x1, y1 = work["fbox"]
            patch = Image.fromarray(face, "RGBA").resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR)
            region = img.crop((x0, y0, x1, y1))
            region.paste(patch.convert("RGB"), (0, 0), patch.getchannel("A"))
            img.paste(region, (x0, y0))
        if weights:
            x0, y0, x1, y1 = work["mbox"]
            region = np.asarray(img.crop((x0, y0, x1, y1))).astype(np.float32)
            mix = np.zeros_like(region[..., :3])
            mask_tot = np.zeros(region.shape[:2], dtype=np.float32)
            for v, wv in weights.items():
                patch = work["mouths"][v]
                m = patch[..., 3:4] / 255.0 * wv
                mix += patch[..., :3] * m
                mask_tot += m[..., 0]
            mask_tot = np.clip(mask_tot, 0.0, 1.0)
            region[..., :3] = region[..., :3] * (1 - mask_tot[..., None]) + mix
            img.paste(Image.fromarray(np.clip(region, 0, 255).astype(np.uint8), "RGBA"), (x0, y0))
        bw = float(self.blinks[frame_idx]) if frame_idx < len(self.blinks) else 0.0
        if bw > 0 and work["blink"] is not None:
            x0, y0, x1, y1 = work["ebox"]
            region = np.asarray(img.crop((x0, y0, x1, y1))).astype(np.float32)
            patch = work["blink"]
            m = patch[..., 3:4] / 255.0 * bw
            region[..., :3] = region[..., :3] * (1 - m) + patch[..., :3] * m
            img.paste(Image.fromarray(np.clip(region, 0, 255).astype(np.uint8), "RGBA"), (x0, y0))
        # Body motion: breathing, idle sway, talking bob, a small settle when a gesture changes.
        env = float(self.env[frame_idx]) if frame_idx < len(self.env) else 0.0
        settle = math.sin(math.pi * bl) * 0.008 if (bl < 1.0 and prev_pose != cur_pose) else 0.0
        r = (zoom / 1.06) * (1 + 0.0035 * math.sin(2 * math.pi * t / 3.7) + settle)
        theta = math.radians(0.45 * math.sin(2 * math.pi * t / 6.3) + 0.2 * math.sin(2 * math.pi * t / 2.9 + 1.0))
        ex, ey = work["eye"]
        cx_frac = st.char_x if st.char_x is not None else self._char_x(st.char_side)
        target_x = W * cx_frac + W * 0.006 * math.sin(2 * math.pi * t / 9.0)
        bob = -env * H * 0.005 + H * 0.002 * math.sin(2 * math.pi * t / 3.7)
        if self.portrait:
            # Pin the top of the head just under the text band (zoom grows downwards, never into the text).
            head_px = self.pack.head_top * work["scale"]
            target_y = H * eye_frac + (ey - head_px) * r + bob
        else:
            target_y = H * eye_frac + bob
        # Keep the waist cut below the frame edge.
        bottom_out = target_y + (img.height - ey) * r
        if bottom_out < H + 6:
            target_y += (H + 6) - bottom_out
        pu, pv = ex, img.height  # rotate around the hips
        px = target_x
        py = target_y + (pv - ey) * r
        c, s = math.cos(theta), math.sin(theta)
        coeffs = (c / r, s / r, pu - (c * px + s * py) / r, -s / r, c / r, pv - (-s * px + c * py) / r)
        return img.transform((W, H), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BICUBIC)

    def _draw_panel(self, frame: Image.Image, st: _BeatState, t: float, lt: float) -> Image.Image:
        W, H = self.W, self.H
        # ---------------- panel: headline card + callout chips
        if st.headline_sprite is not None:
            p_in = _ease_out((lt - 0.2) / 0.4)
            if p_in > 0:
                dx = int((1 - p_in) * W * 0.06) * (-1 if st.panel_side != "right" else 1)
                spr = st.headline_sprite if p_in >= 1 else _fade(st.headline_sprite, p_in)
                frame.alpha_composite(spr, _clip_xy(st.panel_xy[0] + dx, st.panel_xy[1], spr, W, H))
        for spr, (x, y), ct in zip(st.callout_sprites, st.callout_xy, st.callout_times):
            p = (t - ct) / 0.32
            if p <= 0:
                continue
            k = _ease_back(p)
            alpha = _ease_out(p * 1.4)
            sc = 0.82 + 0.18 * min(1.0, k)
            sp = spr
            if sc < 0.999:
                sp = spr.resize((max(1, int(spr.width * sc)), max(1, int(spr.height * sc))), Image.Resampling.BILINEAR)
            if alpha < 1:
                sp = _fade(sp, alpha)
            ox = x + (spr.width - sp.width) // 2 + int((1 - min(1.0, k)) * 24 * (-1 if st.panel_side != "right" else 1))
            oy = y + (spr.height - sp.height) // 2
            frame.alpha_composite(sp, _clip_xy(ox, oy, sp, W, H))
        return frame

    def frame(self, i: int) -> Image.Image:
        t = i / self.fps
        bi = self._beat_index(t)
        st = self.beats[bi]
        img = self._render_beat(st, t, i)
        # Cross-dissolve into the next beat around the cut.
        if bi + 1 < len(self.beats):
            nxt = self.beats[bi + 1]
            d = nxt.t0 - t
            if 0 < d < BEAT_XFADE / 2:
                other = self._render_beat(nxt, t, i)
                img = Image.blend(img, other, 0.5 - d / BEAT_XFADE)
        if bi > 0:
            prv = self.beats[bi - 1]
            d = t - st.t0
            if 0 <= d < BEAT_XFADE / 2:
                other = self._render_beat(prv, t, i)
                img = Image.blend(other, img, 0.5 + d / BEAT_XFADE)
        # Global overlays: logo badge and captions.
        if self._logo is not None and st.beat.kind != "cta":
            unit = min(self.W, self.H)
            lx = self.W - self._logo.width - int(unit * 0.02) + 14 if (self.portrait or st.panel_side == "left") else int(unit * 0.02) - 14
            img.alpha_composite(self._logo, (max(0, lx), max(0, int(unit * 0.02) - 14)))
        self._draw_captions(img, t, st.panel_side)
        return img

    def warm(self) -> None:
        """Build the per-shot caches up front (the frame threads then only read them)."""
        Wp, Hp = self.pack.size if self.pack is not None else (1, 1)
        for st in self.beats:
            if self.pack is not None:
                h_frac, _ = self._shot_params(st.shot)
                self._scaled_pack(self.H * h_frac / (Hp - PAD_TOP) * 1.06)
            if st.beat.set_name not in self.video_bgs or self.pack is not None:
                self._bg_for(st)
            self._text_scrim(st.panel_side)


def _fade(img: Image.Image, a: float) -> Image.Image:
    a = max(0.0, min(1.0, a))
    if a >= 0.999:
        return img
    out = img.copy()
    alpha = out.getchannel("A").point(lambda v: int(v * a))
    out.putalpha(alpha)
    return out


def _clip_xy(x: int, y: int, spr: Image.Image, W: int, H: int) -> tuple[int, int]:
    return max(0, min(W - spr.width, int(x))), max(0, min(H - spr.height, int(y)))


# ============================================================================================ render


def scene_timeline(tl: "Studio3DTimeline") -> dict[str, Any]:
    """Scene-by-scene timeline of a built timeline: durations come from the voiceover's word timings."""
    scenes = []
    for i, st in enumerate(tl.beats):
        b = st.beat
        scenes.append({
            "index": i, "kind": b.kind, "start": round(st.t0, 3), "end": round(st.t1, 3),
            "duration": round(st.t1 - st.t0, 3), "narration": b.say, "headline": b.headline,
            "visual": b.visual, "background": str(tl.video_bgs.get(b.set_name) or tl._backdrops.get(b.set_name) or ""),
            "prop": st.prop,
        })
        if tl.performance is not None and i < len(tl.performance):
            perf = tl.performance[i].to_json()
            scenes[-1].update({"environment": perf["env"], "shot": perf["shot"], "character_x": perf["charX"],
                               "gestures": perf["gestures"]})
    return {"style": tl.scene_style if tl.pack is None else "presenter", "width": tl.W, "height": tl.H, "fps": tl.fps, "total_seconds": round(tl.total, 3),
            "voice_seconds": round(tl.audio_seconds, 3), "scenes": scenes}


def render_character3d_video(
    *,
    company: dict | None,
    plan: StudioPlan,
    words: list[TimedWord],
    loudness: np.ndarray,
    audio_seconds: float,
    pack: CharacterPack | None,
    backdrops: dict[str, Path],
    aspect_ratio: str,
    output_path: Path,
    cancel_check: Callable[[], bool] | None = None,
    voice_path: Path | None = None,
    mouth: str | None = None,
) -> AnimatedRenderResult:
    """Render the silent presenter picture (the worker mixes the same voiceover + music afterwards).

    ``mouth`` (default: env PRESENTER_MOUTH, else "still"):
    * "still"  - no lip sync: the presenter narrates with hand gestures and body motion (recommended);
    * "neural" - MuseTalk lip sync from ``voice_path`` (slow on CPU; falls back to "shapes" on failure);
    * "shapes" - mouth-shape (viseme) animation.

    ``pack=None`` renders the scene without a presenter over the ``backdrops`` stills. The free scene videos
    with streamed backgrounds (footage, 2D, 3D) are built by :mod:`video_engine` on top of
    :class:`Studio3DTimeline` and :func:`encode_timeline`."""
    import os

    mouth = (mouth or os.getenv("PRESENTER_MOUTH", "") or "still").strip().lower()
    if mouth not in ("still", "neural", "shapes"):
        mouth = "still"
    width, height = ASPECT_DIMENSIONS[aspect_ratio]
    face_track = None
    if mouth == "neural" and voice_path is not None and pack is not None:
        from video.animated.neural_lipsync import build_face_track, neural_lipsync_available
        from video.animated.visemes import load_audio_mono

        if neural_lipsync_available() and pack.meta.get("mouth_box"):
            try:
                samples = load_audio_mono(Path(voice_path))
                face_track = build_face_track(
                    pack.base, pack.meta, samples,
                    n_frames=int(math.ceil((audio_seconds + END_HOLD + 2) * FPS)), fps=FPS, cancel_check=cancel_check,
                )
            except InterruptedError as exc:
                raise AnimatedCancelledError("3D character rendering cancelled.") from exc
            except Exception as exc:  # noqa: BLE001 - fall back to mouth shapes rather than fail the video
                logger.warning("Neural lip sync failed, using mouth shapes: %s", exc)
                face_track = None
        if face_track is None:
            mouth = "shapes"
    tl = Studio3DTimeline(plan=plan, words=words, loudness=loudness, pack=pack, backdrops=backdrops,
                          brand=resolve_animated_brand(company), width=width, height=height,
                          audio_seconds=audio_seconds, face_track=face_track, mouth=mouth)
    return encode_timeline(tl, output_path, cancel_check=cancel_check)


def encode_timeline(
    tl: Studio3DTimeline,
    output_path: Path,
    *,
    feeder: Any = None,
    cancel_check: Callable[[], bool] | None = None,
) -> AnimatedRenderResult:
    """Render every frame of ``tl`` and pipe it into FFmpeg (silent H.264 MP4 at ``output_path``).

    ``feeder``: optional background streamer with ``fill(frame_range)`` (fills ``tl._vbg``) and ``close()``,
    called on the main thread ahead of each batch of frames; closed when rendering ends. Rendering holds the
    process-wide FFmpeg slot (one video at a time) and uses ``ANIMATED_RENDER_THREADS`` frame threads."""
    ff, _ = check_ffmpeg_available()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_name(f"{output_path.stem}.studio3d.tmp{output_path.suffix}")
    t0 = time.perf_counter()
    tl.warm()
    logger.info("3D studio timeline ready in %.1fs (%d frames, %d beats)", time.perf_counter() - t0, tl.n_frames, len(tl.beats))
    cmd = build_frame_pipe_command(ffmpeg_exe=ff, output_path=tmp_output, width=tl.W, height=tl.H, fps=FPS)
    sem = _get_semaphore()
    timeout_s = max(_ffmpeg_timeout_seconds(), 600.0)
    if not sem.acquire(timeout=timeout_s):
        if feeder is not None:
            feeder.close()
        raise AnimatedRenderError("Timed out waiting for FFmpeg rendering slot.")
    try:
        with tempfile.TemporaryFile() as stderr_file:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr_file)
            deadline = time.monotonic() + timeout_s
            stdin = proc.stdin
            workers = _render_workers()
            try:
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="studio3d") as pool:
                    window = workers * 3
                    for base in range(0, tl.n_frames, window):
                        idxs = range(base, min(tl.n_frames, base + window))
                        if feeder is not None:
                            feeder.fill(idxs)
                        if cancel_check and cancel_check():
                            _stop(proc)
                            raise AnimatedCancelledError("3D character rendering cancelled.")
                        if time.monotonic() > deadline:
                            _stop(proc)
                            raise AnimatedRenderError(f"3D character render timed out after {timeout_s:.0f}s.")
                        for im in pool.map(lambda k: tl.frame(k).convert("RGB").tobytes(), idxs):
                            if stdin is not None:
                                try:
                                    stdin.write(im)
                                except (BrokenPipeError, OSError):
                                    break
            finally:
                if feeder is not None:
                    feeder.close()
                if stdin is not None:
                    try:
                        stdin.close()
                    except OSError:
                        pass
            proc.wait(timeout=max(10.0, deadline - time.monotonic()))
            stderr_file.seek(0)
            err = stderr_file.read()
        if proc.returncode != 0:
            raise AnimatedRenderError(f"3D character FFmpeg failed ({proc.returncode}): {(err or b'').decode('utf-8', 'replace')[-400:]}")
        probe = probe_media_file(tmp_output, expect_audio=False)
        tmp_output.replace(output_path)
        logger.info("3D character video rendered in %.1fs", time.perf_counter() - t0)
        return AnimatedRenderResult(output_path=output_path, probe=probe, scene_count=len(tl.beats))
    finally:
        sem.release()
        if tmp_output.exists():
            try:
                tmp_output.unlink()
            except OSError:
                pass


__all__ = [
    "Beat",
    "StudioPlan",
    "Studio3DTimeline",
    "beat_count_for",
    "plan_beats",
    "plan_from_llm_json",
    "scene_timeline",
    "encode_timeline",
    "render_character3d_video",
]
