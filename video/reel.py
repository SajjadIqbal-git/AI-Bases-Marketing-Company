"""Presenter reel editor.

Turns one lip-synced presenter performance plus a few B-roll clips into a fast-cut social reel, the
way a human editor would cut it:

* a new shot every ~1.2-2.6 s (presenter wide -> B-roll -> presenter close-up -> ...),
* virtual camera moves on every presenter shot (slow push-ins, punch-ins, drifts),
* word-by-word captions with the spoken word highlighted,
* a hook headline in the first seconds, a label on each B-roll shot, the logo, and a branded end card.

The voiceover is the master clock. The avatar video is rendered from that same audio, so taking
avatar frames [t0, t1] for a presenter shot at [t0, t1] keeps the lip-sync exact; the voice keeps
playing over the B-roll cutaways. Long narrations are rendered as parallel avatar chunks whose seams
are hidden inside B-roll shots (faster wall-clock time, same cost).

Pure planning functions (`plan_shots`, `plan_avatar_chunks`, `caption_groups`, ...) have no I/O and are
unit-tested; `render_reel` performs a single FFmpeg pass.
"""

from __future__ import annotations

import difflib
import logging
import math
import os
import re
import subprocess
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger("postroom.video.reel")

FPS = 30
_PUNCT_END = (".", "!", "?", "؟", "۔")
_PUNCT_SOFT = (",", ";", ":", "،", "—", "-")


# --------------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------------


def reel_enabled() -> bool:
    """Presenter videos are edited as reels unless VIDEO_PRESENTER_REEL=false."""
    return os.getenv("VIDEO_PRESENTER_REEL", "true").strip().lower() not in ("0", "false", "no", "off")


def broll_model() -> str:
    from video.providers.fal_provider import H3_T2V_MODEL, LTX_T2V_MODEL

    # H3 Turbo renders a cinematic 5 s clip in ~6 s (measured); LTX takes ~85 s and looks softer.
    raw = os.getenv("VIDEO_BROLL_MODEL", "").strip()
    return raw if raw in (LTX_T2V_MODEL, H3_T2V_MODEL) else H3_T2V_MODEL


def broll_resolution(model: str | None = None) -> str:
    from video.providers.fal_provider import H3_T2V_MODEL

    return "768P" if (model or broll_model()) == H3_T2V_MODEL else "720P"


def broll_count_for(duration_seconds: float) -> int:
    """How many B-roll cutaways a presenter reel of this length gets (one every ~4 s of narration)."""
    try:
        cap = max(0, min(5, int(os.getenv("VIDEO_BROLL_MAX_CLIPS", "4"))))
    except ValueError:
        cap = 4
    d = float(duration_seconds or 0)
    if d < 4:
        n = 0
    elif d <= 7:
        n = 1
    elif d <= 11:
        n = 2
    elif d <= 16:
        n = 3
    else:
        n = 4
    return min(n, cap)


def broll_cost_usd(duration_seconds: float, model: str | None = None, resolution: str | None = None) -> float:
    """Conservative cost of the B-roll clips a presenter reel of this length will order."""
    from video.pricing import estimate_cost

    n = broll_count_for(duration_seconds)
    if n <= 0 or not reel_enabled():
        return 0.0
    model = model or broll_model()
    per_clip = estimate_cost(model, resolution=resolution or broll_resolution(model), duration_seconds=5.0).estimated_total_usd
    return round(per_clip * n, 4)


def broll_tiers() -> list[tuple[str, str]]:
    """B-roll (model, resolution) options, best first: sharp+fast, then cheaper H3, then budget LTX."""
    from video.providers.fal_provider import H3_T2V_MODEL, LTX_T2V_MODEL

    preferred = broll_model()
    if preferred == LTX_T2V_MODEL and os.getenv("VIDEO_BROLL_MODEL", "").strip() == LTX_T2V_MODEL:
        return [(LTX_T2V_MODEL, "720P")]  # explicitly pinned to the budget model
    return [(H3_T2V_MODEL, "768P"), (H3_T2V_MODEL, "480P"), (LTX_T2V_MODEL, "720P")]


def choose_broll(duration_seconds: float, base_cost_usd: float, cap_usd: float) -> tuple[str, str, float]:
    """Best B-roll tier whose total (presenter + clips) stays within the per-video spend cap.

    Returns (model, resolution, extra_cost). Falls back to the cheapest tier when nothing fits, so the
    spend check reports the real overage instead of silently dropping the cutaways.
    """
    tiers = broll_tiers()
    for model, res in tiers:
        extra = broll_cost_usd(duration_seconds, model, res)
        if base_cost_usd + extra <= cap_usd + 1e-9:
            return model, res, extra
    model, res = tiers[-1]
    return model, res, broll_cost_usd(duration_seconds, model, res)


def avatar_chunk_seconds(model: str | None = None) -> float:
    """Narrations longer than ~1.5x this are rendered as parallel avatar chunks (0 disables).

    Kling's render time grows with clip length, so it is split into ~6 s pieces. H3 Lip Sync renders a
    15 s clip about as fast as a 5 s one (and needs >= 5 s of audio per request), so it is split only
    past fal's 15 s price step.
    """
    default = "10" if model == "minimax/h3-max/lip-sync/image-to-video" else "6"
    raw = os.getenv("VIDEO_AVATAR_CHUNK_SECONDS", "").strip() if model != "minimax/h3-max/lip-sync/image-to-video" else ""
    try:
        return max(0.0, float(raw or default))
    except ValueError:
        return float(default)


# --------------------------------------------------------------------------------------------------
# Word timing
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str


def _norm(token: str) -> str:
    return re.sub(r"[^\w\u0600-\u06FF]+", "", (token or "").lower())


def proportional_words(script: str, start: float, end: float) -> list[Word]:
    """Spread script words over [start, end] by character weight (fallback when no ASR is available)."""
    words = (script or "").split()
    if not words:
        return []
    span = max(0.1, end - start)
    weights = [len(w) + 2 for w in words]
    total = float(sum(weights))
    out: list[Word] = []
    t = start
    for w, wt in zip(words, weights):
        d = span * wt / total
        out.append(Word(round(t, 3), round(t + d, 3), w))
        t += d
    return out


def align_script_words(script: str, heard: Sequence[Word], total: float) -> list[Word]:
    """Give every *script* word (what the viewer must read) the timing of the matching *heard* word.

    ASR mishears brand names ("Zakat" -> "a cat"), so the script text is kept and only the timing is
    borrowed. Unmatched script words are spread across the gap they fall into.
    """
    sw = (script or "").split()
    if not sw:
        return []
    if not heard:
        return proportional_words(script, 0.0, total)
    sn = [_norm(w) for w in sw]
    hn = [_norm(h.text) for h in heard]
    times: list[tuple[float, float] | None] = [None] * len(sw)
    sm = difflib.SequenceMatcher(a=sn, b=hn, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                times[i1 + k] = (heard[j1 + k].start, heard[j1 + k].end)
        elif tag == "replace" and j2 > j1:
            s, e = heard[j1].start, heard[j2 - 1].end
            spread = proportional_words(" ".join(sw[i1:i2]), s, e)
            for k, w in enumerate(spread):
                times[i1 + k] = (w.start, w.end)
    # Fill words the ASR did not hear at all between their timed neighbours.
    i = 0
    n = len(sw)
    while i < n:
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < n and times[j] is None:
            j += 1
        left = times[i - 1][1] if i > 0 and times[i - 1] else 0.0
        right = times[j][0] if j < n and times[j] else max(left + 0.3 * (j - i), total)
        if right <= left:
            right = left + 0.25 * (j - i)
        for k, w in enumerate(proportional_words(" ".join(sw[i:j]), left, right)):
            times[i + k] = (w.start, w.end)
        i = j
    spans = regularize_spans([(float(t[0]), float(t[1])) for t in times if t is not None], total)
    return [Word(s, e, w) for w, (s, e) in zip(sw, spans)]


MIN_WORD_SECONDS = 0.12


def regularize_spans(
    spans: Sequence[tuple[float, float]], total: float, min_len: float = MIN_WORD_SECONDS
) -> list[tuple[float, float]]:
    """Make word spans monotonic, non-overlapping and at least ``min_len`` long.

    ASR timestamps overlap (a word can "start" before the previous one ends) and sometimes collapse
    a word to a few milliseconds, which flashes a caption highlight for a single frame. Short words
    first take free silence after/before them, then borrow from a neighbour's surplus, and only push
    later words back as a last resort.
    """
    n = len(spans)
    s = [float(a) for a, _ in spans]
    e = [float(b) for _, b in spans]
    limit = max(float(total), max(e, default=0.0))
    for i in range(n):
        if i:
            s[i] = max(s[i], e[i - 1])
        s[i] = max(0.0, s[i])
        e[i] = max(e[i], s[i])
        need = min_len - (e[i] - s[i])
        if need <= 1e-9:
            continue
        nxt = s[i + 1] if i + 1 < n else limit
        take = min(need, max(0.0, nxt - e[i]))  # free gap after
        e[i] += take
        need -= take
        prv = e[i - 1] if i else 0.0
        take = min(need, max(0.0, s[i] - prv))  # free gap before
        s[i] -= take
        need -= take
        if need > 1e-9 and i + 1 < n:  # borrow from the next word's surplus
            nxt_s = max(s[i + 1], e[i])
            surplus = (max(e[i + 1], nxt_s) - nxt_s) - min_len
            take = min(need, max(0.0, surplus))
            e[i] += take
            s[i + 1] = max(s[i + 1], e[i])
            need -= take
        if need > 1e-9 and i:  # borrow from the previous word's surplus
            surplus = (e[i - 1] - s[i - 1]) - min_len
            take = min(need, max(0.0, surplus))
            s[i] -= take
            e[i - 1] -= take
            need -= take
        if need > 1e-9:  # crowded: push this word (and, via the next iteration, the rest) later
            e[i] += need
    out: list[tuple[float, float]] = []
    prev = 0.0
    for a, b in zip(s, e):
        a = round(max(a, prev), 3)
        b = round(max(b, a + min_len), 3)
        out.append((a, b))
        prev = b
    return out


def media_duration(path: Path) -> float:
    """Real duration of an audio/video file via ffprobe.

    Python's ``wave`` module trusts the RIFF header, and streamed/transcoded WAVs often carry a
    placeholder size (0xFFFFFFFF), which reads as a ~24-hour file. ffprobe decodes the real length.
    """
    from video.composer import ffprobe_bin

    proc = subprocess.run(
        [ffprobe_bin(), "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    try:
        dur = float((proc.stdout or "").strip().splitlines()[0])
    except (ValueError, IndexError):
        dur = 0.0
    if dur <= 0 or dur > 3600:
        # Header-less / lying container: count the decoded samples instead.
        try:
            dur = len(_decode_audio_16k(path)) / 16000.0
        except Exception:  # noqa: BLE001
            dur = 0.0
    return round(dur, 3)


_WHISPER_LOCK = threading.Lock()
_WHISPER_MODELS: dict[str, Any] = {}


def _decode_audio_16k(path: Path) -> Any:
    """Decode any audio file to 16 kHz mono float32 via FFmpeg.

    faster-whisper's own decoder (PyAV) breaks when the installed PyAV version does not match, which
    silently disabled word timing before; decoding with FFmpeg avoids that dependency entirely.
    """
    import numpy as np

    from video.composer import ffmpeg_bin

    proc = subprocess.run(
        [ffmpeg_bin(), "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
        capture_output=True,
        timeout=60,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def whisper_words(audio_path: Path, *, language: str | None = None) -> list[Word]:
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    size = os.getenv("WHISPER_MODEL_SIZE", "tiny").strip() or "tiny"
    with _WHISPER_LOCK:
        model = _WHISPER_MODELS.get(size)
        if model is None:
            model = WhisperModel(size, device="cpu", compute_type="int8")
            _WHISPER_MODELS[size] = model
    audio = _decode_audio_16k(audio_path)
    segments, _info = model.transcribe(
        audio,
        language=language if language in ("en", "ar") else None,
        word_timestamps=True,
        beam_size=1,
    )
    out: list[Word] = []
    for seg in segments:
        for w in seg.words or []:
            txt = (w.word or "").strip()
            if txt:
                out.append(Word(round(float(w.start), 3), round(float(w.end), 3), txt))
    return out


def word_timings(audio_path: Path, script: str, *, language: str, total: float) -> list[Word]:
    """Per-word timing for the approved script: Whisper word timestamps, else proportional."""
    heard: list[Word] = []
    try:
        heard = whisper_words(audio_path, language=language)
    except Exception as exc:  # noqa: BLE001 - captions must never fail the video
        logger.info("Word-level ASR unavailable, using proportional timing: %s", exc)
    if not heard:
        # Leave a small lead-in/out like a real speaker.
        return proportional_words(script, min(0.1, total * 0.03), max(0.2, total - 0.1))
    return align_script_words(script, heard, total)


# --------------------------------------------------------------------------------------------------
# Shot planning
# --------------------------------------------------------------------------------------------------

# (zoom_start, zoom_end, anchor_x_start, anchor_x_end, anchor_y)
FRAMINGS: dict[str, tuple[float, float, float, float, float]] = {
    "wide": (1.00, 1.08, 0.50, 0.50, 0.35),
    "medium": (1.20, 1.27, 0.44, 0.56, 0.28),
    "close": (1.45, 1.53, 0.50, 0.50, 0.20),
    "broll": (1.00, 1.09, 0.50, 0.50, 0.50),
}

MIN_SHOT = 0.9
MAX_PRESENTER_SHOT = 3.4


@dataclass(frozen=True)
class Shot:
    kind: str  # "presenter" | "broll"
    start: float
    end: float
    framing: str = "wide"
    broll: int = -1

    @property
    def duration(self) -> float:
        return self.end - self.start


def cut_candidates(words: Sequence[Word]) -> list[tuple[float, float]]:
    """(time, quality) cut points between words; sentence ends and pauses cut best."""
    out: list[tuple[float, float]] = []
    for a, b in zip(words, words[1:]):
        t = (a.end + b.start) / 2.0
        q = 1.0
        if a.text.endswith(_PUNCT_END):
            q = 3.0
        elif a.text.endswith(_PUNCT_SOFT):
            q = 2.0
        q += min(1.0, max(0.0, b.start - a.end) * 3.0)
        out.append((t, q))
    return out


def _snap(target: float, cands: Sequence[tuple[float, float]], lo: float, hi: float, window: float = 0.45) -> float:
    best = None
    best_score = -1e9
    for t, q in cands:
        if t < lo or t > hi or abs(t - target) > window:
            continue
        score = q - abs(t - target) * 2.5
        if score > best_score:
            best, best_score = t, score
    if best is None:
        return min(max(target, lo), hi)
    return best


def _presenter_framings(count: int) -> list[str]:
    cycle = ["close", "medium"]
    out = ["wide"]
    for i in range(1, count):
        out.append(cycle[(i - 1) % 2])
    return out[:count]


def plan_shots(total: float, words: Sequence[Word], broll_count: int) -> list[Shot]:
    """Cut list for the narration: presenter shots alternating with B-roll, cuts snapped to word gaps."""
    total = max(0.5, float(total))
    cands = cut_candidates(words)
    n = max(0, int(broll_count))
    b_len = p_len = 0.0
    while n > 0:
        b_len = min(2.4, max(1.2, 0.38 * total / n))
        p_len = (total - n * b_len) / (n + 1)
        if p_len >= 1.2:
            break
        n -= 1

    shots: list[Shot] = []
    if n == 0:
        if total >= 3.0:
            cut = _snap(total * 0.55, cands, MIN_SHOT * 1.4, total - MIN_SHOT)
            shots = [Shot("presenter", 0.0, cut), Shot("presenter", cut, total)]
        else:
            shots = [Shot("presenter", 0.0, total)]
    else:
        # Ideal boundaries for P B P B ... P (opening and closing on the presenter: hook + CTA).
        lengths: list[tuple[str, float]] = []
        for i in range(n):
            lengths.append(("presenter", p_len))
            lengths.append(("broll", b_len))
        lengths.append(("presenter", p_len))
        t = 0.0
        prev = 0.0
        bi = 0
        for idx, (kind, ln) in enumerate(lengths):
            if idx == len(lengths) - 1:
                end = total
            else:
                remaining = len(lengths) - idx - 1
                end = _snap(t + ln, cands, prev + MIN_SHOT, total - MIN_SHOT * remaining)
            if kind == "broll":
                shots.append(Shot("broll", prev, end, "broll", bi))
                bi += 1
            else:
                shots.append(Shot("presenter", prev, end))
            t += ln
            prev = end

    # Long presenter shots get a punch-in jump cut halfway (classic talking-head editing).
    split: list[Shot] = []
    for s in shots:
        if s.kind == "presenter" and s.duration > MAX_PRESENTER_SHOT:
            mid = _snap(s.start + s.duration / 2.0, cands, s.start + MIN_SHOT * 1.3, s.end - MIN_SHOT * 1.3, 0.7)
            split.append(Shot("presenter", s.start, mid))
            split.append(Shot("presenter", mid, s.end))
        else:
            split.append(s)
    framings = _presenter_framings(sum(1 for s in split if s.kind == "presenter"))
    out: list[Shot] = []
    pi = 0
    for s in split:
        if s.kind == "presenter":
            out.append(Shot("presenter", round(s.start, 3), round(s.end, 3), framings[pi]))
            pi += 1
        else:
            out.append(Shot("broll", round(s.start, 3), round(s.end, 3), "broll", s.broll))
    return out


def plan_avatar_chunks(shots: Sequence[Shot], total: float, max_chunk: float) -> list[tuple[float, float]]:
    """Split the narration into avatar render chunks whose seams sit in the middle of B-roll shots.

    Each chunk is rendered by the avatar model in parallel; the seam is never on screen because the
    viewer is watching B-roll at that moment. Returns [(start, end), ...] covering [0, total].
    """
    total = float(total)
    if max_chunk <= 0 or total <= max_chunk * 1.5:
        return [(0.0, total)]
    from itertools import combinations

    seams = sorted((s.start + s.end) / 2.0 for s in shots if s.kind == "broll")
    if not seams:
        return [(0.0, total)]
    # Wall-clock time is set by the LONGEST chunk, so pick the seam subset that minimises it
    # (ties: fewer requests). Every chunk stays >= 3 s so the avatar model has room to perform.
    best: tuple[float, int, tuple[float, ...]] = (total, 0, ())
    for k in range(1, min(3, len(seams)) + 1):
        for combo in combinations(seams, k):
            bounds = [0.0, *combo, total]
            lens = [b - a for a, b in zip(bounds, bounds[1:])]
            if min(lens) < 3.0:
                continue
            cand = (round(max(lens), 3), k, combo)
            if cand[:2] < best[:2]:
                best = cand
    bounds = [0.0, *best[2], total]
    return [(round(a, 3), round(b, 3)) for a, b in zip(bounds, bounds[1:])]


# --------------------------------------------------------------------------------------------------
# Captions
# --------------------------------------------------------------------------------------------------


def caption_groups(words: Sequence[Word], *, max_words: int = 3, max_chars: int = 18) -> list[list[Word]]:
    """Short caption cards (1-3 words) that break at punctuation and pauses, like reel captions."""
    groups: list[list[Word]] = []
    cur: list[Word] = []
    for i, w in enumerate(words):
        if cur:
            chars = sum(len(x.text) + 1 for x in cur) + len(w.text)
            gap = w.start - cur[-1].end
            if len(cur) >= max_words or chars > max_chars or gap > 0.45 or cur[-1].text.endswith(_PUNCT_END + _PUNCT_SOFT):
                groups.append(cur)
                cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    return groups


def _group_windows(groups: Sequence[Sequence[Word]], total: float) -> list[tuple[float, float]]:
    """On-screen window of each caption card (held through short pauses, never overlapping)."""
    out: list[tuple[float, float]] = []
    for i, g in enumerate(groups):
        start = g[0].start
        nxt = groups[i + 1][0].start if i + 1 < len(groups) else total
        end = g[-1].end + 0.35
        if nxt - g[-1].end < 0.6:
            end = nxt
        out.append((round(start, 3), round(min(end, nxt, total), 3)))
    return out


def captions_srt(words: Sequence[Word], total: float) -> str:
    groups = caption_groups(words, max_words=6, max_chars=42)
    lines: list[str] = []
    for i, ((s, e), g) in enumerate(zip(_group_windows(groups, total), groups), start=1):
        lines += [str(i), f"{_srt_time(s)} --> {_srt_time(e)}", " ".join(w.text for w in g), ""]
    return "\n".join(lines)


def _srt_time(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    hh, rem = divmod(ms, 3_600_000)
    mm, rem = divmod(rem, 60_000)
    ss, mmm = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{mmm:03d}"


def _is_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))


# --------------------------------------------------------------------------------------------------
# Visual design
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ReelStyle:
    primary: tuple[int, int, int] = (18, 59, 115)
    accent: tuple[int, int, int] = (73, 165, 232)
    highlight: tuple[int, int, int] = (255, 211, 77)
    text_dark: tuple[int, int, int] = (12, 22, 38)
    # Derived by `finalize_style` so every text/background pair stays readable (WCAG contrast).
    on_primary: tuple[int, int, int] = (255, 255, 255)  # text on brand panels / the end card
    highlight_text: tuple[int, int, int] = (12, 22, 38)  # text on the highlight colour
    end_bottom: tuple[int, int, int] = (8, 27, 52)  # end-card gradient bottom
    cta_fill: tuple[int, int, int] = (255, 211, 77)  # end-card CTA box
    cta_text: tuple[int, int, int] = (12, 22, 38)


_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)


def relative_luminance(rgb: Sequence[int]) -> float:
    def ch(c: float) -> float:
        c = c / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (ch(float(x)) for x in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(a: Sequence[int], b: Sequence[int]) -> float:
    la, lb = relative_luminance(a), relative_luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _shade(rgb: Sequence[int], f: float) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(round(c * f)))) for c in rgb[:3])  # type: ignore[return-value]


def _best_text(bg: Sequence[int], dark: tuple[int, int, int]) -> tuple[int, int, int]:
    return _WHITE if contrast_ratio(_WHITE, bg) >= contrast_ratio(dark, bg) else dark


def finalize_style(style: ReelStyle) -> ReelStyle:
    """Resolve brand colours into readable pairs.

    * Panel/background colour: white text needs >= 4.5:1. A brand colour that only needs a slight
      darkening keeps white text; a light brand colour (pale yellow, mint, ...) keeps its hue and gets
      dark text instead; anything else is darkened until white text passes.
    * The caption highlight must carry readable text, and the end-card CTA box must stand off the
      end-card background (>= 3:1, the WCAG non-text contrast).
    """
    dark = style.text_dark
    p = tuple(int(c) for c in style.primary[:3])
    on = _WHITE
    if contrast_ratio(_WHITE, p) < 4.5:
        f = 1.0
        d = p
        while contrast_ratio(_WHITE, d) < 4.5 and f > 0.05:
            f -= 0.03
            d = _shade(p, f)
        if f >= 0.72 or contrast_ratio(dark, p) < 4.5:
            p = d
        else:
            on = dark
    if on == _WHITE:
        bottom = _shade(p, 0.45)
    else:
        f = 0.82  # light brands: a gentle gradient keeps the colour fresh instead of muddy
        bottom = _shade(p, f)
        while contrast_ratio(on, bottom) < 4.5 and f < 1.0:
            f = min(1.0, f + 0.05)
            bottom = _shade(p, f)
    hl = tuple(int(c) for c in style.highlight[:3])
    hl_text = _best_text(hl, dark)

    def stands_off(c: Sequence[int]) -> float:
        return min(contrast_ratio(c, p), contrast_ratio(c, bottom))

    cta = next((c for c in (hl, _WHITE, dark) if stands_off(c) >= 3.0), max((hl, _WHITE, dark), key=stands_off))
    return replace(
        style,
        primary=p,  # type: ignore[arg-type]
        on_primary=on,
        highlight=hl,  # type: ignore[arg-type]
        highlight_text=hl_text,
        end_bottom=bottom,
        cta_fill=cta,  # type: ignore[arg-type]
        cta_text=_best_text(cta, dark),
    )


def style_from_brand(primary: tuple[int, int, int] | None, accent: tuple[int, int, int] | None) -> ReelStyle:
    base = ReelStyle()
    return finalize_style(ReelStyle(primary=primary or base.primary, accent=accent or base.accent))


def _font(path_candidates: Sequence[str], size: int) -> Any:
    from PIL import ImageFont

    for p in path_candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    from video.animated.branding import load_font

    return load_font(size)


_CAPTION_FONTS = (
    r"C:\Windows\Fonts\ariblk.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)
_DEJAVU_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# (libass font name, bold flag, font files used to measure it)
_ASS_HEAD_EN = ("Arial Black", 0, (r"C:\Windows\Fonts\ariblk.ttf", r"C:\Windows\Fonts\arialbd.ttf", _DEJAVU_BOLD))
_ASS_BODY_EN = ("Arial", 1, (r"C:\Windows\Fonts\arialbd.ttf", _DEJAVU_BOLD))
_ASS_SMALL_EN = ("Arial", 0, (r"C:\Windows\Fonts\arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
_ASS_AR = ("Tahoma", 1, (r"C:\Windows\Fonts\tahomabd.ttf", r"C:\Windows\Fonts\tahoma.ttf", _DEJAVU_BOLD))

_MEASURE_FONTS: dict[tuple[str, ...], Any] = {}


def _raqm_available() -> bool:
    try:
        from PIL import features

        return bool(features.check("raqm"))
    except Exception:  # noqa: BLE001
        return False


_HAS_RAQM = _raqm_available()


def _ass_text_width(text: str, font: tuple[str, int, tuple[str, ...]], size: float) -> float:
    """Width in pixels that libass will give ``text`` at ASS font size ``size``.

    libass scales a font so that (winAscent + winDescent) == the ASS size, i.e. the em is smaller than
    the nominal size (Arial Black's em is only ~0.71x of it); Pillow's metrics give that ratio.
    """
    key = font[2]
    f = _MEASURE_FONTS.get(key)
    if f is None:
        f = _font(key, 100)
        _MEASURE_FONTS[key] = f
    try:
        asc, desc = f.getmetrics()
        ratio = max(0.8, (asc + desc) / 100.0)
        w = float(f.getlength(text)) * size / ratio / 100.0
        if _is_arabic(text) and not _HAS_RAQM:
            # Without raqm Pillow measures isolated letter forms; libass joins them (~20% narrower).
            w *= 0.82
        return w
    except Exception:  # noqa: BLE001 - bitmap fallback font
        return len(text) * size * 0.6


def _best_wrap(words: Sequence[str], measure: Any, max_w: float, max_lines: int, max_chars: int) -> list[str] | None:
    """Fewest lines (<= max_lines) that fit; among equals, the most balanced split."""
    n = len(words)
    if n == 0:
        return []

    def ok(line: str) -> bool:
        return measure(line) <= max_w and (max_chars <= 0 or len(line) <= max_chars)

    one = " ".join(words)
    if ok(one):
        return [one]
    best: tuple[float, list[str]] | None = None
    if max_lines >= 2:
        for i in range(1, n):
            ls = [" ".join(words[:i]), " ".join(words[i:])]
            if all(ok(x) for x in ls):
                score = max(measure(x) for x in ls)
                if best is None or score < best[0]:
                    best = (score, ls)
        if best is not None:
            return best[1]
    if max_lines >= 3:
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                ls = [" ".join(words[:i]), " ".join(words[i:j]), " ".join(words[j:])]
                if all(ok(x) for x in ls):
                    score = max(measure(x) for x in ls)
                    if best is None or score < best[0]:
                        best = (score, ls)
        if best is not None:
            return best[1]
    return None


def fit_text(
    text: str,
    font: tuple[str, int, tuple[str, ...]],
    size: float,
    max_w: float,
    max_lines: int,
    *,
    min_scale: float = 0.6,
    max_chars: int = 0,
) -> tuple[int, list[str]]:
    """Wrap ``text`` into at most ``max_lines`` lines no wider than ``max_w``, shrinking the font when
    needed; as a last resort the text is cut with an ellipsis. Returns (ass_font_size, lines)."""
    words = (text or "").split()
    if not words:
        return int(size), []
    cur = float(size)
    floor = max(8.0, size * min_scale)
    while True:
        lines = _best_wrap(words, lambda s: _ass_text_width(s, font, cur), max_w, max_lines, max_chars)
        if lines is not None:
            return int(cur), lines
        if cur <= floor:
            break
        cur = max(floor, cur * 0.93)

    def width(s: str) -> float:
        return _ass_text_width(s, font, cur)

    # Greedy fill at the smallest size; the overflow is cut on the last line.
    lines = []
    line = ""
    for w in words:
        cand = f"{line} {w}".strip()
        if line and (width(cand) > max_w or (max_chars and len(cand) > max_chars)):
            lines.append(line)
            line = w
        else:
            line = cand
    lines.append(line)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        while last and (width(last + "\u2026") > max_w or (max_chars and len(last) + 1 > max_chars)):
            last = last.rsplit(" ", 1)[0] if " " in last else last[:-1]
        lines[-1] = last.rstrip(" ,;:-") + "\u2026"
    widest = max(width(x) for x in lines)
    if widest > max_w:  # a single word longer than the line: shrink further rather than overflow
        cur = cur * max_w / widest
    return max(6, int(cur)), lines


def _ass_color(rgb: Sequence[int], alpha: int = 0) -> str:
    r, g, b = rgb[:3]
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def _ass_bgr(rgb: Sequence[int]) -> str:
    r, g, b = rgb[:3]
    return f"&H{b:02X}{g:02X}{r:02X}&"


def _ass_time(sec: float) -> str:
    cs = max(0, int(round(sec * 100)))
    hh, rem = divmod(cs, 360000)
    mm, rem = divmod(rem, 6000)
    ss, cc = divmod(rem, 100)
    return f"{hh:d}:{mm:02d}:{ss:02d}.{cc:02d}"


def _ass_escape(text: str) -> str:
    return (text or "").replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ").strip()


def _round_rect_path(w: float, h: float, r: float) -> str:
    """ASS vector drawing (\\p1) of a w x h rounded rectangle with its top-left at the origin."""
    w, h = int(round(w)), int(round(h))
    r = int(round(max(0.0, min(r, w / 2.0, h / 2.0))))
    k = int(round(r * 0.448))  # bezier handle offset from the corner (1 - 0.552)
    return (
        f"m {r} 0 l {w - r} 0 b {w - k} 0 {w} {k} {w} {r} l {w} {h - r} b {w} {h - k} {w - k} {h} {w - r} {h} "
        f"l {r} {h} b {k} {h} 0 {h - k} 0 {h - r} l 0 {r} b 0 {k} {k} 0 {r} 0"
    )


def _ass_panel(
    layer: int, start: float, end: float, x: float, y: float, w: float, h: float, r: float,
    color: Sequence[int], *, alpha: int = 0, fade: tuple[int, int] = (0, 0), move: tuple[int, int] | None = None,
    blur: float = 0.0,
) -> str:
    """Dialogue line drawing a rounded panel whose top-left is at (x, y). ``move`` = (dy, ms) slide-in."""
    xi, yi = int(round(x)), int(round(y))
    pos = f"\\move({xi},{yi + move[0]},{xi},{yi},0,{move[1]})" if move else f"\\pos({xi},{yi})"
    tags = f"\\an7{pos}\\bord0\\shad0\\1c{_ass_bgr(color)}\\1a&H{alpha:02X}&"
    if blur:
        tags += f"\\blur{blur:g}"
    if fade != (0, 0):
        tags += f"\\fad({fade[0]},{fade[1]})"
    return (
        f"Dialogue: {layer},{_ass_time(start)},{_ass_time(end)},Panel,,0,0,0,,"
        f"{{{tags}\\p1}}{_round_rect_path(w, h, r)}{{\\p0}}"
    )


def caption_band(width: int, height: int) -> tuple[int, int, int]:
    """(font_size, band_top, band_height) for the caption overlay."""
    fs = int(round(min(width * 0.068, height * 0.052)))
    band_h = int(fs * 3.4)
    center_y = int(height * (0.73 if height > width else 0.76))
    return fs, max(0, center_y - band_h // 2), band_h


def caption_center(width: int, height: int) -> int:
    fs, top, band_h = caption_band(width, height)
    return top + band_h // 2


def caption_top(width: int, height: int) -> int:
    """Top of a two-line caption card: overlays above the captions must end here."""
    fs, _, _ = caption_band(width, height)
    return caption_center(width, height) - int(fs * 1.28) - int(fs * 0.12)


def render_caption_frames(
    words: Sequence[Word],
    *,
    width: int,
    height: int,
    total: float,
    style: ReelStyle,
    out_dir: Path,
) -> tuple[Path, int] | None:
    """Render English word-highlight caption cards as transparent PNGs + an FFmpeg concat list.

    Returns (concat_list_path, band_top) or None when there is nothing to show.
    """
    from PIL import Image, ImageDraw

    groups = caption_groups(words)
    if not groups:
        return None
    fs, band_top, band_h = caption_band(width, height)
    out_dir.mkdir(parents=True, exist_ok=True)
    blank = out_dir / "cap_blank.png"
    Image.new("RGBA", (width, band_h), (0, 0, 0, 0)).save(blank)
    max_line_w = width * 0.86
    fonts: dict[int, Any] = {}

    def font_at(size: int) -> Any:
        if size not in fonts:
            fonts[size] = _font(_CAPTION_FONTS, size)
        return fonts[size]

    def layout(texts: list[str], font: Any) -> tuple[list[list[int]], float]:
        """Lines (as word indexes) and the widest line's width."""
        space = font.getlength(" ")
        widths = [font.getlength(t) for t in texts]
        whole = sum(widths) + space * (len(texts) - 1)
        if whole <= max_line_w or len(texts) == 1:
            return [list(range(len(texts)))], whole
        best = 1
        best_w = 1e9
        for k in range(1, len(texts)):
            a = sum(widths[:k]) + space * (k - 1)
            b = sum(widths[k:]) + space * (len(texts) - k - 1)
            if max(a, b) < best_w:
                best, best_w = k, max(a, b)
        return [list(range(best)), list(range(best, len(texts)))], best_w

    entries: list[tuple[Path, float]] = []
    cursor = 0.0
    windows = _group_windows(groups, total)
    hl_text = style.highlight_text
    for gi, (g, (gs, ge)) in enumerate(zip(groups, windows)):
        texts = [w.text for w in g]
        cfs = fs
        font = font_at(cfs)
        lines, widest = layout(texts, font)
        if widest > max_line_w:
            # One long word (or an unsplittable pair): shrink this card until it fits the frame.
            cfs = max(10, int(cfs * max_line_w / widest))
            font = font_at(cfs)
            lines, widest = layout(texts, font)
            while widest > max_line_w and cfs > 10:
                cfs -= 1
                font = font_at(cfs)
                lines, widest = layout(texts, font)
        space = font.getlength(" ")
        pad_x, pad_y = int(cfs * 0.22), int(cfs * 0.10)
        stroke = max(2, cfs // 16)
        line_h = int(cfs * 1.28)
        block_h = line_h * len(lines)
        y0 = (band_h - block_h) // 2
        for wi, w in enumerate(g):
            img = Image.new("RGBA", (width, band_h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)
            for li, idxs in enumerate(lines):
                line_w = sum(font.getlength(texts[i]) for i in idxs) + space * (len(idxs) - 1)
                x = (width - line_w) / 2.0
                y = y0 + li * line_h
                for i in idxs:
                    tw = font.getlength(texts[i])
                    if i == wi:
                        box = [x - pad_x, y - pad_y + cfs * 0.06, x + tw + pad_x, y + cfs * 1.12 + pad_y]
                        # Soft dark rim so the highlight box reads on bright footage too.
                        draw.rounded_rectangle(
                            [box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2],
                            radius=int(cfs * 0.24), fill=(0, 0, 0, 90),
                        )
                        draw.rounded_rectangle(box, radius=int(cfs * 0.22), fill=(*style.highlight, 255))
                        draw.text((x, y), texts[i], font=font, fill=(*hl_text, 255))
                    else:
                        draw.text((x + stroke, y + stroke * 1.5), texts[i], font=font, fill=(0, 0, 0, 120))
                        draw.text(
                            (x, y), texts[i], font=font, fill=(255, 255, 255, 255),
                            stroke_width=stroke, stroke_fill=(0, 0, 0, 200),
                        )
                    x += tw + space
            frame = out_dir / f"cap_{gi:03d}_{wi:02d}.png"
            img.save(frame)
            w_start = max(gs, w.start) if wi else gs
            w_end = g[wi + 1].start if wi + 1 < len(g) else ge
            if w_start > cursor + 0.01:
                entries.append((blank, w_start - cursor))
            entries.append((frame, max(0.04, w_end - w_start)))
            cursor = w_start + max(0.04, w_end - w_start)
    if total > cursor:
        entries.append((blank, total - cursor + 5.0))
    lst = out_dir / "captions.ffconcat"
    body = ["ffconcat version 1.0"]
    for p, d in entries:
        body.append(f"file '{p.resolve().as_posix()}'")
        body.append(f"duration {d:.3f}")
    body.append(f"file '{entries[-1][0].resolve().as_posix()}'")
    lst.write_text("\n".join(body) + "\n", encoding="utf-8")
    return lst, band_top


# --------------------------------------------------------------------------------------------------
# Overlay layout (headline, labels, end card) shared by the ASS overlay and the end-card background
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TextBlock:
    cx: int  # horizontal centre
    top: int
    fs: int  # ASS font size (== libass line height)
    lines: tuple[str, ...]
    font: tuple[str, int, tuple[str, ...]]
    box: tuple[int, int, int, int] | None = None  # (x, y, w, h) panel behind the text

    @property
    def height(self) -> int:
        return self.fs * len(self.lines)

    def width(self) -> float:
        return max((_ass_text_width(x, self.font, self.fs) for x in self.lines), default=0.0)


@dataclass(frozen=True)
class EndCardLayout:
    logo_tile: tuple[int, int, int, int] | None  # (x, y, w, h) of the white tile
    logo_pad: int
    name: TextBlock | None
    cta: TextBlock | None
    small: TextBlock | None


def _pick_font(text: str, en: tuple[str, int, tuple[str, ...]]) -> tuple[str, int, tuple[str, ...]]:
    return _ASS_AR if _is_arabic(text) else en


def _logo_size(logo_path: Path | None, max_w: int, max_h: int) -> tuple[int, int] | None:
    if logo_path is None or not Path(logo_path).is_file():
        return None
    try:
        from PIL import Image

        with Image.open(logo_path) as im:
            lw, lh = im.size
        s = min(max_w / max(1, lw), max_h / max(1, lh))
        return max(1, int(lw * s)), max(1, int(lh * s))
    except Exception:  # noqa: BLE001
        return None


def end_card_layout(
    width: int, height: int, *, name: str, cta: str, small: str, logo_path: Path | None
) -> EndCardLayout:
    """Measured, non-overlapping end-card layout.

    Portrait/square: logo, name (<= 2 lines), CTA box (<= 3 lines) and URL stacked top-down and centred.
    Landscape: logo on the left, the text column on the right. Everything shrinks together until it fits.
    """
    land = width > height * 1.2
    m = min(width, height)
    scale = 1.0
    for _attempt in range(8):
        if land:
            logo_cx, col_cx, col_w = int(width * 0.27), int(width * 0.71), width * 0.44
            logo_max = (int(width * 0.3 * scale), int(height * 0.3 * scale))
            name_fs0 = min(width * 0.05, height * 0.08) * scale
            cta_fs0 = min(width * 0.032, height * 0.052) * scale
            small_fs0 = min(width * 0.025, height * 0.04) * scale
            gap = height * 0.045 * scale
        else:
            logo_cx = col_cx = width // 2
            col_w = width * 0.84
            logo_max = (int(width * (0.5 if height > width * 1.2 else 0.42) * scale), int(height * 0.13 * scale))
            name_fs0 = min(width * 0.075, height * 0.052) * scale
            cta_fs0 = min(width * 0.05, height * 0.035) * scale
            small_fs0 = min(width * 0.038, height * 0.027) * scale
            gap = height * 0.035 * scale
        pad = max(6, int(m * 0.035 * scale))
        lsize = _logo_size(logo_path, *logo_max)
        if land and lsize is None:
            col_cx, col_w = width // 2, width * 0.8
        nb = sb = cb = None
        if name.strip():
            f = _pick_font(name, _ASS_HEAD_EN)
            fs, lines = fit_text(name, f, name_fs0, col_w, 2, min_scale=0.55)
            nb = TextBlock(col_cx, 0, fs, tuple(lines), f)
        if cta.strip():
            f = _pick_font(cta, _ASS_BODY_EN)
            px = cta_fs0 * 0.7
            fs, lines = fit_text(cta, f, cta_fs0, col_w - 2 * px, 3, min_scale=0.6)
            px, py = fs * 0.7, fs * 0.45
            tb = TextBlock(col_cx, 0, fs, tuple(lines), f)
            bw = tb.width() + 2 * px
            cb = TextBlock(col_cx, 0, fs, tuple(lines), f, (int(col_cx - bw / 2), 0, int(bw), int(tb.height + 2 * py)))
        if small.strip():
            f = _pick_font(small, _ASS_SMALL_EN)
            fs, lines = fit_text(small, f, small_fs0, col_w, 1, min_scale=0.6)
            sb = TextBlock(col_cx, 0, fs, tuple(lines), f)
        stack: list[tuple[str, int]] = []
        if lsize is not None and not land:
            stack.append(("logo", lsize[1] + 2 * pad))
        for key, blk in (("name", nb), ("cta", cb), ("small", sb)):
            if blk is not None:
                stack.append((key, blk.box[3] if blk.box else blk.height))
        total_h = sum(hh for _, hh in stack) + gap * max(0, len(stack) - 1)
        tile_h = (lsize[1] + 2 * pad) if lsize else 0
        avail = height * (0.86 if land else 0.84)
        if total_h <= avail and tile_h <= height * 0.9:
            break
        scale *= 0.9
    y = (height - total_h) / 2.0
    tops: dict[str, int] = {}
    for key, hh in stack:
        tops[key] = int(round(y))
        y += hh + gap
    tile = None
    if lsize is not None:
        tw, th = lsize[0] + 2 * pad, lsize[1] + 2 * pad
        ty = tops["logo"] if not land else int((height - th) / 2)
        tile = (int(logo_cx - tw / 2), ty, tw, th)

    def at(blk: TextBlock | None, key: str) -> TextBlock | None:
        if blk is None:
            return None
        top = tops[key]
        if blk.box is None:
            return replace(blk, top=top)
        bx, _, bw, bh = blk.box
        return replace(blk, top=top + int((bh - blk.height) / 2), box=(bx, top, bw, bh))

    return EndCardLayout(tile, pad, at(nb, "name"), at(cb, "cta"), at(sb, "small"))


def headline_block(width: int, height: int, text: str) -> TextBlock | None:
    """Hook headline: one rounded panel (<= 2 lines, ~22 chars/line in portrait) sitting just above
    the captions, i.e. on the chest, well below the presenter's face in every framing."""
    if not (text or "").strip():
        return None
    portrait = height > width * 1.2
    f = _pick_font(text, _ASS_HEAD_EN)
    fs0 = min(width * (0.062 if portrait else 0.045), height * (0.045 if portrait else 0.058))
    pad_x = fs0 * 0.6
    max_w = width * (0.86 if portrait else 0.6) - 2 * pad_x
    fs, lines = fit_text(text, f, fs0, max_w, 2, min_scale=0.7, max_chars=22 if portrait else 30)
    pad_x, pad_y = fs * 0.6, fs * 0.38
    blk = TextBlock(width // 2, 0, fs, tuple(lines), f)
    bw, bh = blk.width() + 2 * pad_x, blk.height + 2 * pad_y
    bottom = caption_top(width, height) - int(height * 0.012)
    top = int(bottom - bh)
    return replace(blk, top=int(top + pad_y), box=(int(width / 2 - bw / 2), top, int(bw), int(bh)))


def _text_event(layer: int, start: float, end: float, blk: TextBlock, color: Sequence[int], extra: str = "") -> str:
    name, bold, _ = blk.font
    body = "\\N".join(_ass_escape(x) for x in blk.lines)
    pos = "" if "\\move(" in extra else f"\\pos({blk.cx},{blk.top})"
    return (
        f"Dialogue: {layer},{_ass_time(start)},{_ass_time(end)},Text,,0,0,0,,"
        f"{{\\an8{pos}\\fn{name}\\b{bold}\\fs{blk.fs}\\1c{_ass_bgr(color)}{extra}}}{body}"
    )


def build_overlay_ass(
    *,
    width: int,
    height: int,
    style: ReelStyle,
    headline: str,
    headline_end: float,
    broll_labels: Sequence[tuple[float, float, str]],
    end_card_start: float | None,
    end_card_lines: tuple[str, str, str],
    arabic_words: Sequence[Word] | None,
    total: float,
    top_offset: int,
    end_layout: EndCardLayout | None = None,
) -> str:
    """ASS overlay for everything libass draws best (it shapes Arabic correctly, unlike Pillow here).

    Panels are ASS vector drawings sized from measured text, so each headline/label/CTA gets one clean
    rounded box instead of ragged per-line BorderStyle-3 boxes.
    """
    style = finalize_style(style)
    is_ar = _is_arabic(headline) or bool(arabic_words)
    on = style.on_primary
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        "Style: Panel,Arial,20,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1",
        "Style: Text,Arial,40,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,0,0,8,0,0,0,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    ev: list[str] = []
    # Hook headline: one rounded brand panel just above the captions (never over the face).
    hb = headline_block(width, height, headline)
    if hb is not None and hb.box is not None and headline_end > 0.6:
        bx, by, bw, bh = hb.box
        s, e = 0.15, headline_end
        mv = (int(height * 0.02), 260)
        ev.append(_ass_panel(1, s, e, bx + 3, by + 5, bw, bh, hb.fs * 0.42, _BLACK, alpha=0xA0,
                             fade=(180, 220), move=mv, blur=6))
        ev.append(_ass_panel(2, s, e, bx, by, bw, bh, hb.fs * 0.42, style.primary, alpha=0x08, fade=(180, 220), move=mv))
        x = hb.cx
        ev.append(_text_event(3, s, e, hb, on, f"\\fad(180,220)\\move({x},{hb.top + mv[0]},{x},{hb.top},0,{mv[1]})"))
    # B-roll labels: white rounded tag with an accent bar; top-left for LTR, top-right for Arabic (RTL).
    ls0 = min(width * 0.045, height * 0.034)
    for s, e, label in broll_labels:
        if not label.strip() or e - s <= 0.7:
            continue
        rtl = _is_arabic(label) or is_ar
        f = _pick_font(label, _ASS_BODY_EN)
        margin = int(width * 0.06)
        bar = max(4, int(ls0 * 0.16))
        fs, ll = fit_text(label, f, ls0, width * 0.72, 2, min_scale=0.7)
        blk = TextBlock(0, 0, fs, tuple(ll), f)
        px, py = fs * 0.55, fs * 0.32
        bw, bh = blk.width() + 2 * px + bar + fs * 0.2, blk.height + 2 * py
        by = max(top_offset, int(height * 0.14)) if height > width else top_offset
        bx = width - margin - bw if rtl else margin
        bar_x = bx + bw - bar - fs * 0.25 if rtl else bx + fs * 0.25
        text_cx = int(bx + (bw - bar - fs * 0.2) / 2) if rtl else int(bx + bar + fs * 0.2 + (bw - bar - fs * 0.2) / 2)
        st, en = s + 0.12, e - 0.05
        fade = (140, 120)
        ev.append(_ass_panel(1, st, en, bx + 2, by + 4, bw, bh, fs * 0.3, _BLACK, alpha=0xA8, fade=fade, blur=5))
        ev.append(_ass_panel(2, st, en, bx, by, bw, bh, fs * 0.3, _WHITE, alpha=0x0A, fade=fade))
        ev.append(_ass_panel(3, st, en, bar_x, by + py * 0.8, bar, bh - py * 1.6, bar / 2, style.accent, fade=fade))
        ev.append(_text_event(3, st, en, replace(blk, cx=text_cx, top=int(by + py)), style.text_dark, "\\fad(140,120)"))
    # Arabic captions: a translucent dark rounded panel behind each card; the spoken word turns the
    # highlight colour with a thick dark outline (readable over any footage).
    if arabic_words:
        speech_end = end_card_start if end_card_start is not None else total
        groups = caption_groups(arabic_words)
        cfs0 = min(width * 0.066, height * 0.05)
        cy = caption_center(width, height)
        hl = _ass_bgr(style.highlight)
        white = _ass_bgr(_WHITE)
        for g, (gs, ge) in zip(groups, _group_windows(groups, speech_end)):
            text = " ".join(_ass_escape(x.text) for x in g)
            cfs, _ = fit_text(text, _ASS_AR, cfs0, width * 0.86 - cfs0, 1, min_scale=0.5)
            tw = _ass_text_width(text, _ASS_AR, cfs)
            px, py = cfs * 0.45, cfs * 0.25
            bw, bh = tw + 2 * px, cfs + 2 * py
            ev.append(_ass_panel(1, gs, ge, width / 2 - bw / 2, cy - bh / 2, bw, bh, cfs * 0.28, _BLACK, alpha=0x58))
            ob = max(2, int(cfs * 0.06))
            for wi, w in enumerate(g):
                ws = gs if wi == 0 else w.start
                we = g[wi + 1].start if wi + 1 < len(g) else ge
                if we - ws < 0.02:
                    continue
                parts = []
                for k, x in enumerate(g):
                    t = _ass_escape(x.text)
                    if k == wi:
                        parts.append(f"{{\\1c{hl}\\3c&H000000&\\bord{ob * 2}}}{t}{{\\1c{white}\\bord{ob}}}")
                    else:
                        parts.append(t)
                ev.append(
                    f"Dialogue: 2,{_ass_time(ws)},{_ass_time(we)},Text,,0,0,0,,"
                    f"{{\\an5\\pos({width // 2},{cy})\\fn{_ASS_AR[0]}\\b1\\fs{cfs}\\1c{white}\\3c&H000000&"
                    f"\\bord{ob}\\shad0}}{' '.join(parts)}"
                )
    if end_card_start is not None:
        name, cta, small = end_card_lines
        lay = end_layout or end_card_layout(width, height, name=name, cta=cta, small=small, logo_path=None)
        es, ee = end_card_start + 0.12, total + 30
        shadow = "\\4c&H000000&\\4a&H90&\\shad2" if on == _WHITE else ""
        if lay.name is not None:
            ev.append(_text_event(3, es, ee, lay.name, on, f"\\fad(200,0){shadow}"))
        if lay.cta is not None and lay.cta.box is not None:
            bx, by, bw, bh = lay.cta.box
            cs = end_card_start + 0.3
            mv = (int(height * 0.015), 260)
            ev.append(_ass_panel(2, cs, ee, bx + 2, by + 5, bw, bh, bh * 0.22, _BLACK, alpha=0xA8,
                                 fade=(160, 0), move=mv, blur=6))
            ev.append(_ass_panel(3, cs, ee, bx, by, bw, bh, bh * 0.22, style.cta_fill, fade=(160, 0), move=mv))
            ev.append(_text_event(4, cs, ee, lay.cta, style.cta_text,
                                  f"\\fad(160,0)\\move({lay.cta.cx},{lay.cta.top + mv[0]},{lay.cta.cx},{lay.cta.top},0,{mv[1]})"))
        if lay.small is not None:
            ev.append(_text_event(3, es, ee, lay.small, on, "\\fad(240,0)\\1a&H18&"))
    # Encoding -1 makes libass detect each line's base direction (Unicode bidi), so Arabic word order
    # stays right-to-left even when colour tags split a line into several runs.
    lines = [ln[:-2] + ",-1" if ln.startswith("Style:") and ln.endswith(",1") else ln for ln in lines]
    return "\n".join(lines + ev) + "\n"


def render_end_card_background(
    *,
    width: int,
    height: int,
    style: ReelStyle,
    logo_path: Path | None,
    dest: Path,
    layout: EndCardLayout | None = None,
) -> Path:
    """Brand gradient + logo on a white tile (text is drawn by libass on top, at the same layout)."""
    from PIL import Image, ImageDraw, ImageFilter

    style = finalize_style(style)
    if layout is None:
        layout = end_card_layout(width, height, name="", cta="", small="", logo_path=logo_path)
    top = style.primary
    bottom = style.end_bottom
    img = Image.new("RGB", (width, height), top)
    draw = ImageDraw.Draw(img)
    for y in range(height):
        f = y / max(1, height - 1)
        draw.line([(0, y), (width, y)], fill=tuple(int(top[i] * (1 - f) + bottom[i] * f) for i in range(3)))
    # Soft accent glow behind the logo tile (kept subtle on light brand colours).
    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    r = int(min(width, height) * 0.36)
    if layout.logo_tile is not None:
        tx, ty, tw, th = layout.logo_tile
        cx, cy = tx + tw // 2, ty + th // 2
    else:
        cx, cy = width // 2, int(height * 0.36)
    gd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*style.accent, 70 if style.on_primary == _WHITE else 20))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=max(8, r // 3)))
    img = Image.alpha_composite(img.convert("RGBA"), glow)
    if layout.logo_tile is not None and logo_path is not None and Path(logo_path).is_file():
        from video.animated.branding import load_scaled_logo

        try:
            tx, ty, tw, th = layout.logo_tile
            pad = layout.logo_pad
            logo = load_scaled_logo(Path(logo_path), tw - 2 * pad, th - 2 * pad)
            tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
            ImageDraw.Draw(tile).rounded_rectangle([0, 0, tw - 1, th - 1], radius=pad, fill=(255, 255, 255, 248))
            img.alpha_composite(tile, (tx, ty))
            img.alpha_composite(logo, (tx + (tw - logo.width) // 2, ty + (th - logo.height) // 2))
        except Exception as exc:  # noqa: BLE001
            logger.info("End-card logo skipped: %s", exc)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(dest, format="PNG")
    return dest


def logo_badge_width(width: int) -> int:
    return max(110, int(round(width * 0.22)))


def render_logo_badge(logo_path: Path, *, width: int, height: int, dest: Path) -> tuple[Path, int] | None:
    """Corner logo on a soft white rounded badge, so any logo (dark, light, thin) reads on any shot.

    Returns (png, badge_height) or None when the logo can't be loaded.
    """
    from PIL import Image, ImageDraw, ImageFilter

    from video.animated.branding import load_scaled_logo

    try:
        bw = logo_badge_width(width)
        pad = max(6, int(bw * 0.07))
        logo = load_scaled_logo(Path(logo_path), bw - pad * 2, int(height * 0.05))
        tile_w, tile_h = logo.width + pad * 2, logo.height + pad * 2
        shadow = max(3, pad // 2)
        img = Image.new("RGBA", (tile_w + shadow * 2, tile_h + shadow * 2), (0, 0, 0, 0))
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle(
            [shadow, shadow + 1, shadow + tile_w, shadow + tile_h + 1], radius=pad, fill=(0, 0, 0, 70)
        )
        img = Image.alpha_composite(img, sh.filter(ImageFilter.GaussianBlur(radius=shadow * 0.6)))
        ImageDraw.Draw(img).rounded_rectangle(
            [shadow, shadow, shadow + tile_w - 1, shadow + tile_h - 1], radius=pad, fill=(255, 255, 255, 240)
        )
        img.alpha_composite(logo, (shadow + pad, shadow + pad))
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, format="PNG")
        return dest, img.height
    except Exception as exc:  # noqa: BLE001
        logger.info("Logo badge skipped: %s", exc)
        return None


# --------------------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------------------


@dataclass
class ReelInputs:
    presenter_chunks: list[tuple[Path, float, float]]  # (clip, global_start, global_end)
    broll_clips: dict[int, Path]
    shots: list[Shot]
    voiceover: Path
    voice_seconds: float
    words: list[Word]
    language: str
    aspect_ratio: str
    style: ReelStyle = field(default_factory=ReelStyle)
    headline: str = ""
    broll_labels: dict[int, str] = field(default_factory=dict)
    company_name: str = ""
    cta: str = ""
    website: str = ""
    logo_path: Path | None = None
    music_path: Path | None = None
    music_volume: float = 0.2
    duck_music: bool = True
    captions: bool = True
    end_card_seconds: float = 1.8
    # Burned-in caption language ("en" | "ar" | "none"). None follows the narration language. Captions
    # are only burned in when the word texts are in that language (no machine translation here).
    subtitle_language: str | None = None


# Loudness targets: social platforms normalise to about -14 LUFS; the music bed sits ~18 dB under the
# voice before ducking.
VOICE_LUFS = -16.0
MASTER_LUFS = -14.0
MUSIC_UNDER_VOICE_DB = 18.0
_LUFS_CACHE: dict[tuple[str, float], float] = {}


def measure_lufs(path: Path) -> float | None:
    """Integrated loudness (EBU R128) of a media file's audio, or None when it can't be measured."""
    from video.composer import ffmpeg_bin

    try:
        key = (str(Path(path).resolve()), Path(path).stat().st_mtime)
    except OSError:
        return None
    if key in _LUFS_CACHE:
        return _LUFS_CACHE[key]
    try:
        proc = subprocess.run(
            [ffmpeg_bin(), "-hide_banner", "-nostats", "-i", str(path), "-vn", "-af", "ebur128", "-f", "null", "-"],
            capture_output=True, text=True, timeout=60, check=False,
        )
        found = re.findall(r"I:\s+(-?[\d.]+|-inf)\s+LUFS", proc.stderr or "")
        val = float(found[-1]) if found and found[-1] != "-inf" else None
    except Exception:  # noqa: BLE001
        val = None
    if val is not None and val > -70:
        _LUFS_CACHE[key] = val
        return val
    return None


def _probe_size(path: Path) -> tuple[int, int] | None:
    from video.composer import ffprobe_bin

    try:
        proc = subprocess.run(
            [ffprobe_bin(), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
             "-of", "csv=p=0:s=x", str(path)],
            capture_output=True, text=True, timeout=30, check=False,
        )
        w, h = (int(x) for x in (proc.stdout or "").strip().splitlines()[0].split("x")[:2])
        return (w, h) if w > 0 and h > 0 else None
    except Exception:  # noqa: BLE001
        return None


# A presenter source is "low-res" when the tightest framing would magnify its pixels past this.
LOWRES_ZOOM_CAP = 1.3


def presenter_zoom_cap(src_size: tuple[int, int] | None, w: int, h: int) -> float | None:
    """Maximum camera zoom for a presenter source, or None when it is sharp enough for any framing.

    Avatar renders are ~768 px wide; pushing in 1.5x on those upscales the face and looks soft.
    """
    zmax = max(v[1] for k, v in FRAMINGS.items() if k != "broll")
    if src_size is None:
        return LOWRES_ZOOM_CAP
    cover = max(w / max(1, src_size[0]), h / max(1, src_size[1]))
    return LOWRES_ZOOM_CAP if cover * zmax > LOWRES_ZOOM_CAP + 1e-6 else None


def _cam(framing: str, dur: float, w: int, h: int, max_zoom: float | None = None) -> str:
    """Virtual camera: cover-scale once (Lanczos), then a sub-pixel smooth push/drift.

    The window is applied with `perspective` (float corner coordinates, bilinear sampling), so slow
    pushes move continuously instead of stepping a whole pixel every few frames like an integer
    scale+crop does.
    """
    z0, z1, ax0, ax1, ay = FRAMINGS.get(framing, FRAMINGS["wide"])
    zmax = max(v[1] for k, v in FRAMINGS.items() if k != "broll")
    if max_zoom is not None and framing != "broll" and max_zoom < zmax:
        k = (max_zoom - 1.0) / (zmax - 1.0)
        z0, z1 = 1.0 + (z0 - 1.0) * k, 1.0 + (z1 - 1.0) * k
    base = f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}"
    if abs(z0 - 1.0) < 1e-4 and abs(z1 - 1.0) < 1e-4:
        return base
    frames = max(1, int(round(max(0.1, dur) * FPS)))
    p = f"(in/{frames})"
    z = f"({z0:.4f}+{z1 - z0:.5f}*{p})"
    ax = f"({ax0}+{ax1 - ax0:.4f}*{p})"
    x0 = f"(W-W/{z})*{ax}"
    y0 = f"(H-H/{z})*{ay}"
    x1 = f"{x0}+W/{z}"
    y1 = f"{y0}+H/{z}"
    return (
        f"{base},perspective=x0='{x0}':y0='{y0}':x1='{x1}':y1='{y0}':x2='{x0}':y2='{y1}':x3='{x1}':y3='{y1}'"
        ":interpolation=linear:sense=source:eval=frame"
    )


def _fill_broll_gaps(shots: Sequence[Shot], available: dict[int, Path], chunks: Sequence[tuple[Any, float, float]]) -> list[Shot]:
    """Replace B-roll shots whose clip failed with presenter shots (split at chunk seams)."""
    out: list[Shot] = []
    for s in shots:
        if s.kind == "broll" and s.broll in available:
            out.append(s)
            continue
        if s.kind == "broll":
            s = Shot("presenter", s.start, s.end, "close")
        pieces = [s]
        for _, cs, ce in chunks:
            nxt: list[Shot] = []
            for p in pieces:
                if p.start < cs < p.end:
                    nxt.append(Shot("presenter", p.start, cs, p.framing))
                    nxt.append(Shot("presenter", cs, p.end, "medium" if p.framing == "close" else "close"))
                else:
                    nxt.append(p)
            pieces = nxt
        out.extend(pieces)
    return out


def music_filter(
    src: str, *, total: float, music_seconds: float | None, gain_db: float, out: str
) -> list[str]:
    """Music bed: crossfade-looped when shorter than the reel, levelled, faded in and out."""
    chain: list[str] = []
    if music_seconds and music_seconds + 0.05 < total:
        xf = max(0.2, min(1.5, music_seconds * 0.2))
        n = min(30, max(2, int(math.ceil((total - xf) / max(0.3, music_seconds - xf))) + 1))
        chain.append(f"[{src}]aresample=48000,asplit={n}" + "".join(f"[ml{i}]" for i in range(n)))
        cur = "ml0"
        for i in range(1, n):
            chain.append(f"[{cur}][ml{i}]acrossfade=d={xf:.2f}:c1=qsin:c2=qsin[mx{i}]")
            cur = f"mx{i}"
        head = f"[{cur}]"
    else:
        head = f"[{src}]aresample=48000,"
    fade_out = min(1.5, max(0.4, total * 0.12))
    chain.append(
        f"{head}volume={gain_db:.2f}dB,afade=t=in:st=0:d=0.5,"
        f"afade=t=out:st={max(0.0, total - fade_out):.3f}:d={fade_out:.2f},atrim=duration={total:.3f}[{out}]"
    )
    return chain

def audio_graph(
    vo: str,
    music: str | None,
    *,
    total: float,
    voice_lufs: float | None,
    music_lufs: float | None,
    music_seconds: float | None,
    music_volume: float,
    duck: bool,
    master_gain_db: float | None,
) -> list[str]:
    """Voice levelled + gently compressed, music ~18 dB under it (looped, ducked), then mastered.

    With ``master_gain_db`` (measured by a fast audio-only pre-pass) the master is a static gain plus a
    -2 dBFS peak limiter, which lands on -14 LUFS without pumping. Without it, single-pass loudnorm
    (I=-14, TP=-1.5, LRA=11) is the fallback.
    """
    v_gain = 0.0 if voice_lufs is None else max(-12.0, min(20.0, VOICE_LUFS - voice_lufs))
    fc = [
        f"[{vo}]aresample=48000,volume={v_gain:.2f}dB,"
        "acompressor=threshold=0.1:ratio=3:attack=2:release=100,"
        f"apad=whole_dur={total:.3f}[vo]"
    ]
    if music is not None:
        target = VOICE_LUFS - MUSIC_UNDER_VOICE_DB + 20.0 * math.log10(max(0.01, music_volume) / 0.2)
        # Unmeasurable music: assume the quiet bundled level rather than blasting it.
        m_gain = max(-30.0, min(30.0, target - (music_lufs if music_lufs is not None else -26.0)))
        fc += music_filter(music, total=total, music_seconds=music_seconds, gain_db=m_gain, out="mus")
        if duck:
            fc.append("[vo]asplit=2[vosc][vomix]")
            fc.append("[mus][vosc]sidechaincompress=threshold=0.03:ratio=6:attack=20:release=300[duck]")
            fc.append("[vomix][duck]amix=inputs=2:duration=first:normalize=0[amix]")
        else:
            fc.append("[vo][mus]amix=inputs=2:duration=first:normalize=0[amix]")
    else:
        fc.append("[vo]anull[amix]")
    if master_gain_db is None:
        master = f"loudnorm=I={MASTER_LUFS:g}:TP=-1.5:LRA=11,aresample=48000"
    else:
        master = f"volume={master_gain_db:.2f}dB,alimiter=limit=0.79:attack=2:release=60:level=false:asc=1"
    fc.append(f"[amix]{master},atrim=duration={total:.3f}[aout]")
    return fc


def measure_mix_gain(
    ffmpeg_exe: str,
    voiceover: Path,
    music: Path | None,
    *,
    total: float,
    voice_lufs: float | None,
    music_lufs: float | None,
    music_seconds: float | None,
    music_volume: float,
    duck: bool,
) -> float | None:
    """Fast audio-only pre-pass: the static gain that brings the final mix to MASTER_LUFS."""
    base = [ffmpeg_exe, "-hide_banner", "-nostats", "-i", str(voiceover)]
    if music is not None:
        base += ["-i", str(music)]

    def measure(gain: float | None) -> float | None:
        graph = audio_graph(
            "0:a", "1:a" if music is not None else None, total=total, voice_lufs=voice_lufs, music_lufs=music_lufs,
            music_seconds=music_seconds, music_volume=music_volume, duck=duck, master_gain_db=gain if gain is not None else 0.0,
        )
        if gain is None:  # unlimited mix
            graph[-1] = f"[amix]atrim=duration={total:.3f},ebur128[aout]"
        else:
            graph[-1] = graph[-1].replace("[aout]", "[alim]") + ";[alim]ebur128[aout]"
        try:
            proc = subprocess.run(
                [*base, "-filter_complex", ";".join(graph), "-map", "[aout]", "-f", "null", "-"],
                capture_output=True, text=True, timeout=120, check=False,
            )
            found = re.findall(r"I:\s+(-?[\d.]+)\s+LUFS", proc.stderr or "")
            if proc.returncode != 0 or not found:
                return None
            val = float(found[-1])
        except Exception:  # noqa: BLE001
            return None
        return val if val > -60 else None

    first = measure(None)
    if first is None:
        return None
    gain = max(-20.0, min(24.0, MASTER_LUFS - first))
    # The limiter shaves loudness off the peaks: measure once more through it and correct.
    for _ in range(2):
        limited = measure(gain)
        if limited is None or abs(MASTER_LUFS - limited) < 0.25:
            break
        # Pushing harder into the limiter yields less than 1 dB per dB: overshoot the correction a bit.
        gain = max(-20.0, min(24.0, gain + (MASTER_LUFS - limited) * 1.3))
    return round(gain, 2)


def build_reel_command(
    ffmpeg_exe: str,
    inp: ReelInputs,
    *,
    output: Path,
    caption_list: tuple[Path, int] | None,
    ass_path: Path | None,
    end_card_png: Path | None,
    threads: int = 2,
    preset: str = "veryfast",
    voice_lufs: float | None = None,
    music_lufs: float | None = None,
    music_seconds: float | None = None,
    source_sizes: dict[int, tuple[int, int] | None] | None = None,
    master_gain_db: float | None = None,
) -> tuple[list[str], float]:
    from video.composer import ASPECT_DIMENSIONS, _escape_filter_path

    w, h = ASPECT_DIMENSIONS[inp.aspect_ratio]
    shots = _fill_broll_gaps(inp.shots, inp.broll_clips, inp.presenter_chunks)
    speech_end = max(s.end for s in shots)
    end_len = inp.end_card_seconds if end_card_png is not None else 0.0
    total = speech_end + end_len
    style = finalize_style(inp.style)

    cmd: list[str] = [ffmpeg_exe, "-y"]
    idx = 0
    chunk_idx: list[int] = []
    for clip, _, _ in inp.presenter_chunks:
        cmd += ["-i", str(clip)]
        chunk_idx.append(idx)
        idx += 1
    broll_idx: dict[int, int] = {}
    for k in sorted(inp.broll_clips):
        cmd += ["-i", str(inp.broll_clips[k])]
        broll_idx[k] = idx
        idx += 1
    vo_i = idx
    cmd += ["-i", str(inp.voiceover)]
    idx += 1
    music_i = None
    vol = max(0.0, min(1.0, float(inp.music_volume)))
    if inp.music_path is not None and vol > 0.001:
        cmd += ["-i", str(inp.music_path)]
        music_i = idx
        idx += 1
    logo_i = None
    if inp.logo_path is not None and Path(inp.logo_path).is_file():
        cmd += ["-i", str(inp.logo_path)]
        logo_i = idx
        idx += 1
    end_i = None
    if end_card_png is not None:
        cmd += ["-loop", "1", "-framerate", str(FPS), "-t", f"{end_len + 0.5:.2f}", "-i", str(end_card_png)]
        end_i = idx
        idx += 1
    cap_i = None
    if caption_list is not None:
        cmd += ["-f", "concat", "-safe", "0", "-i", str(caption_list[0])]
        cap_i = idx
        idx += 1

    fc: list[str] = []
    # Which chunk serves each presenter shot, and how many times each input is used.
    uses: dict[int, list[str]] = {}
    seg_labels: list[str] = []
    plan: list[tuple[str, int, float, float, Shot, float | None]] = []
    for si, s in enumerate(shots):
        if s.kind == "broll":
            src = broll_idx[s.broll]
            plan.append(("b", src, 0.35, 0.35 + s.duration, s, None))
        else:
            mid = (s.start + s.end) / 2.0
            ci = 0
            for k, (_, cs, ce) in enumerate(inp.presenter_chunks):
                if cs - 1e-6 <= mid <= ce + 1e-6:
                    ci = k
                    break
            off = inp.presenter_chunks[ci][1]
            size = (source_sizes or {}).get(ci)
            cap = presenter_zoom_cap(size, w, h)
            plan.append(("p", chunk_idx[ci], max(0.0, s.start - off), max(0.0, s.end - off), s, cap))
        uses.setdefault(plan[-1][1], []).append(f"u{si}")
    for src, labels in uses.items():
        if len(labels) == 1:
            fc.append(f"[{src}:v]null[{labels[0]}]")
        else:
            fc.append(f"[{src}:v]split={len(labels)}{''.join(f'[{x}]' for x in labels)}")
    for si, (kind, _src, a, b, s, cap) in enumerate(plan):
        pad = ",tpad=stop_mode=clone:stop_duration=4" if kind == "b" else ",tpad=stop_mode=clone:stop_duration=1"
        fc.append(
            f"[u{si}]fps={FPS}{pad},trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS,"
            f"{_cam(s.framing, s.duration, w, h, cap)},setsar=1,format=yuv420p[s{si}]"
        )
        seg_labels.append(f"[s{si}]")
    if end_i is not None:
        # Static: the libass text is laid out against this exact background, so it must not move.
        fc.append(
            f"[{end_i}:v]trim=duration={end_len:.3f},setpts=PTS-STARTPTS,scale={w}:{h},"
            f"fade=t=in:st=0:d=0.22:color=0x{''.join(f'{c:02X}' for c in style.primary)},"
            "setsar=1,format=yuv420p[send]"
        )
        seg_labels.append("[send]")
    fc.append(f"{''.join(seg_labels)}concat=n={len(seg_labels)}:v=1:a=0[vcut]")
    cur = "vcut"
    if logo_i is not None:
        lw = logo_badge_width(w)
        fc.append(f"[{logo_i}:v]scale='min(iw,{lw})':-1,format=rgba[vlogo]")
        fc.append(f"[{cur}][vlogo]overlay=W-w-{int(w * 0.035)}:{int(h * 0.03)}:enable='lt(t,{speech_end:.3f})'[vl]")
        cur = "vl"
    if cap_i is not None and caption_list is not None:
        fc.append(f"[{cap_i}:v]format=rgba[vcap]")
        fc.append(f"[{cur}][vcap]overlay=0:{caption_list[1]}:eof_action=pass:enable='lt(t,{speech_end:.3f})'[vc]")
        cur = "vc"
    if ass_path is not None:
        fc.append(f"[{cur}]ass='{_escape_filter_path(ass_path)}'[vass]")
        cur = "vass"
    fc.append(f"[{cur}]trim=duration={total:.3f},setpts=PTS-STARTPTS[vout]")

    fc += audio_graph(
        f"{vo_i}:a",
        f"{music_i}:a" if music_i is not None else None,
        total=total,
        voice_lufs=voice_lufs,
        music_lufs=music_lufs,
        music_seconds=music_seconds,
        music_volume=vol,
        duck=inp.duck_music,
        master_gain_db=master_gain_db,
    )

    cmd += [
        "-filter_complex", ";".join(fc),
        "-map", "[vout]", "-map", "[aout]",
        "-t", f"{total:.3f}",
        "-c:v", "libx264", "-preset", preset, "-crf", "20", "-threads", str(threads),
        "-pix_fmt", "yuv420p", "-r", str(FPS),
        "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
        "-movflags", "+faststart",
        str(output),
    ]
    return cmd, total


def caption_plan(inp: ReelInputs) -> tuple[bool, bool]:
    """(burn English Pillow captions, burn Arabic libass captions) for these inputs.

    Captions follow ``subtitle_language`` (default: the narration language) and are only burned in
    when the word texts really are in that language.
    """
    if not inp.captions or not inp.words:
        return False, False
    words_ar = _is_arabic(" ".join(w.text for w in inp.words[:8]))
    lang = (inp.subtitle_language or "").strip().lower()
    if not lang:
        lang = "ar" if (inp.language == "ar" or words_ar) else "en"
    if lang in ("none", "off", "false"):
        return False, False
    if lang == "ar":
        return False, words_ar
    if lang == "en":
        return not words_ar, False
    return False, False


def render_reel(inp: ReelInputs, *, work_dir: Path, output: Path) -> Path:
    """Render the final reel in one FFmpeg pass and validate it with ffprobe."""
    from video.composer import (
        ASPECT_DIMENSIONS,
        ComposerError,
        _ffmpeg_preset,
        _ffmpeg_threads,
        _ffmpeg_timeout_seconds,
        _get_semaphore,
        check_ffmpeg_available,
        probe_media_file,
    )

    if inp.aspect_ratio not in ASPECT_DIMENSIONS:
        raise ComposerError(f"Unsupported aspect ratio: {inp.aspect_ratio}")
    w, h = ASPECT_DIMENSIONS[inp.aspect_ratio]
    ff, _ = check_ffmpeg_available()
    work_dir.mkdir(parents=True, exist_ok=True)
    inp = replace(inp, style=finalize_style(inp.style))
    speech_end = max(s.end for s in inp.shots)
    burn_en, burn_ar = caption_plan(inp)

    # Probing/measuring is I/O bound: overlap it with the Pillow work below.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as pool:
        voice_f = pool.submit(measure_lufs, inp.voiceover)
        music_f = pool.submit(measure_lufs, inp.music_path) if inp.music_path is not None else None
        music_d = pool.submit(media_duration, inp.music_path) if inp.music_path is not None else None
        sizes_f = {k: pool.submit(_probe_size, c[0]) for k, c in enumerate(inp.presenter_chunks)}

        caption_list = None
        if burn_en:
            caption_list = render_caption_frames(
                inp.words, width=w, height=h, total=speech_end, style=inp.style, out_dir=work_dir / "captions"
            )

        end_png = None
        end_layout = None
        if inp.end_card_seconds > 0.4:
            end_layout = end_card_layout(
                w, h, name=inp.company_name, cta=inp.cta, small=inp.website, logo_path=inp.logo_path
            )
            end_png = render_end_card_background(
                width=w, height=h, style=inp.style, logo_path=inp.logo_path, dest=work_dir / "end_card.png",
                layout=end_layout,
            )

        logo_h = 0
        if inp.logo_path is not None and Path(inp.logo_path).is_file():
            badge = render_logo_badge(Path(inp.logo_path), width=w, height=h, dest=work_dir / "logo_badge.png")
            if badge is not None:
                inp = replace(inp, logo_path=badge[0])
                logo_h = badge[1]
            else:
                logo_h = int(round(w * 0.22 * 0.45))
        top_offset = int(h * 0.03) + logo_h + int(h * 0.025)
        labels = [
            (s.start, s.end, inp.broll_labels.get(s.broll, ""))
            for s in inp.shots
            if s.kind == "broll" and s.broll in inp.broll_clips
        ]
        first_cut = next((s.end for s in inp.shots), speech_end)
        ass = build_overlay_ass(
            width=w,
            height=h,
            style=inp.style,
            headline=inp.headline,
            headline_end=min(max(first_cut, 1.6), 3.0, speech_end),
            broll_labels=labels,
            end_card_start=speech_end if end_png is not None else None,
            end_card_lines=(inp.company_name, inp.cta, inp.website),
            arabic_words=inp.words if burn_ar else None,
            total=speech_end + (inp.end_card_seconds if end_png is not None else 0.0),
            top_offset=top_offset,
            end_layout=end_layout,
        )
        ass_path = work_dir / "overlay.ass"
        ass_path.write_text(ass, encoding="utf-8")
        voice_lufs = voice_f.result()
        music_lufs = music_f.result() if music_f is not None else None
        music_seconds = music_d.result() if music_d is not None else None
        source_sizes = {k: f.result() for k, f in sizes_f.items()}

    total_len = speech_end + (inp.end_card_seconds if end_png is not None else 0.0)
    vol = max(0.0, min(1.0, float(inp.music_volume)))
    master_gain = measure_mix_gain(
        ff, inp.voiceover, inp.music_path if vol > 0.001 else None, total=total_len, voice_lufs=voice_lufs,
        music_lufs=music_lufs, music_seconds=music_seconds, music_volume=vol, duck=inp.duck_music,
    )

    tmp = output.with_name(f"{output.stem}.reel.tmp{output.suffix}")
    if tmp.exists():
        tmp.unlink()
    cmd, total = build_reel_command(
        ff,
        inp,
        output=tmp,
        caption_list=caption_list,
        ass_path=ass_path,
        end_card_png=end_png,
        threads=max(2, _ffmpeg_threads()),
        preset=_ffmpeg_preset(),
        voice_lufs=voice_lufs,
        music_lufs=music_lufs,
        music_seconds=music_seconds,
        source_sizes=source_sizes,
        master_gain_db=master_gain,
    )
    sem = _get_semaphore()
    if not sem.acquire(timeout=_ffmpeg_timeout_seconds()):
        raise ComposerError("FFmpeg worker slot busy; timed out waiting for the reel render.")
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=_ffmpeg_timeout_seconds(), check=False)
    finally:
        sem.release()
    if res.returncode != 0:
        err = (res.stderr or b"").decode("utf-8", errors="replace")[-900:]
        raise ComposerError(f"Reel render failed ({res.returncode}): {err}")
    probe_media_file(tmp, expect_audio=True)
    tmp.replace(output)
    logger.info("Rendered presenter reel %s (%.1fs, %d shots)", output.name, total, len(inp.shots))
    return output
