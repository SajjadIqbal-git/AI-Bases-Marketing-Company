"""Speech timing and viseme (mouth-shape) timelines for the 3D character.

Pipeline (all local and free):

1. ``word_timings``: word-level timestamps for the narration. faster-whisper (already used for captions)
   transcribes the voiceover with ``word_timestamps=True``; the recognised words are then matched back to
   the known script so captions show the script's exact words with the audio's real timing. Without
   whisper, words are spread over the voiced regions of the audio.
2. ``viseme_tokens``: letters -> mouth shapes (English digraph-aware rules; Arabic letter classes).
3. ``build_viseme_track``: per-frame weights over the mouth shapes, modulated by the audio loudness so the
   mouth closes in pauses and opens wider on stressed syllables, then smoothed like real articulation
   (fast closure for M/B/P, slightly softer opening).
"""

from __future__ import annotations

import difflib
import logging
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger("postroom.video.visemes")

VISEME_NAMES: tuple[str, ...] = ("ah", "ee", "oh", "oo", "fv", "ss")
REST = "rest"
SAMPLE_RATE = 16000
_ARABIC_RE = re.compile(r"[؀-ۿ]")
_WORD_RE = re.compile(r"[\w؀-ۿ'’%$]+", re.UNICODE)


@dataclass(frozen=True)
class TimedWord:
    text: str  # display form, taken from the script (keeps punctuation that follows the word)
    start: float
    end: float

    @property
    def norm(self) -> str:
        return normalise_word(self.text)


def normalise_word(w: str) -> str:
    return re.sub(r"[^\w؀-ۿ%$]", "", (w or "").lower())


# ------------------------------------------------------------------------------------------ audio


def load_audio_mono(path: Path, ffmpeg_exe: str | None = None) -> np.ndarray:
    """Decode any audio file to 16 kHz mono float32 in -1..1 (via ffmpeg)."""
    if ffmpeg_exe is None:
        from video.composer import ffmpeg_bin

        ffmpeg_exe = ffmpeg_bin()
    proc = subprocess.run(
        [ffmpeg_exe, "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"],
        capture_output=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"could not decode audio: {proc.stderr[-200:]!r}")
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def loudness_envelope(samples: np.ndarray, fps: int, n_frames: int | None = None) -> np.ndarray:
    """Per-video-frame loudness in 0..1 (RMS, normalised to the 95th percentile of voiced frames)."""
    hop = SAMPLE_RATE / float(fps)
    total = int(np.ceil(len(samples) / hop)) if n_frames is None else n_frames
    env = np.zeros(total, dtype=np.float32)
    win = int(hop * 1.5)
    for i in range(total):
        c = int(i * hop + hop / 2)
        seg = samples[max(0, c - win // 2) : c + win // 2]
        env[i] = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0
    voiced = env[env > 0.004]
    ref = float(np.percentile(voiced, 95)) if voiced.size else 1.0
    return np.clip(env / max(ref, 1e-4), 0.0, 1.0)


# ------------------------------------------------------------------------------------------ word timing


def _whisper_words(audio_path: Path, language: str) -> list[tuple[str, float, float]]:
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    # Shares the reel editor's per-process model cache and FFmpeg decoder (faster-whisper's own PyAV decoder
    # breaks on newer PyAV: "open() got an unexpected keyword argument 'metadata_errors'").
    from video import reel as _reel

    size = os.getenv("CHARACTER_WHISPER_MODEL", "").strip() or os.getenv("WHISPER_MODEL_SIZE", "tiny").strip() or "tiny"
    with _reel._WHISPER_LOCK:
        model = _reel._WHISPER_MODELS.get(size)
        if model is None:
            model = WhisperModel(size, device="cpu", compute_type="int8")
            _reel._WHISPER_MODELS[size] = model
    audio = _reel._decode_audio_16k(Path(audio_path))
    segments, _info = model.transcribe(
        audio, language=language if language in ("en", "ar") else None, word_timestamps=True, beam_size=1
    )
    out: list[tuple[str, float, float]] = []
    for seg in segments:
        for w in seg.words or []:
            out.append((w.word.strip(), float(w.start), float(w.end)))
    return out


def _voiced_spans(env: np.ndarray, fps: int, thresh: float = 0.08, min_gap: float = 0.18) -> list[tuple[float, float]]:
    voiced = env > thresh
    spans: list[tuple[float, float]] = []
    start = None
    for i, v in enumerate(voiced):
        if v and start is None:
            start = i
        elif not v and start is not None:
            spans.append((start / fps, i / fps))
            start = None
    if start is not None:
        spans.append((start / fps, len(voiced) / fps))
    merged: list[tuple[float, float]] = []
    for s, e in spans:
        if merged and s - merged[-1][1] < min_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def spread_words_over_speech(script_words: list[str], env: np.ndarray, fps: int) -> list[TimedWord]:
    """Fallback timing: distribute script words across the voiced audio, proportionally to their length."""
    spans = _voiced_spans(env, fps) or [(0.0, len(env) / fps)]
    total_voiced = sum(e - s for s, e in spans)
    weights = [max(2, len(normalise_word(w))) + 1.5 for w in script_words]
    wsum = float(sum(weights)) or 1.0
    out: list[TimedWord] = []
    cursor_span, t = 0, spans[0][0]
    for w, wt in zip(script_words, weights):
        dur = total_voiced * wt / wsum
        s0, e0 = spans[cursor_span]
        if t >= e0 - 1e-3 and cursor_span + 1 < len(spans):
            cursor_span += 1
            s0, e0 = spans[cursor_span]
            t = s0
        end = min(e0, t + dur) if cursor_span + 1 < len(spans) else t + dur
        out.append(TimedWord(w, round(t, 3), round(max(end, t + 0.06), 3)))
        t = end
    return out


def align_script_to_words(script_words: list[str], heard: list[tuple[str, float, float]], total: float) -> list[TimedWord]:
    """Give every script word a time, using whisper's matching words and interpolating the rest."""
    a = [normalise_word(w) for w in script_words]
    b = [normalise_word(w) for w, _, _ in heard]
    times: list[tuple[float, float] | None] = [None] * len(script_words)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            _, s, e = heard[blk.b + k]
            times[blk.a + k] = (s, e)
    # Fuzzy pass for replaced words (numbers spoken as words, small ASR spelling differences).
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace" and (i2 - i1) > 0 and (j2 - j1) > 0:
            s = heard[j1][1]
            e = heard[j2 - 1][2]
            n = i2 - i1
            for k in range(n):
                if times[i1 + k] is None:
                    times[i1 + k] = (s + (e - s) * k / n, s + (e - s) * (k + 1) / n)
    # Interpolate any remaining gaps between known neighbours.
    i = 0
    n = len(times)
    while i < n:
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < n and times[j] is None:
            j += 1
        left = times[i - 1][1] if i > 0 and times[i - 1] else 0.0
        right = times[j][0] if j < n and times[j] else total
        span = max(0.05, right - left)
        cnt = j - i
        for k in range(cnt):
            times[i + k] = (left + span * k / cnt, left + span * (k + 1) / cnt)
        i = j
    out: list[TimedWord] = []
    prev_end = 0.0
    for w, t in zip(script_words, times):
        s, e = t if t else (prev_end, prev_end + 0.2)
        s = max(s, prev_end - 0.02)
        e = max(e, s + 0.06)
        out.append(TimedWord(w, round(s, 3), round(e, 3)))
        prev_end = e
    return out


def word_timings(audio_path: Path, script: str, *, language: str = "en", fps: int = 25) -> tuple[list[TimedWord], np.ndarray, str]:
    """Return (timed script words, per-frame loudness, method)."""
    samples = load_audio_mono(audio_path)
    env = loudness_envelope(samples, fps)
    total = len(samples) / SAMPLE_RATE
    script_words = [w for w in (script or "").split() if normalise_word(w)]
    if not script_words:
        return [], env, "none"
    if os.getenv("CHARACTER_DISABLE_WHISPER", "").strip().lower() not in ("1", "true", "yes"):
        try:
            heard = _whisper_words(audio_path, language)
            if heard:
                return align_script_to_words(script_words, heard, total), env, "whisper"
        except Exception as exc:  # noqa: BLE001 - timing still works from the audio envelope
            logger.warning("Word timestamps via faster-whisper failed, using audio envelope: %s", exc)
    return spread_words_over_speech(script_words, env, fps), env, "envelope"


# ------------------------------------------------------------------------------------------ visemes

_EN_DIGRAPHS: tuple[tuple[str, tuple[tuple[str, float], ...]], ...] = (
    ("tion", (("ss", 0.7), ("ah", 0.6), ("ss", 0.5))),
    ("th", (("ss", 0.65),)),
    ("sh", (("oo", 0.55),)),
    ("ch", (("oo", 0.55),)),
    ("ph", (("fv", 0.9),)),
    ("wh", (("oo", 0.8),)),
    ("ck", (("ss", 0.5),)),
    ("ng", (("ss", 0.45),)),
    ("ee", (("ee", 0.9),)),
    ("ea", (("ee", 0.9),)),
    ("ie", (("ee", 0.85),)),
    ("oo", (("oo", 0.95),)),
    ("ou", (("oh", 0.85), ("oo", 0.6))),
    ("ow", (("oh", 0.9), ("oo", 0.6))),
    ("oa", (("oh", 0.95),)),
    ("ai", (("ah", 0.8), ("ee", 0.6))),
    ("ay", (("ah", 0.8), ("ee", 0.6))),
    ("oy", (("oh", 0.9), ("ee", 0.6))),
    ("au", (("ah", 0.9),)),
    ("aw", (("ah", 0.9),)),
    ("ew", (("ee", 0.6), ("oo", 0.85))),
)
_EN_LETTERS: dict[str, tuple[str, float]] = {
    "a": ("ah", 1.0), "e": ("ee", 0.7), "i": ("ee", 0.75), "o": ("oh", 0.95), "u": ("ah", 0.7), "y": ("ee", 0.6),
    "m": (REST, 1.0), "b": (REST, 1.0), "p": (REST, 1.0),
    "f": ("fv", 0.9), "v": ("fv", 0.9),
    "w": ("oo", 0.85), "q": ("oo", 0.7), "r": ("oo", 0.45),
    "l": ("ss", 0.55), "t": ("ss", 0.55), "d": ("ss", 0.55), "n": ("ss", 0.5), "s": ("ss", 0.6),
    "z": ("ss", 0.6), "c": ("ss", 0.55), "k": ("ss", 0.5), "g": ("ss", 0.5), "j": ("oo", 0.5),
    "x": ("ss", 0.6), "h": ("ah", 0.35),
}
_DIGIT_WORDS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
                "7": "seven", "8": "eight", "9": "nine"}

_AR_CLASSES: dict[str, tuple[str, float]] = {}
for _ch in "اآأإى":
    _AR_CLASSES[_ch] = ("ah", 1.0)
_AR_CLASSES["و"] = ("oo", 0.9)
_AR_CLASSES["ؤ"] = ("oo", 0.8)
for _ch in "يئ":
    _AR_CLASSES[_ch] = ("ee", 0.85)
for _ch in "بم":
    _AR_CLASSES[_ch] = (REST, 1.0)
_AR_CLASSES["ف"] = ("fv", 0.9)
for _ch in "هحعخغقكء":
    _AR_CLASSES[_ch] = ("ah", 0.5)

_VOWEL_VIS = {"ah", "ee", "oh", "oo"}


def viseme_tokens(word: str) -> list[tuple[str, float, float]]:
    """(viseme, intensity, relative duration) for one word."""
    w = normalise_word(word)
    if not w:
        return []
    if _ARABIC_RE.search(w):
        toks: list[tuple[str, float, float]] = []
        for ch in w:
            vis = _AR_CLASSES.get(ch)
            if vis is None:
                if not _ARABIC_RE.match(ch):
                    continue
                vis = ("ss", 0.55)
            toks.append((vis[0], vis[1], 1.4 if vis[0] in _VOWEL_VIS else 0.9))
            if vis[0] not in _VOWEL_VIS:
                # Arabic script omits short vowels: open the mouth a little after each consonant.
                toks.append(("ah", 0.5, 0.8))
        return toks
    w = "".join(_DIGIT_WORDS.get(c, c) for c in w)
    if len(w) > 3 and w.endswith("e") and w[-2] not in "aeiouy":
        w = w[:-1]  # silent final e
    out: list[tuple[str, float, float]] = []
    i = 0
    while i < len(w):
        for dg, seq in _EN_DIGRAPHS:
            if w.startswith(dg, i):
                for vis, inten in seq:
                    out.append((vis, inten, 1.5 if vis in _VOWEL_VIS else 1.0))
                i += len(dg)
                break
        else:
            ch = w[i]
            if i > 0 and ch == w[i - 1] and ch not in "aeiou":
                i += 1  # doubled consonant is one sound
                continue
            vis = _EN_LETTERS.get(ch)
            if vis is not None:
                out.append((vis[0], vis[1], 1.5 if vis[0] in _VOWEL_VIS else (0.9 if vis[0] == REST else 1.0)))
            i += 1
    return out


@dataclass
class VisemeTrack:
    fps: int
    weights: np.ndarray  # (frames, len(VISEME_NAMES)) in 0..1, row sum <= 1 (remainder = closed mouth)

    def at(self, frame: int) -> dict[str, float]:
        if frame < 0 or frame >= len(self.weights):
            return {}
        row = self.weights[frame]
        return {VISEME_NAMES[i]: float(v) for i, v in enumerate(row) if v > 0.02}


def build_viseme_track(words: list[TimedWord], env: np.ndarray, *, fps: int, n_frames: int) -> VisemeTrack:
    target = np.zeros((n_frames, len(VISEME_NAMES)), dtype=np.float32)
    closed = np.zeros(n_frames, dtype=bool)
    idx = {v: i for i, v in enumerate(VISEME_NAMES)}
    for wd in words:
        toks = viseme_tokens(wd.text)
        if not toks:
            continue
        total_w = sum(t[2] for t in toks)
        dur = max(0.05, wd.end - wd.start)
        t = wd.start
        for vis, inten, rel in toks:
            seg = dur * rel / total_w
            f0 = int(round(t * fps))
            f1 = max(f0 + 1, int(round((t + seg) * fps)))
            for f in range(max(0, f0), min(n_frames, f1)):
                if vis == REST:
                    closed[f] = True
                    target[f] = 0.0
                elif not closed[f]:
                    target[f] = 0.0
                    target[f, idx[vis]] = inten
            t += seg
    # Loudness shapes the opening: silence closes the mouth, loud syllables open it wider.
    env_n = np.zeros(n_frames, dtype=np.float32)
    env_n[: min(n_frames, len(env))] = env[:n_frames]
    gain = np.clip(0.30 + env_n * 0.95, 0.0, 1.0)
    gain[env_n < 0.06] = 0.0
    target *= gain[:, None]
    # Discrete mouth shapes (like hand-animated lip sync): blending two photographic mouths at partial
    # strength shows a double contour, so each frame shows exactly one shape. Weak vowels use the small
    # "ss" opening instead of a faded "ah"; very quiet frames close the mouth.
    labels: list[int] = []  # -1 = closed
    ss = idx["ss"]
    for f in range(n_frames):
        v = int(np.argmax(target[f]))
        val = float(target[f, v])
        if val < 0.12:
            labels.append(-1)
        elif VISEME_NAMES[v] in _VOWEL_VIS and val < 0.38:
            labels.append(ss)
        else:
            labels.append(v)
    # Hold every shape for at least two frames (80 ms at 25 fps) so the mouth never flickers.
    for f in range(1, n_frames - 1):
        if labels[f] != labels[f - 1] and labels[f] != labels[f + 1]:
            labels[f] = labels[f - 1]
    out = np.zeros_like(target)
    for f, lab in enumerate(labels):
        if lab >= 0:
            out[f, lab] = 1.0
    return VisemeTrack(fps=fps, weights=out)


__all__ = [
    "TimedWord",
    "VISEME_NAMES",
    "VisemeTrack",
    "align_script_to_words",
    "build_viseme_track",
    "load_audio_mono",
    "loudness_envelope",
    "normalise_word",
    "spread_words_over_speech",
    "viseme_tokens",
    "word_timings",
]
