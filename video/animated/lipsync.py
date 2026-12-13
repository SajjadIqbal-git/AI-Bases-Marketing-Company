"""Amplitude-driven lip sync for the cartoon character.

The job's synthesized voiceover is decoded to mono PCM, reduced to one loudness value per video frame
(RMS over a short window, normalised to the speaker's own loud level, noise-gated, fast attack / slower
release) and mapped to five mouth shapes. A low zero-crossing rate at medium loudness (rounded vowels such as
"o"/"u") selects the round "o" mouth. Single-frame flickers are merged so the mouth reads as syllables.
"""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

MOUTH_CLOSED, MOUTH_SMALL, MOUTH_OPEN, MOUTH_WIDE, MOUTH_O = "closed", "small", "open", "wide", "o"
SAMPLE_RATE = 16000
GATE = 0.08  # envelope below this (relative to the loud level) is silence
SPEAK_THRESHOLD = 0.12


def decode_audio_mono(path: Path | str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any audio file to float32 mono in [-1, 1] at ``sr`` Hz (FFmpeg; PCM WAV fallback)."""
    p = Path(path)
    try:
        from video.composer import check_ffmpeg_available

        ff, _ = check_ffmpeg_available()
        proc = subprocess.run(
            [ff, "-v", "error", "-i", str(p), "-ac", "1", "-ar", str(sr), "-f", "s16le", "pipe:1"],
            capture_output=True, timeout=120, check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0
    except Exception:  # noqa: BLE001 - fall back to the wave module
        pass
    with wave.open(str(p), "rb") as wf:
        n_ch, width, rate = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if width != 2:
        raise ValueError("Only 16-bit PCM WAV can be decoded without FFmpeg.")
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    if rate != sr and data.size:
        idx = np.arange(0, data.size, rate / sr)
        data = np.interp(idx, np.arange(data.size), data).astype(np.float32)
    return data


def frame_features(samples: np.ndarray, sr: int, fps: int, n_frames: int, *, window: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame (normalised loudness envelope 0..1, zero-crossing rate)."""
    env = np.zeros(n_frames, dtype=np.float32)
    zcr = np.zeros(n_frames, dtype=np.float32)
    if samples.size == 0 or n_frames <= 0:
        return env, zcr
    half = max(1, int(sr * window / 2))
    for i in range(n_frames):
        c = int(i * sr / fps + sr / (2 * fps))
        seg = samples[max(0, c - half): c + half]
        if seg.size < 8:
            continue
        env[i] = float(np.sqrt(np.mean(seg * seg)))
        zcr[i] = float(np.mean(np.abs(np.diff(np.signbit(seg).astype(np.int8)))))
    return normalise_envelope(env), zcr


def normalise_envelope(raw: np.ndarray) -> np.ndarray:
    """Scale to the speaker's loud level (95th percentile of voiced frames), gate, attack/release smooth."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.size == 0 or float(raw.max()) <= 1e-6:
        return np.zeros_like(raw)
    voiced = raw[raw > raw.max() * 0.05]
    ref = float(np.percentile(voiced, 95)) if voiced.size else float(raw.max())
    x = np.clip(raw / max(ref, 1e-6), 0.0, 1.2) / 1.2
    x[x < GATE] = 0.0
    out = np.zeros_like(x)
    prev = 0.0
    for i, v in enumerate(x):
        prev = v if v >= prev else prev * 0.55 + v * 0.45  # instant attack, ~2-frame release
        out[i] = prev
    return out


def mouth_shapes(env: np.ndarray, zcr: np.ndarray | None = None) -> list[str]:
    """Map a 0..1 envelope (one value per frame) to mouth shapes; silence is always "closed"."""
    env = np.asarray(env, dtype=np.float32)
    n = env.size
    shapes: list[str] = []
    if zcr is not None and n:
        voiced = zcr[env > SPEAK_THRESHOLD]
        z_ref = float(np.median(voiced)) if voiced.size else 0.0
    else:
        z_ref = 0.0
    for i in range(n):
        v = float(env[i])
        if v < 0.1:
            s = MOUTH_CLOSED
        elif v < 0.28:
            s = MOUTH_SMALL
        elif v < 0.56:
            s = MOUTH_OPEN
        else:
            s = MOUTH_WIDE
        if zcr is not None and z_ref > 0 and 0.3 <= v <= 0.75 and float(zcr[i]) < z_ref * 0.55:
            s = MOUTH_O
        shapes.append(s)
    # merge single-frame flickers into the previous shape (keeps syllables readable at 25 fps)
    for i in range(1, n - 1):
        if shapes[i] != shapes[i - 1] and shapes[i] != shapes[i + 1] and shapes[i] != MOUTH_CLOSED:
            shapes[i] = shapes[i - 1] if shapes[i - 1] != MOUTH_CLOSED else shapes[i]
    # a long-held open shape looks frozen: alternate it with the smaller neighbour every few frames
    run = 0
    for i in range(1, n):
        run = run + 1 if shapes[i] == shapes[i - 1] and shapes[i] != MOUTH_CLOSED else 0
        if run >= 4 and run % 4 == 0:
            shapes[i] = {MOUTH_WIDE: MOUTH_OPEN, MOUTH_OPEN: MOUTH_SMALL, MOUTH_SMALL: MOUTH_OPEN, MOUTH_O: MOUTH_SMALL}[shapes[i]]
    return shapes


def speech_spans(env: np.ndarray, fps: int, *, min_gap: float = 0.28, min_len: float = 0.12) -> list[tuple[float, float]]:
    """(start, end) seconds of speaking, bridging pauses shorter than ``min_gap``."""
    on = np.asarray(env) > SPEAK_THRESHOLD
    spans: list[list[float]] = []
    i, n = 0, len(on)
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]:
                j += 1
            s, e = i / fps, j / fps
            if spans and s - spans[-1][1] < min_gap:
                spans[-1][1] = e
            else:
                spans.append([s, e])
            i = j
        else:
            i += 1
    return [(s, e) for s, e in spans if e - s >= min_len]


def emphasis_times(env: np.ndarray, fps: int, spans: list[tuple[float, float]] | None = None, *, min_spacing: float = 1.6) -> list[float]:
    """Moments for an eyebrow raise / nod: phrase starts plus the loudest local peaks, spaced out."""
    env = np.asarray(env, dtype=np.float32)
    spans = speech_spans(env, fps) if spans is None else spans
    cands = [(1.0, s + 0.05) for s, _e in spans]
    for i in range(2, len(env) - 2):
        if env[i] > 0.8 and env[i] >= env[i - 2:i + 3].max():
            cands.append((float(env[i]) * 0.9, i / fps))
    out: list[float] = []
    for _score, t in sorted(cands, key=lambda c: -c[0]):
        if all(abs(t - o) >= min_spacing for o in out):
            out.append(t)
    return sorted(out)


def analyse_voiceover(path: Path | str | None, *, fps: int, n_frames: int) -> dict:
    """Everything the renderer needs from the voiceover: envelope, mouth shapes, spans, emphasis.

    Without audio the character keeps a closed, smiling mouth (no fake talking)."""
    if path is None or not Path(path).is_file():
        env = np.zeros(n_frames, dtype=np.float32)
        return {"env": env, "mouth": [MOUTH_CLOSED] * n_frames, "spans": [], "emphasis": [], "has_audio": False}
    samples = decode_audio_mono(path)
    env, zcr = frame_features(samples, SAMPLE_RATE, fps, n_frames)
    spans = speech_spans(env, fps)
    return {"env": env, "mouth": mouth_shapes(env, zcr), "spans": spans, "emphasis": emphasis_times(env, fps, spans),
            "has_audio": True, "audio_seconds": samples.size / SAMPLE_RATE}
