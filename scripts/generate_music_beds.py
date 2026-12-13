"""Procedurally synthesise the royalty-free background music beds in this folder (numpy only).

All material is generated from scratch (additive synthesis + shaped noise), so the project owns it
outright. Every bed is exactly 60 s at 44.1 kHz stereo and loops seamlessly: note tails, echoes and
reverb taps that run past the end are wrapped circularly onto the start. Output is normalised to
-16 LUFS integrated (measured with FFmpeg's ebur128) with true peak below -1.5 dBTP.

Usage:  python scripts/generate_music_beds.py            (rewrites corporate.wav, ambient.wav, upbeat.wav)
"""

from __future__ import annotations

import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

SR = 44100
LENGTH_S = 60.0
N = int(SR * LENGTH_S)
TARGET_LUFS = -16.0
OUT_DIR = Path(__file__).resolve().parents[1] / "assets" / "music"


def midi_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12.0)


class Bus:
    """Stereo circular buffer: anything written past the end wraps to the start (seamless loop)."""

    def __init__(self) -> None:
        self.buf = np.zeros((2, N), dtype=np.float64)

    def add(self, start_s: float, mono: np.ndarray, pan: float = 0.0, gain: float = 1.0) -> None:
        start = int(round(start_s * SR)) % N
        left = np.cos((pan + 1) * np.pi / 4) * gain
        right = np.sin((pan + 1) * np.pi / 4) * gain
        pos = 0
        while pos < len(mono):
            at = (start + pos) % N
            take = min(len(mono) - pos, N - at)
            self.buf[0, at:at + take] += mono[pos:pos + take] * left
            self.buf[1, at:at + take] += mono[pos:pos + take] * right
            pos += take


def env_adsr(n: int, attack: float, release: float, sustain_n: int | None = None) -> np.ndarray:
    a = max(1, int(attack * SR))
    r = max(1, int(release * SR))
    s = max(0, (sustain_n if sustain_n is not None else n) - a)
    e = np.concatenate([np.linspace(0, 1, a, endpoint=False) ** 1.5, np.ones(s), np.linspace(1, 0, r) ** 2])
    return e


def pad_voice(freq: float, dur: float, attack: float = 0.8, release: float = 1.6, detune: float = 0.0) -> np.ndarray:
    hold_n = int(dur * SR)
    e = env_adsr(hold_n, attack, release, hold_n)
    t = np.arange(len(e)) / SR
    f = freq * (1 + detune)
    sig = np.zeros_like(t)
    for h in range(1, 9):
        sig += np.sin(2 * np.pi * f * h * t + h * 0.7) / (h ** 1.6)
    # Slow tremolo-free "breathing" of brightness: crossfade a sine-only layer.
    sig = 0.7 * sig + 0.3 * np.sin(2 * np.pi * f * t)
    return sig * e


def pluck(freq: float, decay: float = 0.45, bright: float = 0.5) -> np.ndarray:
    n = int((decay * 5) * SR)
    t = np.arange(n) / SR
    env = np.exp(-t / decay) * np.minimum(1, t / 0.004)
    sig = np.sin(2 * np.pi * freq * t) + bright * np.exp(-t / (decay * 0.4)) * np.sin(4 * np.pi * freq * t) \
        + 0.18 * bright * np.exp(-t / (decay * 0.25)) * np.sin(6 * np.pi * freq * t)
    return sig * env


def bell(freq: float, decay: float = 2.2) -> np.ndarray:
    n = int(decay * 4 * SR)
    t = np.arange(n) / SR
    env = np.exp(-t / decay) * np.minimum(1, t / 0.01)
    return (np.sin(2 * np.pi * freq * t) + 0.35 * np.exp(-t / 0.6) * np.sin(2 * np.pi * freq * 2.76 * t)) * env


def bass_note(freq: float, dur: float) -> np.ndarray:
    hold = int(dur * SR)
    e = env_adsr(hold, 0.01, 0.12, hold)
    t = np.arange(len(e)) / SR
    return (np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(4 * np.pi * freq * t)) * e


def kick() -> np.ndarray:
    n = int(0.45 * SR)
    t = np.arange(n) / SR
    f = 48 + 90 * np.exp(-t / 0.035)
    phase = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(phase) * np.exp(-t / 0.16) * np.minimum(1, t / 0.002)


_RNG = np.random.default_rng(20261211)


def hat(decay: float = 0.035) -> np.ndarray:
    n = int(decay * 6 * SR)
    noise = _RNG.standard_normal(n)
    hp = np.diff(np.diff(noise, prepend=0), prepend=0)  # crude 12 dB/oct high-pass
    t = np.arange(n) / SR
    return hp * np.exp(-t / decay) * 0.25


def clap() -> np.ndarray:
    n = int(0.3 * SR)
    noise = _RNG.standard_normal(n)
    band = np.convolve(noise, np.ones(6) / 6, mode="same") - np.convolve(noise, np.ones(40) / 40, mode="same")
    t = np.arange(n) / SR
    env = np.exp(-t / 0.07) * (1 + 0.6 * np.exp(-((t - 0.012) ** 2) / 1e-5))
    return band * env


def shaker(decay: float = 0.05) -> np.ndarray:
    n = int(decay * 5 * SR)
    noise = _RNG.standard_normal(n)
    hp = np.diff(noise, prepend=0)
    t = np.arange(n) / SR
    return hp * (t / 0.012).clip(0, 1) * np.exp(-t / decay) * 0.2


def circular_reverb(bus: np.ndarray, taps: list[tuple[float, float]], wet: float) -> np.ndarray:
    out = bus.copy()
    for i, (delay_s, g) in enumerate(taps):
        d = int(delay_s * SR)
        # Alternate taps between channels for width.
        out[0] += wet * g * np.roll(bus[i % 2], d)
        out[1] += wet * g * np.roll(bus[(i + 1) % 2], d + int(0.0071 * SR))
    return out


def smooth(x: np.ndarray, k: int) -> np.ndarray:
    """Circular moving-average low-pass per channel (keeps the loop seamless)."""
    kern = np.ones(k) / k
    out = np.empty_like(x)
    for ch in range(x.shape[0]):
        padded = np.concatenate([x[ch, -k:], x[ch], x[ch, :k]])
        out[ch] = np.convolve(padded, kern, mode="same")[k:-k]
    return out


ROOM = [(0.029, 0.5), (0.041, 0.45), (0.067, 0.4), (0.089, 0.35), (0.131, 0.3), (0.173, 0.25), (0.241, 0.2),
        (0.317, 0.16), (0.433, 0.12), (0.571, 0.09)]


def chord_tones(root: int, quality: str) -> list[int]:
    shapes = {"maj": [0, 4, 7], "min": [0, 3, 7], "maj7": [0, 4, 7, 11], "min7": [0, 3, 7, 10], "add9": [0, 4, 7, 14],
              "sus2": [0, 2, 7], "min9": [0, 3, 7, 10, 14]}
    return [root + i for i in shapes[quality]]


def corporate() -> np.ndarray:
    """Warm, optimistic corporate bed: 112 BPM, piano-like arpeggios, soft pad, bass, light drums."""
    bars = 28
    bar = LENGTH_S / bars
    beat = bar / 4
    prog = [(62, "add9"), (69, "maj"), (71, "min7"), (67, "maj7")]  # D - A - Bm7 - Gmaj7
    pads, arps, bass, drums = Bus(), Bus(), Bus(), Bus()
    for b in range(bars):
        root, q = prog[b % 4]
        t0 = b * bar
        tones = chord_tones(root - 12, q)
        for k, m in enumerate(tones):
            for det, pan in ((-0.0015, -0.6), (0.0015, 0.6)):
                pads.add(t0, pad_voice(midi_hz(m), bar, 0.35, 1.2, det), pan=pan, gain=0.05)
        arp = chord_tones(root, q) + [root + 12]
        pattern = [0, 2, 1, 3, 2, 4, 3, 1]
        for s in range(8):
            note = arp[pattern[s] % len(arp)]
            arps.add(t0 + s * beat / 2, pluck(midi_hz(note), 0.32, 0.45), pan=(-0.35 if s % 2 else 0.35),
                     gain=0.16 if s % 4 == 0 else 0.11)
        for s in range(8):
            if s in (0, 3, 4, 6):
                bass.add(t0 + s * beat / 2, bass_note(midi_hz(root - 24), beat * 0.45), gain=0.32)
        for k in range(4):
            if k in (0, 2):
                drums.add(t0 + k * beat, kick(), gain=0.42)
            if k in (1, 3):
                drums.add(t0 + k * beat, clap(), gain=0.12, pan=0.05)
            drums.add(t0 + k * beat + beat / 2, hat(), gain=0.5, pan=0.3)
            drums.add(t0 + k * beat, shaker(), gain=0.35, pan=-0.3)
    mix = pads.buf + circular_reverb(arps.buf, ROOM, 0.35) + bass.buf + drums.buf
    return circular_reverb(mix, [(beat * 0.75, 0.18), (beat * 1.5, 0.08)], 1.0)


def ambient() -> np.ndarray:
    """Calm, premium ambient bed: 64 BPM, evolving pads, sparse bells, sub bass, soft pulse."""
    bars = 16
    bar = LENGTH_S / bars
    beat = bar / 4
    prog = [(65, "maj7"), (69, "min7"), (62, "min9"), (60, "maj7")]  # Fmaj7 - Am7 - Dm9 - Cmaj7
    pads, bells, sub, pulse = Bus(), Bus(), Bus(), Bus()
    for b in range(0, bars, 2):
        root, q = prog[(b // 2) % 4]
        t0 = b * bar
        for m in chord_tones(root - 12, q):
            for det, pan in ((-0.002, -0.7), (0.0, 0.0), (0.002, 0.7)):
                pads.add(t0 - 0.6, pad_voice(midi_hz(m), bar * 2, 1.8, 2.4, det), pan=pan, gain=0.045)
        sub.add(t0, pad_voice(midi_hz(root - 24), bar * 2, 0.8, 1.5), gain=0.22)
        melody = chord_tones(root + 12, q)
        for k, step in enumerate((0, 3, 5, 6)):
            bells.add(t0 + step * beat * 1.0 + (k % 2) * beat * 0.5, bell(midi_hz(melody[(k * 2) % len(melody)])),
                      pan=(-0.5 + k * 0.33), gain=0.07)
        for k in range(8):
            pulse.add(t0 + k * beat, pluck(midi_hz(root), 0.18, 0.1), gain=0.05, pan=0.0)
    mix = smooth(pads.buf, 9) + circular_reverb(bells.buf, ROOM + [(0.79, 0.07), (1.13, 0.05)], 0.6) + sub.buf
    mix += circular_reverb(pulse.buf, ROOM, 0.4)
    return mix


def upbeat() -> np.ndarray:
    """Energetic social-reel bed: 128 BPM four-on-the-floor, pumping pad, plucky hook, claps."""
    bars = 32
    bar = LENGTH_S / bars
    beat = bar / 4
    prog = [(57, "min"), (65, "maj"), (60, "maj"), (67, "maj")]  # Am - F - C - G (2 bars each)
    pads, plucks, bass, drums = Bus(), Bus(), Bus(), Bus()
    hook = [0, 2, 3, 2, 1, 2, 3, 4]
    for b in range(bars):
        root, q = prog[(b // 2) % 4]
        t0 = b * bar
        for m in chord_tones(root - 12, q) + [root]:
            for det, pan in ((-0.003, -0.7), (0.003, 0.7)):
                pads.add(t0, pad_voice(midi_hz(m), bar, 0.05, 0.4, det), pan=pan, gain=0.04)
        tones = chord_tones(root + 12, q) + [root + 24]
        for s in range(8):
            if s in (0, 2, 3, 5, 6):
                plucks.add(t0 + s * beat / 2, pluck(midi_hz(tones[hook[s] % len(tones)]), 0.2, 0.7),
                           pan=(0.3 if s % 2 else -0.3), gain=0.12)
        for s in range(8):
            bass.add(t0 + s * beat / 2 + beat / 4, bass_note(midi_hz(root - 24), beat * 0.35), gain=0.26)
        for k in range(4):
            drums.add(t0 + k * beat, kick(), gain=0.5)
            if k in (1, 3):
                drums.add(t0 + k * beat, clap(), gain=0.16)
            drums.add(t0 + k * beat + beat / 2, hat(0.05), gain=0.7, pan=0.25)
            drums.add(t0 + k * beat + beat / 4, hat(0.02), gain=0.3, pan=-0.25)
    # Sidechain-style pump on the pad (periodic with the beat, so it stays seamless).
    t = np.arange(N) / SR
    phase = (t % beat) / beat
    pump = 0.35 + 0.65 * np.clip(phase / 0.45, 0, 1) ** 1.5
    mix = pads.buf * pump + circular_reverb(plucks.buf, ROOM, 0.3) + bass.buf + drums.buf
    return circular_reverb(mix, [(beat * 0.75, 0.15)], 1.0)


def _write_wav(path: Path, stereo: np.ndarray) -> None:
    pcm = (np.clip(stereo, -1, 1) * 32767).astype("<i2").T.copy()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def _measure(path: Path) -> tuple[float, float]:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true:framelog=quiet", "-f",
         "null", "-"],
        capture_output=True, text=True, check=False,
    )
    i_m = re.findall(r"I:\s+(-?[\d.]+) LUFS", proc.stderr)
    p_m = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", proc.stderr)
    return float(i_m[-1]), float(p_m[-1])


def _circular_max(x: np.ndarray, win: int) -> np.ndarray:
    padded = np.concatenate([x[-win:], x, x[:win]])
    view = np.lib.stride_tricks.sliding_window_view(padded, 2 * win + 1)
    return view.max(axis=1)[: len(x)]


def _circular_mean(x: np.ndarray, win: int) -> np.ndarray:
    padded = np.concatenate([x[-win:], x, x[:win]])
    c = np.cumsum(np.concatenate([[0.0], padded]))
    return ((c[2 * win + 1:] - c[: -2 * win - 1]) / (2 * win + 1))[: len(x)]


def limit(stereo: np.ndarray, ceiling_db: float = -3.0) -> np.ndarray:
    """Look-ahead peak limiter (circular, so the loop point stays seamless)."""
    ceiling = 10 ** (ceiling_db / 20)
    peak = np.abs(stereo).max(axis=0)
    win = int(0.003 * SR)
    env = _circular_max(peak, win * 2)
    gain = np.minimum(1.0, ceiling / np.maximum(env, 1e-9))
    gain = _circular_mean(gain, win)
    return stereo * gain


def render(name: str, stereo: np.ndarray) -> None:
    stereo = stereo - stereo.mean(axis=1, keepdims=True)
    stereo = stereo / (np.abs(stereo).max() + 1e-9) * 0.5
    gain_db, ceiling_db = 0.0, -3.0
    out = OUT_DIR / f"{name}.wav"
    for _ in range(8):
        candidate = limit(stereo * 10 ** (gain_db / 20), ceiling_db)
        _write_wav(out, candidate)
        lufs, peak = _measure(out)
        if abs(lufs - TARGET_LUFS) < 0.15 and peak <= -1.6:
            break
        if peak > -1.6:  # inter-sample overs from bright hats: tighten the sample ceiling
            ceiling_db -= peak + 1.7
        gain_db += TARGET_LUFS - lufs
    print(f"{out.name}: {LENGTH_S:.0f}s {SR} Hz stereo, {lufs:.1f} LUFS, true peak {peak:.1f} dBTP")


if __name__ == "__main__":
    wanted = set(sys.argv[1:]) or {"corporate", "ambient", "upbeat"}
    for nm, fn in (("corporate", corporate), ("ambient", ambient), ("upbeat", upbeat)):
        if nm in wanted:
            render(nm, fn())
