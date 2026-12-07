"""Provider-independent voiceover engine with Piper as the primary local TTS engine."""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

logger = logging.getLogger("postroom.video.voiceover")


class VoiceoverError(Exception):
    """Raised when voiceover synthesis or validation fails."""


@dataclass(frozen=True)
class VoiceProfile:
    voice_id: str
    language: str  # "en" | "ar"
    gender: str  # "female" | "male"
    tone: str  # "professional" | "friendly" | "energetic" | "luxury" | "calm" | "conversational"
    label: str
    provider: str  # "piper" | "google_tts" | "elevenlabs"
    dialect_label: str  # e.g. "US English", "Modern Standard Arabic (MSA)"
    is_saudi_dialect: bool = False
    model_filename: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VoiceoverResult:
    provider: str
    voice_id: str
    language: str
    dialect_label: str
    is_saudi_dialect: bool
    local_path: Path
    storage_key: str
    duration_seconds: float
    sample_rate: int
    size_bytes: int


# Curated, licensed/open-source Piper voice catalog (never unlicensed voice cloning).
DEFAULT_VOICE_CATALOG: tuple[VoiceProfile, ...] = (
    VoiceProfile(
        voice_id="en_US-lessac-medium",
        language="en",
        gender="female",
        tone="professional",
        label="English (US) · Female · Professional (Piper)",
        provider="piper",
        dialect_label="US English",
        model_filename="en_US-lessac-medium.onnx",
    ),
    VoiceProfile(
        voice_id="en_US-amy-medium",
        language="en",
        gender="female",
        tone="friendly",
        label="English (US) · Female · Friendly (Piper)",
        provider="piper",
        dialect_label="US English",
        model_filename="en_US-amy-medium.onnx",
    ),
    VoiceProfile(
        voice_id="en_US-ryan-medium",
        language="en",
        gender="male",
        tone="professional",
        label="English (US) · Male · Professional (Piper)",
        provider="piper",
        dialect_label="US English",
        model_filename="en_US-ryan-medium.onnx",
    ),
    VoiceProfile(
        voice_id="en_US-joe-medium",
        language="en",
        gender="male",
        tone="calm",
        label="English (US) · Male · Calm (Piper)",
        provider="piper",
        dialect_label="US English",
        model_filename="en_US-joe-medium.onnx",
    ),
    VoiceProfile(
        voice_id="ar_JO-kareem-medium",
        language="ar",
        gender="male",
        tone="professional",
        label="Arabic (MSA) · Male · Professional (Piper)",
        provider="piper",
        dialect_label="Modern Standard Arabic (MSA — not Saudi dialect)",
        is_saudi_dialect=False,
        model_filename="ar_JO-kareem-medium.onnx",
    ),
)


def piper_model_dir() -> Path:
    raw = os.getenv("PIPER_MODEL_DIR", "").strip()
    if raw:
        return Path(raw)
    return Path(__file__).resolve().parent.parent / "assets" / "voices"


def list_voices(language: str | None = None) -> list[VoiceProfile]:
    if not language or language == "all":
        return list(DEFAULT_VOICE_CATALOG)
    clean = language.strip().lower()
    return [v for v in DEFAULT_VOICE_CATALOG if v.language == clean]


def resolve_voice(
    *,
    language: str = "en",
    gender: str = "female",
    tone: str = "professional",
    voice_id: str | None = None,
) -> VoiceProfile:
    lang = (language or "en").strip().lower()
    if lang == "none":
        raise VoiceoverError("Cannot resolve a voice when language is 'none'.")
    if voice_id:
        for v in DEFAULT_VOICE_CATALOG:
            if v.voice_id == voice_id and v.language == lang:
                return v
    candidates = [v for v in DEFAULT_VOICE_CATALOG if v.language == lang]
    if not candidates:
        raise VoiceoverError(f"Unsupported voiceover language: {language}")
    exact = [
        v
        for v in candidates
        if v.gender == (gender or "").strip().lower() and v.tone == (tone or "").strip().lower()
    ]
    if exact:
        return exact[0]
    by_gender = [v for v in candidates if v.gender == (gender or "").strip().lower()]
    if by_gender:
        return by_gender[0]
    return candidates[0]


def validate_wav_bytes(wav_bytes: bytes) -> tuple[float, int]:
    """Validate WAV header and return (duration_seconds, sample_rate)."""
    if not wav_bytes or len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF":
        raise VoiceoverError("Generated voiceover is not a valid WAV file.")
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate <= 0 or frames <= 0:
                raise VoiceoverError("Generated voiceover WAV has zero audio frames.")
            duration = round(frames / float(rate), 3)
            return duration, rate
    except wave.Error as exc:
        raise VoiceoverError(f"Corrupt WAV audio: {exc}") from exc


def adapt_arabic_script_for_saudi(script: str, *, dialect: str = "msa") -> dict[str, Any]:
    """
    Document whether Arabic script is MSA vs Saudi-adapted.
    Never claims Modern Standard Arabic is Saudi dialect.
    """
    clean = (script or "").strip()
    d = (dialect or "msa").strip().lower()
    if d == "saudi":
        return {
            "text": clean,
            "dialect": "saudi_adapted",
            "requires_human_review": True,
            "note": "Saudi dialect scripts should be human-reviewed for regional tone before TTS.",
        }
    return {
        "text": clean,
        "dialect": "msa",
        "requires_human_review": False,
        "note": "Standard Modern Standard Arabic (MSA); not a regional Saudi dialect.",
    }


class VoiceoverProvider(Protocol):
    name: str

    def synthesize(self, text: str, voice: VoiceProfile, dest_path: Path) -> tuple[float, int]: ...


class PiperVoiceoverProvider:
    """Primary local TTS engine using Piper (piper-tts Python package or piper.exe)."""

    name = "piper"

    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = model_dir or piper_model_dir()

    def _model_path(self, voice: VoiceProfile) -> Path:
        path = self.model_dir / voice.model_filename
        if not path.is_file():
            raise VoiceoverError(
                f"Piper voice model '{voice.model_filename}' not found in {self.model_dir}. "
                "Download the ONNX model + .json config to PIPER_MODEL_DIR."
            )
        return path

    def synthesize(self, text: str, voice: VoiceProfile, dest_path: Path) -> tuple[float, int]:
        clean = (text or "").strip()
        if not clean:
            raise VoiceoverError("Voiceover script must not be empty.")
        model_path = self._model_path(voice)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(".wav.tmp")

        # Try Python piper-tts package first, then optional PIPER_BIN CLI.
        try:
            from piper.voice import PiperVoice  # type: ignore[import-not-found]

            pv = PiperVoice.load(str(model_path))
            with wave.open(str(tmp_path), "wb") as wf:
                pv.synthesize(clean, wf)
        except ImportError:
            piper_bin = os.getenv("PIPER_BIN", "piper").strip() or "piper"
            try:
                proc = subprocess.run(
                    [piper_bin, "--model", str(model_path), "--output_file", str(tmp_path)],
                    input=clean.encode("utf-8"),
                    capture_output=True,
                    timeout=120,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise VoiceoverError(
                    "Neither 'piper-tts' Python package nor 'piper' executable is installed."
                ) from exc
            if proc.returncode != 0:
                raise VoiceoverError(
                    f"Piper TTS failed ({proc.returncode}): {proc.stderr.decode('utf-8', errors='replace')[:300]}"
                )

        data = tmp_path.read_bytes()
        duration, rate = validate_wav_bytes(data)
        tmp_path.replace(dest_path)
        return duration, rate


class GoogleCloudTTSProvider:
    """Optional cloud TTS extension (requires GOOGLE_TTS_API_KEY; never mandatory)."""

    name = "google_tts"

    def synthesize(self, text: str, voice: VoiceProfile, dest_path: Path) -> tuple[float, int]:
        key = os.getenv("GOOGLE_TTS_API_KEY", "").strip()
        if not key:
            raise VoiceoverError("GOOGLE_TTS_API_KEY is not configured.")
        lang_code = "ar-XA" if voice.language == "ar" else "en-US"
        ssml_gender = "FEMALE" if voice.gender == "female" else "MALE"
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"https://texttospeech.googleapis.com/v1/text:synthesize?key={key}",
                json={
                    "input": {"text": text.strip()},
                    "voice": {"languageCode": lang_code, "ssmlGender": ssml_gender},
                    "audioConfig": {"audioEncoding": "LINEAR16", "sampleRateHertz": 24000},
                },
            )
        if resp.status_code != 200:
            raise VoiceoverError(f"Google TTS error ({resp.status_code}): {resp.text[:250]}")
        import base64

        audio_b64 = (resp.json() or {}).get("audioContent")
        if not audio_b64:
            raise VoiceoverError("Google TTS returned empty audio.")
        wav_bytes = base64.b64decode(audio_b64)
        duration, rate = validate_wav_bytes(wav_bytes)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(".wav.tmp")
        tmp_path.write_bytes(wav_bytes)
        tmp_path.replace(dest_path)
        return duration, rate


def get_voiceover_provider(provider_name: str | None = None) -> VoiceoverProvider:
    name = (provider_name or os.getenv("VOICEOVER_PROVIDER", "piper")).strip().lower()
    if name == "google_tts":
        return GoogleCloudTTSProvider()
    return PiperVoiceoverProvider()
