"""Local open-source voiceover engine powered by Audar-TTS-V1-Flash (CPU-compatible)."""

from __future__ import annotations

import io
import logging
import os
import re
import sys
import threading
import types
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

logger = logging.getLogger("postroom.video.voiceover")

AUDAR_REPO_ID = "audarai/Audar-TTS-V1-Flash"
NEUCODEC_REPO_ID = "neuphonic/neucodec"


class VoiceoverError(Exception):
    """Raised when local voiceover synthesis, model loading, or validation fails."""


@dataclass(frozen=True)
class VoiceProfile:
    voice_id: str
    language: str  # "en" | "ar"
    gender: str  # "female" | "male"
    tone: str  # "professional" | "friendly" | "energetic" | "luxury" | "calm"
    label: str
    provider: str  # "audar"
    dialect_label: str
    is_saudi_dialect: bool = False
    sample_filename: str = ""
    sample_transcript: str = ""
    age_group: str = "middle"  # "young" | "middle" | "senior" (drives voice timbre for realism)
    # Dynamic casting decision (video.voice_casting.VoiceCast). When set, online providers use its voice,
    # delivery instructions and expressiveness instead of the static per-persona defaults.
    cast: Any = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["cast"] = self.cast.to_dict() if self.cast is not None and hasattr(self.cast, "to_dict") else None
        return data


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


# Synthetic reference voices shipped with audarai/Audar-TTS-V1-Flash (AudarAI Open License v1.0).
DEFAULT_VOICE_CATALOG: tuple[VoiceProfile, ...] = (
    VoiceProfile(
        voice_id="audar_female_en",
        language="en",
        gender="female",
        tone="professional",
        label="English · Female · Clear",
        provider="audar",
        dialect_label="English (Audar-TTS Flash)",
        sample_filename="samples/demo_female_1_source.wav",
        sample_transcript="Oh, you have to hear this — we just closed the biggest deal of the entire year.",
    ),
    VoiceProfile(
        voice_id="audar_male_en",
        language="en",
        gender="male",
        tone="professional",
        label="English · Male · Warm",
        provider="audar",
        dialect_label="English (Audar-TTS Flash)",
        sample_filename="samples/demo_male_1_source.wav",
        sample_transcript="Oh, you have to hear this — we just closed the biggest deal of the entire year.",
    ),
    VoiceProfile(
        voice_id="audar_female_ar",
        language="ar",
        gender="female",
        tone="professional",
        label="Arabic · Female · Clear",
        provider="audar",
        dialect_label="Arabic (MSA & Gulf · Audar-TTS Flash)",
        is_saudi_dialect=True,
        sample_filename="samples/demo_female_1_source.wav",
        sample_transcript="Oh, you have to hear this — we just closed the biggest deal of the entire year.",
    ),
    VoiceProfile(
        voice_id="audar_female_friendly_en",
        language="en",
        gender="female",
        tone="friendly",
        label="English · Female · Friendly",
        provider="audar",
        dialect_label="English (Audar-TTS Flash)",
        sample_filename="samples/demo_female_1_source.wav",
        sample_transcript="Oh, you have to hear this — we just closed the biggest deal of the entire year.",
    ),
    VoiceProfile(
        voice_id="audar_male_ar",
        language="ar",
        gender="male",
        tone="professional",
        label="Arabic · Male · Warm",
        provider="audar",
        dialect_label="Arabic (MSA & Gulf · Audar-TTS Flash)",
        is_saudi_dialect=True,
        sample_filename="samples/demo_male_1_source.wav",
        sample_transcript="Oh, you have to hear this — we just closed the biggest deal of the entire year.",
    ),
)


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
    age_group: str | None = None,
) -> VoiceProfile:
    from dataclasses import replace as _replace

    from video.persona import normalize_age_group

    lang = (language or "en").strip().lower()
    if lang == "none":
        raise VoiceoverError("Cannot resolve a voice when language is 'none'.")
    age = normalize_age_group(age_group)
    if voice_id:
        for v in DEFAULT_VOICE_CATALOG:
            if v.voice_id == voice_id and v.language == lang:
                return _replace(v, age_group=age)
    candidates = [v for v in DEFAULT_VOICE_CATALOG if v.language == lang]
    if not candidates:
        raise VoiceoverError(f"Unsupported voiceover language: {language}")
    wanted_gender = (gender or "").strip().lower()
    by_gender = [v for v in candidates if v.gender == wanted_gender]
    chosen = by_gender[0] if by_gender else candidates[0]
    # Online providers honour the requested gender even when the local catalog lacks that combination
    # (e.g. there is no local "female_ar_friendly"), so carry the requested gender/tone through.
    if wanted_gender in ("male", "female") and chosen.gender != wanted_gender:
        chosen = _replace(chosen, gender=wanted_gender)
    clean_tone = (tone or "").strip().lower()
    if clean_tone and clean_tone != chosen.tone:
        chosen = _replace(chosen, tone=clean_tone)
    return _replace(chosen, age_group=age)


def validate_wav_bytes(data: bytes) -> tuple[float, int]:
    """Verify WAV header, sample rate, and non-zero duration. Returns (duration_seconds, sample_rate)."""
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise VoiceoverError("Generated voiceover is not a valid WAV file.")
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if frames <= 0 or rate <= 0:
                raise VoiceoverError("Generated voiceover WAV has zero audio frames.")
            duration = round(frames / float(rate), 3)
            return duration, rate
    except wave.Error as exc:
        raise VoiceoverError(f"Corrupt WAV audio: {exc}") from exc


def adapt_arabic_script_for_saudi(script: str, dialect: str = "msa") -> dict[str, Any]:
    """Normalize Arabic narration text cleanly for Audar-TTS."""
    clean = (script or "").strip()
    requested = (dialect or "msa").strip().lower()
    return {
        "text": clean,
        "requested_dialect": requested,
        "applied_dialect": "saudi_gulf" if requested == "saudi" else "msa",
        "is_saudi_dialect": True,
        "note": "Audar-TTS supports both Modern Standard Arabic and Gulf/Saudi business phrasing.",
    }


class LocalTTSProvider(Protocol):
    name: str

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        dest_path: Path,
        *,
        speed: float = 1.0,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[float, int]: ...


_MODEL_LOCK = threading.Lock()
_LOADED_BUNDLE: dict[str, Any] | None = None
_RUNTIME_CACHE: tuple[bool, str | None] | None = None


def _ensure_torchtune_datasets_stub() -> None:
    """Prevent torchtune.__init__ from eagerly importing datasets/pandas/pyarrow."""
    if "torchtune.datasets" not in sys.modules:
        sys.modules["torchtune.datasets"] = types.ModuleType("torchtune.datasets")


def check_voiceover_runtime() -> tuple[bool, str | None]:
    """Verify whether online (ElevenLabs via fal.ai / OpenAI) or local Audar-TTS voiceover is ready."""
    choice = os.getenv("VOICEOVER_PROVIDER", "").strip().lower()
    if free_mode() or choice in ("gemini_tts", "piper"):
        if os.getenv("GEMINI_API_KEY", "").strip() or (PIPER_VOICES_DIR / "en_US-lessac-medium.onnx").is_file():
            return True, None
        return False, "Free voiceover needs GEMINI_API_KEY (free tier) or the Piper voices in assets/voices."
    if choice != "audar" and (
        os.getenv("FAL_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
    ):
        return True, None
    global _RUNTIME_CACHE
    if _RUNTIME_CACHE is not None:
        return _RUNTIME_CACHE
    try:
        import soundfile  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
        from huggingface_hub import try_to_load_from_cache
    except (ImportError, OSError) as exc:
        _RUNTIME_CACHE = (False, f"Local TTS dependencies unavailable: {exc}")
        return _RUNTIME_CACHE

    # NeuCodec is gated on HuggingFace unless cached locally or HF_TOKEN is configured.
    cached_codec = try_to_load_from_cache(NEUCODEC_REPO_ID, "pytorch_model.bin")
    has_hf_token = bool(os.getenv("HF_TOKEN", "").strip())
    if cached_codec is None and not has_hf_token:
        _RUNTIME_CACHE = (
            False,
            "Local voiceover needs the NeuCodec audio decoder (set HF_TOKEN with access to neuphonic/neucodec).",
        )
        return _RUNTIME_CACHE

    _RUNTIME_CACHE = (True, None)
    return _RUNTIME_CACHE


def clear_model_cache() -> None:
    """Release loaded model references (useful for tests and shutdown cleanup)."""
    global _LOADED_BUNDLE, _RUNTIME_CACHE
    with _MODEL_LOCK:
        _LOADED_BUNDLE = None
        _RUNTIME_CACHE = None


class AudarTTSProvider:
    """Local CPU-compatible bilingual (EN/AR) TTS using audarai/Audar-TTS-V1-Flash."""

    name = "audar"

    def __init__(self, repo_id: str = AUDAR_REPO_ID, codec_repo_id: str = NEUCODEC_REPO_ID) -> None:
        self.repo_id = repo_id
        self.codec_repo_id = codec_repo_id

    def _get_bundle(self) -> dict[str, Any]:
        global _LOADED_BUNDLE
        with _MODEL_LOCK:
            if _LOADED_BUNDLE is not None:
                return _LOADED_BUNDLE
            _ensure_torchtune_datasets_stub()
            try:
                import torch
                from huggingface_hub import snapshot_download
                from neucodec import NeuCodec
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except (ImportError, OSError) as exc:
                raise VoiceoverError(f"Local TTS runtime failed to load: {exc}") from exc

            try:
                local_dir = Path(
                    snapshot_download(
                        repo_id=self.repo_id,
                        allow_patterns=["transformers/*", "LICENSE", "samples/demo_*_source.wav"],
                    )
                )
                tok = AutoTokenizer.from_pretrained(local_dir / "transformers")
                model = AutoModelForCausalLM.from_pretrained(
                    local_dir / "transformers",
                    dtype=torch.float32,
                    use_kernels=False,
                ).eval()
                from transformers import Wav2Vec2BertModel

                orig_w2v_from_pretrained = Wav2Vec2BertModel.from_pretrained

                @classmethod  # type: ignore[misc]
                def _w2v_no_kernels(cls, *args, **kwargs):
                    kwargs.setdefault("use_kernels", False)
                    return orig_w2v_from_pretrained.__func__(cls, *args, **kwargs)

                Wav2Vec2BertModel.from_pretrained = _w2v_no_kernels
                try:
                    codec = NeuCodec.from_pretrained(self.codec_repo_id).eval()
                finally:
                    Wav2Vec2BertModel.from_pretrained = orig_w2v_from_pretrained
            except Exception as exc:  # noqa: BLE001
                raise VoiceoverError(f"Could not load local Audar-TTS model: {exc}") from exc

            _LOADED_BUNDLE = {
                "local_dir": local_dir,
                "tokenizer": tok,
                "model": model,
                "codec": codec,
                "ref_cache": {},
            }
            return _LOADED_BUNDLE

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        dest_path: Path,
        *,
        speed: float = 1.0,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[float, int]:
        clean = (text or "").strip()
        if not clean:
            raise VoiceoverError("Voiceover script must not be empty.")
        if cancel_check and cancel_check():
            raise VoiceoverError("Voiceover synthesis cancelled.")

        import soundfile as sf
        import torch
        import torchaudio

        bundle = self._get_bundle()
        tok = bundle["tokenizer"]
        model = bundle["model"]
        codec = bundle["codec"]
        local_dir: Path = bundle["local_dir"]

        with _MODEL_LOCK:
            if cancel_check and cancel_check():
                raise VoiceoverError("Voiceover synthesis cancelled.")

            ref_key = voice.sample_filename or "samples/demo_female_1_source.wav"
            ref_str = bundle["ref_cache"].get(ref_key)
            if ref_str is None:
                ref_path = local_dir / ref_key
                ref_wav, sr = sf.read(str(ref_path), dtype="float32")
                if ref_wav.ndim > 1:
                    ref_wav = ref_wav.mean(axis=1)
                ref_t = torch.from_numpy(ref_wav)
                if sr != 16000:
                    ref_t = torchaudio.functional.resample(ref_t, sr, 16000)
                with torch.no_grad():
                    codes = codec.encode_code(ref_t[None, None, :]).squeeze().tolist()
                ref_str = "".join(f"<|speech_{c}|>" for c in codes)
                bundle["ref_cache"][ref_key] = ref_str

            prompt = (
                "user: Convert the text to speech:"
                f"<|REF_TEXT_START|>{voice.sample_transcript}<|REF_TEXT_END|>"
                f"<|REF_SPEECH_START|>{ref_str}<|REF_SPEECH_END|>"
                f"<|TARGET_TEXT_START|>{clean}<|TARGET_TEXT_END|>"
                "\nassistant:<|TARGET_CODES_START|>"
            )
            ids = tok.encode(prompt, add_special_tokens=False, return_tensors="pt")
            tce = tok.convert_tokens_to_ids("<|TARGET_CODES_END|>")
            with torch.no_grad():
                out = model.generate(
                    ids,
                    max_new_tokens=1500,
                    do_sample=True,
                    temperature=0.7,
                    top_k=40,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    min_new_tokens=30,
                    eos_token_id=tce,
                    pad_token_id=151643,
                )
            if cancel_check and cancel_check():
                raise VoiceoverError("Voiceover synthesis cancelled.")

            gen_txt = tok.decode(out[0, ids.shape[1] :], skip_special_tokens=False)
            codes = [int(x) for x in re.findall(r"<\|speech_(\d+)\|>", gen_txt)]
            if not codes:
                raise VoiceoverError("Local TTS generated no speech tokens.")

            with torch.no_grad():
                wav = codec.decode_code(torch.tensor(codes)[None, None, :]).cpu().numpy()[0, 0, :]

        sp = max(0.75, min(1.35, float(speed)))
        if abs(sp - 1.0) > 1e-2 and len(wav) > 10:
            new_len = max(1, int(round(len(wav) / sp)))
            wav = np.interp(
                np.linspace(0.0, len(wav) - 1, new_len),
                np.arange(len(wav)),
                wav,
            ).astype(np.float32)

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(".wav.tmp")
        sf.write(str(tmp_path), wav, 24000, subtype="PCM_16", format="WAV")
        data = tmp_path.read_bytes()
        duration, rate = validate_wav_bytes(data)
        tmp_path.replace(dest_path)
        return duration, rate


_TONE_HINTS: dict[str, str] = {
    "professional": "Professional, credible and clear.",
    "friendly": "Friendly, approachable and warm.",
    "energetic": "Energetic and upbeat, but never shouty.",
    "luxury": "Premium, smooth and refined.",
    "calm": "Calm, steady and reassuring.",
}


def _fix_wav_header(data: bytes) -> bytes:
    """Rewrite RIFF/data chunk sizes to match the real byte length.

    Streamed TTS responses (e.g. OpenAI ``response_format=wav``) send placeholder sizes (0xFFFFFFFF)
    because the length is unknown when the header goes out; readers then report a ~24-hour file.
    """
    import struct

    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return data
    buf = bytearray(data)
    struct.pack_into("<I", buf, 4, len(buf) - 8)
    pos = 12
    while pos + 8 <= len(buf):
        cid = bytes(buf[pos : pos + 4])
        size = struct.unpack_from("<I", buf, pos + 4)[0]
        if cid == b"data":
            struct.pack_into("<I", buf, pos + 4, len(buf) - pos - 8)
            break
        pos += 8 + size + (size & 1)
    return bytes(buf)


def _write_wav_atomically(data: bytes, dest_path: Path) -> tuple[float, int]:
    data = _fix_wav_header(data)
    duration, rate = validate_wav_bytes(data)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".wav.tmp")
    tmp_path.write_bytes(data)
    tmp_path.replace(dest_path)
    return duration, rate


def _transcode_to_wav(src_bytes: bytes, dest_path: Path, *, suffix: str = ".mp3") -> tuple[float, int]:
    """Convert compressed audio (mp3/ogg) to 24 kHz mono PCM WAV with local FFmpeg."""
    import subprocess
    import tempfile

    from video.composer import ffmpeg_bin

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / f"in{suffix}"
        out = Path(td) / "out.wav"
        src.write_bytes(src_bytes)
        proc = subprocess.run(
            [ffmpeg_bin(), "-y", "-i", str(src), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(out)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0 or not out.is_file():
            raise VoiceoverError(f"Could not convert voiceover audio to WAV: {(proc.stderr or '')[-300:]}")
        return _write_wav_atomically(out.read_bytes(), dest_path)


class OpenAITTSProvider:
    """Fast online English & Arabic TTS using the OpenAI Audio Speech API.

    Uses ``gpt-4o-mini-tts`` by default so the voice can be steered by age, gender and tone through
    ``instructions`` (the legacy ``tts-1`` model ignores instructions and has a single generic timbre).
    NOTE: OpenAI has announced tts-1 / tts-1-hd / gpt-4o-mini-tts shut down on 2027-01-06; this provider
    is kept only as a fallback behind the fal.ai ElevenLabs provider.
    """

    name = "openai_tts"

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        dest_path: Path,
        *,
        speed: float = 1.0,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[float, int]:
        clean = (text or "").strip()
        if not clean:
            raise VoiceoverError("Voiceover script cannot be empty.")
        if cancel_check and cancel_check():
            raise VoiceoverError("Voiceover synthesis cancelled.")
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if not key:
            raise VoiceoverError("OPENAI_API_KEY is not configured for online voiceover.")

        from openai import OpenAI

        from video.persona import resolve_persona

        persona = resolve_persona(voice.gender, getattr(voice, "age_group", "middle"))
        model = os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts").strip() or "gpt-4o-mini-tts"
        sp = max(0.75, min(1.35, float(speed)))
        lang_hint = (
            "Speak in clear Modern Standard Arabic with a natural Gulf/Saudi business delivery."
            if voice.language == "ar"
            else "Speak natural, fluent English."
        )
        cast = getattr(voice, "cast", None)
        oa_voice = getattr(cast, "openai_voice", "") or persona.openai_voice
        kwargs: dict[str, Any] = {
            "model": model,
            "voice": oa_voice,
            "input": clean,
            "response_format": "wav",
            "speed": sp,
        }
        if not model.startswith("tts-1"):
            kwargs["instructions"] = (
                getattr(cast, "instructions", "")
                or (
                    f"{persona.voice_instructions} {_TONE_HINTS.get(voice.tone, '')} {lang_hint} "
                    "This is a polished commercial voiceover."
                )
            ).strip()
        elif oa_voice not in ("alloy", "echo", "fable", "onyx", "nova", "shimmer"):
            kwargs["voice"] = "onyx" if voice.gender == "male" else "nova"
        client = OpenAI(api_key=key, timeout=45.0)
        try:
            resp = client.audio.speech.create(**kwargs)
            data = resp.read() if hasattr(resp, "read") else bytes(resp.content)
        except Exception as exc:  # noqa: BLE001
            raise VoiceoverError(f"OpenAI TTS synthesis failed: {exc}") from exc

        if cancel_check and cancel_check():
            raise VoiceoverError("Voiceover synthesis cancelled.")
        return _write_wav_atomically(data, dest_path)


# Turbo v2.5: ElevenLabs' low-latency model (same voices, English + Arabic), about half the generation
# time of Multilingual v2 and the same price on fal. Set FAL_TTS_MODEL to switch back.
FAL_ELEVENLABS_TTS_MODEL = "fal-ai/elevenlabs/tts/turbo-v2.5"
FAL_ELEVENLABS_BACKUP_MODEL = "fal-ai/elevenlabs/tts/multilingual-v2"


class FalElevenLabsTTSProvider:
    """Studio-quality, age/gender-matched voiceover via ElevenLabs Multilingual v2 hosted on fal.ai.

    Uses the existing FAL_KEY (no extra account needed). Falls back to OpenAI TTS automatically if the
    fal request fails so a live demo never ends up silent.
    """

    name = "elevenlabs"

    def __init__(self, *, fallback: LocalTTSProvider | None = None, timeout_seconds: float = 90.0) -> None:
        self._fallback = fallback
        self._timeout = timeout_seconds

    def _synthesize_fal(
        self,
        clean: str,
        voice: VoiceProfile,
        dest_path: Path,
        *,
        speed: float,
        cancel_check: Callable[[], bool] | None,
        model_override: str | None = None,
    ) -> tuple[float, int]:
        import time

        import httpx

        try:
            import fal_client  # type: ignore[import-not-found]
        except ImportError as exc:
            raise VoiceoverError("fal-client is not installed.") from exc

        from video.persona import resolve_persona

        persona = resolve_persona(voice.gender, getattr(voice, "age_group", "middle"))
        cast = getattr(voice, "cast", None)
        if cast is not None:
            # Dynamic casting: voice + expressiveness chosen for this presenter / this content.
            voice_name = cast.voice
            stability = float(cast.stability)
            style = float(cast.style)
        else:
            voice_name = persona.elevenlabs_voice
            stability = {"young": 0.42, "middle": 0.5, "senior": 0.58}.get(persona.age_group, 0.5)
            style = {"energetic": 0.35, "friendly": 0.25, "luxury": 0.2}.get(voice.tone, 0.12)
        payload: dict[str, Any] = {
            "text": clean,
            "voice": voice_name,
            "stability": stability,
            "similarity_boost": 0.8,
            "style": style,
            "speed": max(0.7, min(1.2, float(speed))),
            "language_code": "ar" if voice.language == "ar" else "en",
            "apply_text_normalization": "auto",
        }
        model = model_override or os.getenv("FAL_TTS_MODEL", FAL_ELEVENLABS_TTS_MODEL).strip() or FAL_ELEVENLABS_TTS_MODEL
        if "multilingual" in model:
            # ElevenLabs only supports language enforcement on Turbo/Flash v2.5; Multilingual v2 detects it.
            payload.pop("language_code", None)
        started = time.monotonic()
        # Direct (synchronous) endpoint: no queue submit + status polling round-trips. A few seconds of
        # narration returns in ~1-3 s, against ~7 s through the queue.
        result = fal_client.run(model, arguments=payload, timeout=self._timeout)
        logger.info("ElevenLabs TTS (%s) returned in %.1fs", model.rsplit("/", 1)[-1], time.monotonic() - started)
        if cancel_check and cancel_check():
            raise VoiceoverError("Voiceover synthesis cancelled.")
        audio = (result or {}).get("audio") if isinstance(result, dict) else None
        url = str((audio or {}).get("url") or "")
        if not url.startswith("http"):
            raise VoiceoverError("fal.ai TTS result contained no audio URL.")
        resp = httpx.get(url, timeout=60.0, follow_redirects=True)
        resp.raise_for_status()
        ctype = (resp.headers.get("content-type") or "").lower()
        if resp.content[:4] == b"RIFF":
            return _write_wav_atomically(resp.content, dest_path)
        suffix = ".ogg" if "ogg" in ctype else ".mp3"
        return _transcode_to_wav(resp.content, dest_path, suffix=suffix)

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        dest_path: Path,
        *,
        speed: float = 1.0,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[float, int]:
        clean = (text or "").strip()
        if not clean:
            raise VoiceoverError("Voiceover script cannot be empty.")
        if cancel_check and cancel_check():
            raise VoiceoverError("Voiceover synthesis cancelled.")
        test_mode = os.getenv("VIDEO_TEST_MODE", "false").strip().lower() in ("1", "true", "yes", "on")
        if not os.getenv("FAL_KEY", "").strip() or (test_mode and self._fallback is not None):
            # Test mode never bills fal.ai: narrate with the fallback voice (OpenAI, about a cent a video).
            if self._fallback is None:
                raise VoiceoverError("FAL_KEY is not configured for ElevenLabs voiceover.")
            return self._fallback.synthesize(clean, voice, dest_path, speed=speed, cancel_check=cancel_check)
        try:
            try:
                return self._synthesize_fal(clean, voice, dest_path, speed=speed, cancel_check=cancel_check)
            except Exception as first:  # noqa: BLE001
                msg = str(first).lower()
                if cancel_check and cancel_check():
                    raise
                if any(k in msg for k in ("exhausted balance", "user is locked", "401", "403", "unauthorized")):
                    raise  # account problem: a second ElevenLabs model would fail the same way
                # Transient/model-specific failure: the same voices on ElevenLabs Multilingual v2 (independent of
                # OpenAI's TTS models, which OpenAI retires on 2027-01-06).
                logger.warning("ElevenLabs Turbo failed (%s); retrying with Multilingual v2.", first)
                return self._synthesize_fal(
                    clean, voice, dest_path, speed=speed, cancel_check=cancel_check, model_override=FAL_ELEVENLABS_BACKUP_MODEL
                )
        except Exception as exc:  # noqa: BLE001
            if cancel_check and cancel_check():
                raise VoiceoverError("Voiceover synthesis cancelled.") from exc
            if self._fallback is None:
                raise VoiceoverError(f"ElevenLabs (fal.ai) TTS failed: {exc}") from exc
            logger.warning("ElevenLabs (fal.ai) TTS failed, falling back to %s: %s", self._fallback.name, exc)
            return self._fallback.synthesize(clean, voice, dest_path, speed=speed, cancel_check=cancel_check)


def free_mode() -> bool:
    """VIDEO_FREE_MODE=1: only $0 services (Gemini free tier, local models). Paid APIs are never called."""
    return os.getenv("VIDEO_FREE_MODE", "").strip().lower() in ("1", "true", "yes", "on")


def _pcm16_to_wav(pcm: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _apply_speed(dest_path: Path, speed: float) -> tuple[float, int]:
    """Tempo-change a WAV in place with FFmpeg atempo (pitch preserved)."""
    import subprocess
    import tempfile

    from video.composer import ffmpeg_bin

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out.wav"
        proc = subprocess.run(
            [ffmpeg_bin(), "-y", "-i", str(dest_path), "-filter:a", f"atempo={speed:.3f}", "-ac", "1",
             "-c:a", "pcm_s16le", str(out)], capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode != 0 or not out.is_file():
            return validate_wav_bytes(dest_path.read_bytes())
        return _write_wav_atomically(out.read_bytes(), dest_path)


# Gemini prebuilt voices (https://ai.google.dev/gemini-api/docs/speech-generation), picked per persona.
_GEMINI_VOICES = {
    ("male", "young"): "Puck", ("male", "middle"): "Charon", ("male", "senior"): "Algenib",
    ("female", "young"): "Leda", ("female", "middle"): "Kore", ("female", "senior"): "Sulafat",
}


GEMINI_TTS_CHAIN = (
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts",
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
)


class GeminiTTSProvider:
    """Natural English & Arabic TTS on the Gemini API FREE tier (no cost; daily request quota applies).

    Tries GEMINI_TTS_MODELS (comma list; default GEMINI_TTS_CHAIN) in order, each with its own free quota.
    Falls back to ``fallback`` (see :func:`free_voice_chain`) when every model is out of quota or unreachable."""

    name = "gemini_tts"

    def __init__(self, fallback: "LocalTTSProvider | None" = None) -> None:
        self._fallback = fallback

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        dest_path: Path,
        *,
        speed: float = 1.0,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[float, int]:
        clean = (text or "").strip()
        if not clean:
            raise VoiceoverError("Voiceover script cannot be empty.")
        try:
            return self._synthesize(clean, voice, dest_path, speed=speed, cancel_check=cancel_check)
        except VoiceoverError as exc:
            if self._fallback is None or (cancel_check and cancel_check()):
                raise
            logger.warning("Gemini TTS unavailable (%s); using %s", exc, self._fallback.name)
            return self._fallback.synthesize(clean, voice, dest_path, speed=speed, cancel_check=cancel_check)

    def _synthesize(self, clean: str, voice: VoiceProfile, dest_path: Path, *, speed: float,
                    cancel_check: Callable[[], bool] | None) -> tuple[float, int]:
        import base64

        import httpx

        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise VoiceoverError("GEMINI_API_KEY is not configured.")
        if cancel_check and cancel_check():
            raise VoiceoverError("Voiceover synthesis cancelled.")
        age = getattr(voice, "age_group", "middle") or "middle"
        name = os.getenv(f"GEMINI_TTS_VOICE_{voice.gender.upper()}", "").strip() or _GEMINI_VOICES.get(
            (voice.gender, age), "Charon" if voice.gender == "male" else "Kore")
        tone = _TONE_HINTS.get(voice.tone, "").strip().rstrip(".").lower()
        # Each model has its own free daily quota, so they are tried in turn. Measured (Dec 2026): the 3.1
        # preview and 2.5 models follow a "Say ...:" style line without speaking it; the 3.8 models read any
        # instruction aloud, so they get the plain script. Arabic always goes plain (safest).
        chain = [m.strip() for m in os.getenv("GEMINI_TTS_MODELS", "").split(",") if m.strip()] or list(GEMINI_TTS_CHAIN)
        errors: list[str] = []
        part = None
        for model in chain:
            if cancel_check and cancel_check():
                raise VoiceoverError("Voiceover synthesis cancelled.")
            follows_style = any(tag in model for tag in ("2.5-", "3.1-")) and voice.language != "ar"
            prompt = clean
            if follows_style:
                prompt = f"Say in a warm, confident, polished commercial voiceover tone{', ' + tone if tone else ''}: {clean}"
            body = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": name}}},
                },
            }
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            try:
                r = httpx.post(url, json=body, headers={"x-goog-api-key": key}, timeout=120.0)
            except httpx.HTTPError as exc:
                errors.append(f"{model}: {exc}")
                continue
            if r.status_code != 200:
                try:
                    msg = r.json().get("error", {}).get("message", "")
                except ValueError:
                    msg = r.text
                errors.append(f"{model}: HTTP {r.status_code} {msg[:120]}")
                continue
            try:
                part = next(p for p in r.json()["candidates"][0]["content"]["parts"] if "inlineData" in p)
                logger.info("Gemini TTS: %s voice %s (free tier)", model, name)
                break
            except (KeyError, IndexError, StopIteration, ValueError):
                errors.append(f"{model}: no audio in reply")
        if part is None:
            raise VoiceoverError("Gemini TTS failed on every model: " + "; ".join(errors)[:600])
        mime = str(part["inlineData"].get("mimeType", "")).lower()
        data = base64.b64decode(part["inlineData"]["data"])
        if "wav" in mime:
            out = _write_wav_atomically(data, dest_path)
        else:  # raw 16-bit PCM ("audio/L16;codec=pcm;rate=24000")
            m = re.search(r"rate=(\d+)", mime)
            out = _write_wav_atomically(_pcm16_to_wav(data, int(m.group(1)) if m else 24000), dest_path)
        sp = max(0.75, min(1.35, float(speed)))
        if abs(sp - 1.0) > 0.03:
            out = _apply_speed(dest_path, sp)
        return out


CLOUDFLARE_TTS_MODEL = "@cf/deepgram/aura-2-en"
_CLOUDFLARE_VOICES = {"male": "orion", "female": "athena"}


class CloudflareTTSProvider:
    """English TTS on Cloudflare Workers AI (Deepgram Aura-2) inside the free daily allowance.

    Backup for Gemini TTS when every Gemini voice model is out of quota. Aura-2 has no Arabic voice, so Arabic
    goes straight to ``fallback``. Needs CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN; model and voices can be
    changed with CLOUDFLARE_TTS_MODEL and CLOUDFLARE_TTS_VOICE_MALE / _FEMALE."""

    name = "cloudflare_tts"

    def __init__(self, fallback: "LocalTTSProvider | None" = None) -> None:
        self._fallback = fallback

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        dest_path: Path,
        *,
        speed: float = 1.0,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[float, int]:
        clean = (text or "").strip()
        if not clean:
            raise VoiceoverError("Voiceover script cannot be empty.")
        try:
            return self._synthesize(clean, voice, dest_path, speed=speed, cancel_check=cancel_check)
        except VoiceoverError as exc:
            if self._fallback is None or (cancel_check and cancel_check()):
                raise
            logger.warning("Cloudflare TTS unavailable (%s); using %s", exc, self._fallback.name)
            return self._fallback.synthesize(clean, voice, dest_path, speed=speed, cancel_check=cancel_check)

    def _synthesize(self, clean: str, voice: VoiceProfile, dest_path: Path, *, speed: float,
                    cancel_check: Callable[[], bool] | None) -> tuple[float, int]:
        import base64
        import time

        import httpx

        if voice.language != "en":
            raise VoiceoverError(f"Cloudflare Aura has no {voice.language!r} voice.")
        acct = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
        tok = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
        if not (acct and tok):
            raise VoiceoverError("Cloudflare Workers AI is not configured.")
        if cancel_check and cancel_check():
            raise VoiceoverError("Voiceover synthesis cancelled.")
        model = os.getenv("CLOUDFLARE_TTS_MODEL", "").strip() or CLOUDFLARE_TTS_MODEL
        speaker = (os.getenv(f"CLOUDFLARE_TTS_VOICE_{voice.gender.upper()}", "").strip()
                   or _CLOUDFLARE_VOICES.get(voice.gender, "orion"))
        url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/{model}"
        r = None
        for attempt in range(2):
            try:
                r = httpx.post(url, json={"text": clean, "speaker": speaker, "encoding": "mp3"},
                               headers={"Authorization": f"Bearer {tok}"}, timeout=120.0)
            except httpx.HTTPError as exc:
                raise VoiceoverError(f"Cloudflare TTS network error ({type(exc).__name__}).") from exc
            if r.status_code == 429 and attempt == 0:
                time.sleep(5.0)
                continue
            break
        if r is None or r.status_code != 200:
            raise VoiceoverError(f"Cloudflare TTS HTTP {getattr(r, 'status_code', '?')}")
        data = r.content
        if "json" in (r.headers.get("content-type") or ""):
            try:
                audio = (r.json().get("result") or {}).get("audio") or r.json().get("audio")
            except ValueError:
                audio = None
            if not audio:
                raise VoiceoverError("Cloudflare TTS returned no audio.")
            data = base64.b64decode(audio)
        if len(data) < 1000:
            raise VoiceoverError("Cloudflare TTS returned no audio.")
        out = _transcode_to_wav(data, dest_path, suffix=".mp3")
        logger.info("Cloudflare TTS: %s voice %s (free allowance)", model, speaker)
        sp = max(0.75, min(1.35, float(speed)))
        if abs(sp - 1.0) > 0.03:
            out = _apply_speed(dest_path, sp)
        return out


def free_voice_chain() -> "LocalTTSProvider":
    """$0 voice: Gemini TTS (every free model) -> Cloudflare Aura (English) -> offline Piper."""
    return GeminiTTSProvider(fallback=CloudflareTTSProvider(fallback=PiperTTSProvider()))


PIPER_VOICES_DIR = Path(__file__).resolve().parent.parent / "assets" / "voices"


class PiperTTSProvider:
    """Offline CPU TTS (Piper, MIT). English: en_US-lessac; Arabic: ar_JO-kareem. Always free, lower quality."""

    name = "piper"

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        dest_path: Path,
        *,
        speed: float = 1.0,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[float, int]:
        clean = (text or "").strip()
        if not clean:
            raise VoiceoverError("Voiceover script cannot be empty.")
        model = PIPER_VOICES_DIR / ("ar_JO-kareem-medium.onnx" if voice.language == "ar" else "en_US-lessac-medium.onnx")
        if not model.is_file():
            raise VoiceoverError(f"Piper voice model missing: {model.name}")
        try:
            try:
                from piper_tts import PiperVoice, SynthesisConfig  # type: ignore[import-not-found]
            except ImportError:
                from piper import PiperVoice, SynthesisConfig  # type: ignore[import-not-found,no-redef]
        except ImportError as exc:
            raise VoiceoverError(f"Piper is not installed: {exc}") from exc
        pv = PiperVoice.load(str(model))
        cfg = SynthesisConfig(length_scale=1.0 / max(0.75, min(1.35, float(speed))))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            pv.synthesize_wav(clean, w, syn_config=cfg)
        return _write_wav_atomically(buf.getvalue(), dest_path)


def get_voiceover_provider(provider_name: str | None = None) -> LocalTTSProvider:
    """Pick the voiceover engine.

    Explicit names: "audar" (local CPU, slow), "openai_tts", "elevenlabs".
    Anything else ("auto", "local_tts", empty) selects the best configured engine:
    ElevenLabs via fal.ai (FAL_KEY) -> OpenAI TTS (OPENAI_API_KEY) -> local Audar.
    VOICEOVER_PROVIDER in .env overrides the automatic choice.
    """
    name = (provider_name or "").strip().lower()
    env_choice = os.getenv("VOICEOVER_PROVIDER", "").strip().lower()
    if name == "piper" or env_choice == "piper":
        return PiperTTSProvider()
    if free_mode() or name == "gemini_tts" or env_choice == "gemini_tts":
        # $0 path: Gemini free tier, then Cloudflare's free allowance, then offline Piper.
        return free_voice_chain()
    has_openai = bool(os.getenv("OPENAI_API_KEY", "").strip())
    openai_fallback: LocalTTSProvider | None = OpenAITTSProvider() if has_openai else None
    if name == "audar":
        return AudarTTSProvider()
    if name == "openai_tts":
        return OpenAITTSProvider()
    if name == "elevenlabs":
        return FalElevenLabsTTSProvider(fallback=openai_fallback)

    if env_choice == "audar":
        return AudarTTSProvider()
    if env_choice == "openai_tts" and has_openai:
        return OpenAITTSProvider()
    if os.getenv("FAL_KEY", "").strip() and env_choice in ("", "auto", "elevenlabs"):
        return FalElevenLabsTTSProvider(fallback=openai_fallback)
    if has_openai:
        return OpenAITTSProvider()
    return AudarTTSProvider()
