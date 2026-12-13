"""Presenter personas: one source of truth for a presenter's look, age, and matching voice.

The talking-avatar pipeline previously generated one fixed presenter per company and paired it with a
generic male/female voice. That produced mismatches (a mature executive speaking with a young voice, a
male face with a female voice when a source draft was used). A persona ties together:

* the portrait prompt (gender, age, attire, setting),
* the ElevenLabs voice (via fal.ai) chosen for that gender/age,
* the OpenAI TTS fallback voice plus age/tone "instructions",
* the avatar motion prompt (gestures, energy) that suits that age.
"""

from __future__ import annotations

from dataclasses import dataclass

AGE_GROUPS: tuple[str, ...] = ("young", "middle", "senior")
GENDERS: tuple[str, ...] = ("male", "female")


@dataclass(frozen=True)
class PresenterPersona:
    gender: str
    age_group: str
    age_phrase: str
    look: str
    elevenlabs_voice: str
    openai_voice: str
    voice_instructions: str
    motion: str

    @property
    def key(self) -> str:
        return f"{self.gender}_{self.age_group}"


# ElevenLabs premade voices exposed by fal-ai/elevenlabs/tts/multilingual-v2 (names verified on fal's schema).
# Age/gender mapping follows the ElevenLabs premade-voice library labels; override any of them with
# PRESENTER_VOICE_<GENDER>_<AGE>=<VoiceName> in .env if your account prefers different voices.
_PERSONAS: dict[tuple[str, str], PresenterPersona] = {
    ("male", "young"): PresenterPersona(
        gender="male",
        age_group="young",
        age_phrase="in his late twenties, youthful clean-shaven or lightly trimmed beard",
        look="crisp white thobe and red-and-white shemagh with black agal",
        elevenlabs_voice="Liam",
        openai_voice="ash",
        voice_instructions=(
            "Voice of a confident Saudi professional in his late twenties. Energetic, bright, modern, "
            "friendly yet credible. Natural pacing with clear articulation."
        ),
        motion=(
            "energetic but professional delivery, open-palm hand gestures that emphasise key words, "
            "lively facial expressions, natural blinking, slight head tilts and nods"
        ),
    ),
    ("male", "middle"): PresenterPersona(
        gender="male",
        age_group="middle",
        age_phrase="in his mid forties, well-groomed dark beard with a few grey strands",
        look="crisp white thobe and red-and-white shemagh with black agal",
        elevenlabs_voice="Brian",
        openai_voice="onyx",
        voice_instructions=(
            "Voice of an experienced Saudi executive in his mid forties. Warm, deep, assured and "
            "trustworthy. Measured pace, calm authority, no rush."
        ),
        motion=(
            "assured executive delivery, measured purposeful hand gestures at chest level, steady eye "
            "contact, natural blinking, subtle nods and upper-body movement"
        ),
    ),
    ("male", "senior"): PresenterPersona(
        gender="male",
        age_group="senior",
        age_phrase="in his early sixties, distinguished neatly trimmed grey beard and grey eyebrows",
        look="elegant white thobe with a dark bisht over it and red-and-white shemagh with black agal",
        elevenlabs_voice="Bill",
        openai_voice="onyx",
        voice_instructions=(
            "Voice of a respected senior Saudi chairman in his early sixties. Deep, slightly gravelly, "
            "wise and reassuring. Slow, deliberate pacing with gravitas."
        ),
        motion=(
            "calm dignified delivery, slow deliberate hand gestures, gentle nods, warm wise expression, "
            "natural blinking, minimal but natural upper-body movement"
        ),
    ),
    ("female", "young"): PresenterPersona(
        gender="female",
        age_group="young",
        age_phrase="in her late twenties",
        look="elegant black abaya with a neatly wrapped modest hijab, face fully visible",
        elevenlabs_voice="Jessica",
        openai_voice="coral",
        voice_instructions=(
            "Voice of a confident young Saudi professional woman in her late twenties. Bright, warm, "
            "articulate and upbeat while remaining credible."
        ),
        motion=(
            "warm engaging delivery, expressive open-palm hand gestures, bright smile between phrases, "
            "natural blinking, slight head tilts"
        ),
    ),
    ("female", "middle"): PresenterPersona(
        gender="female",
        age_group="middle",
        age_phrase="in her mid forties",
        look="elegant black abaya with refined embroidery and a modest hijab, face fully visible",
        elevenlabs_voice="Alice",
        openai_voice="sage",
        voice_instructions=(
            "Voice of an accomplished Saudi businesswoman in her mid forties. Composed, confident, "
            "polished and reassuring. Measured, clear pacing."
        ),
        motion=(
            "poised executive delivery, controlled purposeful hand gestures, steady eye contact, "
            "natural blinking, subtle nods"
        ),
    ),
    ("female", "senior"): PresenterPersona(
        gender="female",
        age_group="senior",
        age_phrase="in her early sixties, graceful mature features",
        look="dignified black abaya and modest hijab, face fully visible",
        elevenlabs_voice="Lily",
        openai_voice="shimmer",
        voice_instructions=(
            "Voice of a respected senior Saudi businesswoman in her early sixties. Mature, warm, calm "
            "and wise. Unhurried, deliberate pacing."
        ),
        motion=(
            "calm graceful delivery, gentle deliberate hand gestures, warm reassuring expression, "
            "natural blinking, gentle nods"
        ),
    ),
}


def normalize_gender(value: str | None, default: str = "male") -> str:
    v = (value or "").strip().lower()
    return v if v in GENDERS else default


def normalize_age_group(value: str | None, default: str = "middle") -> str:
    v = (value or "").strip().lower()
    aliases = {
        "youth": "young",
        "younger": "young",
        "adult": "middle",
        "mature": "middle",
        "middle_aged": "middle",
        "middle-aged": "middle",
        "old": "senior",
        "older": "senior",
        "elder": "senior",
    }
    v = aliases.get(v, v)
    return v if v in AGE_GROUPS else default


def resolve_persona(gender: str | None = None, age_group: str | None = None) -> PresenterPersona:
    import os

    g = normalize_gender(gender)
    a = normalize_age_group(age_group)
    base = _PERSONAS[(g, a)]
    override = os.getenv(f"PRESENTER_VOICE_{g.upper()}_{a.upper()}", "").strip()
    if override:
        from dataclasses import replace

        return replace(base, elevenlabs_voice=override)
    return base


def portrait_prompt(persona: PresenterPersona, *, company_name: str, animated: bool = False) -> str:
    """Photoreal (or stylised) waist-up presenter prompt tuned for lip-sync avatar models."""
    subject = "Saudi businessman" if persona.gender == "male" else "Saudi businesswoman"
    if animated:
        style = f"High-quality stylised 3D animated {subject} character {persona.age_phrase}, Pixar-like finish"
    else:
        style = (
            f"Ultra-realistic professional photograph of a {subject} {persona.age_phrase}, natural skin "
            "texture with pores, true-to-life proportions, shot on a full-frame cinema camera, 50mm lens, "
            "shallow depth of field"
        )
    return (
        f"{style}, wearing {persona.look}, seated or standing in a modern premium Riyadh office with a "
        "softly blurred city skyline behind. Waist-up framing, centred, looking directly into the camera "
        "with a natural relaxed expression and closed lips, face and mouth unobstructed and evenly lit, "
        "both hands relaxed and visible at chest/waist level ready to gesture. Soft key light, gentle rim "
        f"light, professional broadcast look, representing {company_name}. "
        "No text, no logos, no watermarks, no microphone in front of the face."
    )


_PERSONALITY_MOTION = {
    "authoritative": "confident upright posture, firm deliberate gestures that punctuate key points",
    "professional": "composed posture, clear purposeful gestures",
    "warm": "warm genuine smile, open welcoming gestures, gentle head tilts",
    "friendly": "relaxed friendly smile, casual open-palm gestures, easy nods",
    "energetic": "lively animated gestures, expressive eyebrows, upbeat energy and frequent smiles",
    "calm": "calm steady presence, slow soft gestures, reassuring expression",
    "premium": "poised elegant composure, minimal graceful gestures",
    "inspiring": "passionate conviction, gestures that open outward on the big idea, bright engaged eyes",
}


def avatar_motion_prompt(persona: PresenterPersona, *, personality: str = "") -> str:
    extra = _PERSONALITY_MOTION.get((personality or "").strip().lower(), "")
    style = f"{persona.motion}, {extra}" if extra else persona.motion
    return (
        f"A {persona.age_group}-aged {'man' if persona.gender == 'male' else 'woman'} presenter speaking "
        f"directly to camera with {style}. Accurate lip-sync to the speech, realistic mouth and "
        "jaw movement, natural breathing, stable camera, consistent identity and clothing throughout."
    )
