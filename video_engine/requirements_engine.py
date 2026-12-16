"""Centralized Video Requirement Intelligence Engine.

Extracts structured campaign, visual, production, verbatim script, tagline, and
negative constraints from natural-language video descriptions, and detects
conflicts between explicit prompt instructions and UI selections.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Conflict:
    field: str
    prompt_value: Any
    ui_value: Any
    message: str
    resolution: str = "confirm_with_user"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VideoRequirements:
    campaign: str = ""
    objective: str = ""
    target_audience: str = ""
    platform: str = "linkedin"
    video_mode: str = "animated"
    animation_style: str = "anim_3d"
    duration: int = 40
    aspect_ratio: str = "16:9"
    resolution: str = "720p"
    scenes: list[dict[str, Any]] = field(default_factory=list)
    characters: list[str] = field(default_factory=list)
    voiceover: str = ""
    locked_voiceover: bool = False
    tagline: str = ""
    locked_tagline: bool = False
    subtitles: bool = True
    music: bool = True
    branding: dict[str, Any] = field(default_factory=dict)
    negative_constraints: list[str] = field(default_factory=list)
    caption_requirements: dict[str, Any] = field(default_factory=dict)
    thumbnail_requirements: dict[str, Any] = field(default_factory=dict)
    conflicts: list[Conflict] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["conflicts"] = [c.to_dict() for c in self.conflicts]
        return data


_NEGATIVE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("no_visible_faces", r"\b(no visible faces?|faces? (?:do not|don't) need to be visible|faceless|without face)\b"),
    ("no_lip_sync", r"\b(no lip[- ]?sync|lip[- ]?sync is not required|without lip[- ]?sync|no speaking animation)\b"),
    ("no_background_characters", r"\b(no background characters?|no extra people|alone in the frame)\b"),
    ("no_stock_footage", r"\b(no stock footage|without stock footage|no pixabay|no stock clips?)\b"),
    ("no_generic_office", r"\b(no generic office|avoid generic office)\b"),
    ("no_text_over_presenter", r"\b(no text over (?:the )?(?:presenter|character|body|face)|without covering (?:their|the) (?:bodies|body|face))\b"),
    ("no_distorted_logos", r"\b(no distorted logos?|keep (?:the )?logo intact|preserve (?:the )?logo)\b"),
    ("no_invented_certifications", r"\b(no invented certifications?|no fake awards|no unsupported claims?)\b"),
    ("no_unnecessary_transitions", r"\b(no unnecessary (?:scene )?transitions?|smooth minimal transitions?)\b"),
)

_VOICEOVER_RE = re.compile(
    r"(?:^|\n)\s*VOICEOVER\s*:\s*(.+?)(?=\n\s*(?:TAGLINE|SCENE\s+\d+|DURATION|STYLE|MUSIC|SUBTITLES|ASPECT|RESOLUTION)\s*:|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_VOICEOVER_INLINE_RE = re.compile(
    r"\bVOICEOVER\s*:\s*(?:\"([^\"]+)\"|'([^']+)'|(.+?))(?=\s+(?:TAGLINE|SCENE\s+\d+|DURATION|STYLE|MUSIC|SUBTITLES|ASPECT|RESOLUTION)\s*:|\n|\Z)",
    re.IGNORECASE,
)
_TAGLINE_RE = re.compile(r"(?:^|\n)\s*TAGLINE\s*:\s*([^\n]+)", re.IGNORECASE)
_TAGLINE_INLINE_RE = re.compile(
    r"\bTAGLINE\s*:\s*(?:\"([^\"]+)\"|'([^']+)'|([^\n]+?))(?=\s+(?:VOICEOVER|SCENE\s+\d+|DURATION|STYLE|MUSIC|SUBTITLES|ASPECT|RESOLUTION)\s*:|\n|\Z)",
    re.IGNORECASE,
)
_DURATION_LABEL_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*•]\s*)?(?:\*\*)?DURATION(?:\*\*)?\s*:\s*(\d{1,3})\s*(?:s|sec|secs|second|seconds)?",
    re.IGNORECASE,
)
_DURATION_PROSE_RE = re.compile(r"\b(\d{1,3})[- ]?(?:second|seconds|sec|secs)\b", re.IGNORECASE)
_SCENE_RE = re.compile(
    r"(?:^|\n)\s*(?:###?\s*)?SCENE\s+(\d+)\s*(?:[-–—]\s*[^(\n]+)?(?:\(([^)]*)\))?\s*:?\s*(.+?)(?=\n\s*(?:###?\s*)?(?:SCENE\s+\d+|VOICEOVER|TAGLINE|DURATION|STYLE|FINAL OUTPUT|###)\s*(?:[-–—:(]|\s)|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_STYLE_LABEL_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*•]\s*)?(?:\*\*)?(?:visual\s+mode|video\s+mode|rendering\s+mode|style)(?:\*\*)?\s*:\s*([^\n]+)",
    re.IGNORECASE,
)
_ASPECT_LABEL_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*•]\s*)?(?:\*\*)?aspect\s+ratio(?:\*\*)?\s*:\s*([^\n]+)",
    re.IGNORECASE,
)
_RESOLUTION_LABEL_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*•]\s*)?(?:\*\*)?resolution(?:\*\*)?\s*:\s*([^\n]+)",
    re.IGNORECASE,
)


def extract_negative_constraints(text: str) -> list[str]:
    low = (text or "").lower()
    return [name for name, pattern in _NEGATIVE_PATTERNS if re.search(pattern, low)]


def extract_locked_voiceover(text: str) -> tuple[str, bool]:
    """Return (exact_voiceover, is_locked). Never paraphrases or trims inner sentences."""
    src = text or ""
    m = _VOICEOVER_RE.search(src)
    if m:
        val = m.group(1).strip().strip('"').strip("'")
        # If inline TAGLINE: appeared on the same line as a start-of-line VOICEOVER:, stop before it
        val = re.split(r"\s+TAGLINE\s*:", val, maxsplit=1, flags=re.IGNORECASE)[0].strip().strip('"').strip("'")
        return val, bool(val)
    mi = _VOICEOVER_INLINE_RE.search(src)
    if mi:
        val = (mi.group(1) or mi.group(2) or mi.group(3) or "").strip().strip('"').strip("'")
        return val, bool(val)
    return "", False


def extract_locked_tagline(text: str) -> tuple[str, bool]:
    src = text or ""
    m = _TAGLINE_RE.search(src)
    if m:
        val = m.group(1).strip().strip('"').strip("'")
        val = re.split(r"\s+VOICEOVER\s*:", val, maxsplit=1, flags=re.IGNORECASE)[0].strip().strip('"').strip("'")
        return val, bool(val)
    mi = _TAGLINE_INLINE_RE.search(src)
    if mi:
        val = (mi.group(1) or mi.group(2) or mi.group(3) or "").strip().strip('"').strip("'")
        return val, bool(val)
    return "", False


def extract_scenes(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in _SCENE_RE.finditer(text or ""):
        out.append({
            "scene_number": int(m.group(1)),
            "timing_hint": (m.group(2) or "").strip(),
            "description": " ".join(m.group(3).split()),
        })
    return out


def _detect_prompt_duration(text: str) -> int | None:
    m = _DURATION_LABEL_RE.search(text or "")
    if m:
        val = int(m.group(1))
        return val if 5 <= val <= 180 else None
    m2 = _DURATION_PROSE_RE.search(text or "")
    if m2:
        val = int(m2.group(1))
        return val if 5 <= val <= 180 else None
    return None


def _detect_prompt_style(text: str) -> tuple[str | None, str | None]:
    """Infer explicit (video_mode, animation_style) only when strongly stated.

    Prioritizes explicit labeled directives (e.g. ``- Visual mode: Premium 3D animated video.``)
    over incidental prose mentions elsewhere in the brief.
    """
    m = _STYLE_LABEL_RE.search(text or "")
    has_label = m is not None
    sample = (m.group(1) if m else text or "").lower()
    if re.search(r"\b(glass_promo|glassmorphism|glass\s+morphism|translucent\s+glass|frosted\s+glass)\b", sample):
        return "glass_promo", ""
    if re.search(r"\b3d\s+motion\s+graphics?\b", sample):
        return "animated", "anim_3d_motion"
    if re.search(r"\b3d\s+corporate\s+explainer\b", sample):
        return "animated", "anim_3d_explainer"
    if re.search(r"\b(3d\s+animated|3d\s+animation|3d\s+character\s+animation|animated\s+corporate\s+story)\b", sample):
        return "animated", "anim_3d"
    if re.search(r"\b(2d\s+animated|2d\s+animation|2d\s+character\s+animation)\b", sample):
        return "animated", "anim_2d"
    if re.search(r"\btalking\s+presenter|talking\s+avatar|spokesperson\b", sample):
        return "talking_avatar", ""
    if re.search(
        r"(?<!no\s)(?<!not\s)(?<!than\s)\b(ultra[- ]?realistic|photorealistic|realistic\s+(?:ai\s+)?(?:cinematic\s+)?video|live[- ]action)\b",
        sample,
    ):
        # Do not let incidental "realistic" prose flip an explicit "3D animated" label.
        if has_label and "animat" in sample:
            return "animated", "anim_3d"
        return "realistic", ""
    return None, None


def _detect_prompt_aspect(text: str) -> str | None:
    m = _ASPECT_LABEL_RE.search(text or "")
    sample = (m.group(1) if m else text or "").lower()
    if "9:16" in sample or "vertical" in sample:
        return "9:16"
    if "16:9" in sample or "landscape" in sample or "widescreen" in sample:
        return "16:9"
    if "1:1" in sample or "square" in sample:
        return "1:1"
    return None


def _detect_prompt_resolution(text: str) -> str | None:
    m = _RESOLUTION_LABEL_RE.search(text or "")
    if not m:
        return None
    val = m.group(1).strip().rstrip(".")
    dim = re.search(r"(\d{3,4})\s*[x×]\s*(\d{3,4})", val)
    if dim:
        return f"{dim.group(1)}x{dim.group(2)}"
    p = re.search(r"\b(480p|720p|1080p|4k)\b", val, re.IGNORECASE)
    if p:
        return p.group(1).lower()
    return None


def _detect_characters(text: str) -> list[str]:
    low = (text or "").lower()
    chars: list[str] = []
    if re.search(r"\b(saudi\s+)?male\b|\bman\b|\bthobe\b|\bshemagh\b|\bghutra\b", low):
        chars.append("saudi_male_advisor" if "saudi" in low else "male_professional")
    if re.search(r"\b(saudi\s+)?female\b|\bwoman\b|\babaya\b|\bhijab\b", low):
        chars.append("saudi_female_consultant" if "saudi" in low else "female_professional")
    if re.search(r"\bteam\b|\bexecutives\b|\bcolleagues\b", low):
        chars.append("executive_team")
    return chars


def extract_video_requirements(
    description: str,
    *,
    company: dict[str, Any] | None = None,
    platform: str = "linkedin",
    ui_video_mode: str = "animated",
    ui_animation_style: str = "anim_3d",
    ui_duration: int = 40,
    ui_aspect_ratio: str = "16:9",
    ui_resolution: str = "720p",
    ui_subtitles: bool = True,
    ui_music: bool = True,
) -> VideoRequirements:
    """Build a validated VideoRequirements object and detect prompt-vs-UI conflicts."""
    text = (description or "").strip()
    c = company or {}

    voiceover, locked_vo = extract_locked_voiceover(text)
    tagline, locked_tag = extract_locked_tagline(text)
    scenes = extract_scenes(text)
    negatives = extract_negative_constraints(text)
    characters = _detect_characters(text)

    prompt_dur = _detect_prompt_duration(text)
    prompt_mode, prompt_anim = _detect_prompt_style(text)
    prompt_aspect = _detect_prompt_aspect(text)

    conflicts: list[Conflict] = []
    if prompt_dur is not None and prompt_dur != int(ui_duration):
        conflicts.append(Conflict(
            field="duration",
            prompt_value=prompt_dur,
            ui_value=int(ui_duration),
            message=f"Description requests {prompt_dur}s, while UI is set to {ui_duration}s.",
        ))
    if prompt_mode is not None and prompt_mode != ui_video_mode:
        conflicts.append(Conflict(
            field="video_mode",
            prompt_value=prompt_mode,
            ui_value=ui_video_mode,
            message=f"Description requests '{prompt_mode}' mode, while UI is set to '{ui_video_mode}'.",
        ))
    if prompt_anim and prompt_mode == "animated" and ui_video_mode == "animated" and prompt_anim != ui_animation_style:
        conflicts.append(Conflict(
            field="animation_style",
            prompt_value=prompt_anim,
            ui_value=ui_animation_style,
            message=f"Description requests '{prompt_anim}', while UI is set to '{ui_animation_style}'.",
        ))
    if prompt_aspect is not None and prompt_aspect != ui_aspect_ratio:
        conflicts.append(Conflict(
            field="aspect_ratio",
            prompt_value=prompt_aspect,
            ui_value=ui_aspect_ratio,
            message=f"Description requests {prompt_aspect}, while UI is set to {ui_aspect_ratio}.",
        ))

    # Priority: explicit prompt mandatory instruction > UI selection > brand default.
    # Keep explicit UI commercial_3d selection when the brief merely describes "3D animated" content.
    if ui_video_mode == "commercial_3d" and prompt_mode in ("animated", "3d", None):
        effective_mode = "commercial_3d"
        effective_anim = ""
    else:
        effective_mode = prompt_mode or ui_video_mode
        effective_anim = prompt_anim if prompt_mode == "animated" and prompt_anim else (
            ui_animation_style if effective_mode == "animated" else ""
        )
    effective_dur = prompt_dur if prompt_dur is not None else int(ui_duration)
    effective_aspect = prompt_aspect or ui_aspect_ratio
    effective_resolution = _detect_prompt_resolution(text) or ui_resolution

    return VideoRequirements(
        campaign=str(c.get("company_name") or "").strip(),
        objective=text[:180],
        target_audience=str(c.get("audience") or "").strip(),
        platform=(platform or "linkedin").lower(),
        video_mode=effective_mode,
        animation_style=effective_anim,
        duration=effective_dur,
        aspect_ratio=effective_aspect,
        resolution=effective_resolution,
        scenes=scenes,
        characters=characters,
        voiceover=voiceover,
        locked_voiceover=locked_vo,
        tagline=tagline,
        locked_tagline=locked_tag,
        subtitles=ui_subtitles,
        music=ui_music,
        branding={
            "company_name": str(c.get("company_name") or "").strip(),
            "website": str(c.get("website") or "").strip(),
            "colors": str(c.get("brand_colors") or "").strip(),
            "logo_path": str(c.get("logo_path") or "").strip(),
        },
        negative_constraints=negatives,
        caption_requirements={"platform": (platform or "linkedin").lower(), "no_prompt_leak": True},
        thumbnail_requirements={"include_logo": True, "avoid_mid_sentence_subtitle": True},
        conflicts=conflicts,
    )
