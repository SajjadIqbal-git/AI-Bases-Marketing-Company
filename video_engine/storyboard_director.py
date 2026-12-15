"""Phase 3 Intelligent Storyboard Director.

Transforms a company profile and natural-language marketing brief into a cohesive
multi-beat commercial storyboard with scene sequencing, industry environments,
role-appropriate characters, camera movements, narration, transitions, and
strict tenant-isolated branding.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from video_engine.scene_director import cast_characters_for_scene, detect_culture, select_environment

logger = logging.getLogger("postroom.video_engine.storyboard_director")
_REPO_ROOT = Path(__file__).resolve().parent.parent

CAMERA_MOVES = ("establishing_push_in", "medium_track_right", "close_focus_orbit", "wide_pull_back")
TRANSITIONS = ("fade_in", "crossfade_smooth", "slide_glass", "crossfade_to_endcard")


@dataclass
class BrandPalette:
    company_name: str
    website: str
    tagline: str
    primary: tuple[int, int, int]
    secondary: tuple[int, int, int]
    accent: tuple[int, int, int]
    logo_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StoryboardBeat:
    index: int
    beat_type: str        # "hook" | "context" | "solution" | "cta"
    label: str
    headline: str
    subtext: str
    narration: str
    start: float
    end: float
    duration: float
    environment: str
    shot: str             # "wide" | "medium" | "close"
    camera_move: str
    transition: str
    kpi_bars: tuple[float, ...]
    characters: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CommercialStoryboard:
    company_name: str
    industry: str
    culture: str
    language: str
    duration: float
    objective: str
    target_audience: str
    palette: BrandPalette
    beats: list[StoryboardBeat] = field(default_factory=list)
    full_script: str = ""
    music_cue: str = "corporate_ambient_ducked"

    def to_dict(self) -> dict[str, Any]:
        return {
            "company_name": self.company_name,
            "industry": self.industry,
            "culture": self.culture,
            "language": self.language,
            "duration": self.duration,
            "objective": self.objective,
            "target_audience": self.target_audience,
            "palette": self.palette.to_dict(),
            "beats": [b.to_dict() for b in self.beats],
            "full_script": self.full_script,
            "music_cue": self.music_cue,
        }


def _hex_to_rgb(value: str, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    s = (value or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            return fallback
    return fallback


def _sanitize_website(raw: str) -> str:
    """Return a clean, display-safe website host/path, or '' if missing or an email address."""
    s = (raw or "").strip()
    if not s:
        return ""
    s = s.removeprefix("https://").removeprefix("http://").strip().strip("/")
    # Reject email addresses (including malformed 'https://user@domain' values), spaces, or invalid hosts.
    if not s or "@" in s or any(ch.isspace() for ch in s):
        return ""
    host = s.split("/", 1)[0].split(":", 1)[0]
    if "." not in host or host.startswith(".") or host.endswith("."):
        return ""
    return s


def _trim_words(text: str, max_chars: int) -> str:
    """Shorten text on a word boundary without cutting words in half."""
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    cut = clean[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{cut}…" if cut else clean[:max_chars]


def _resolve_existing_logo(raw_path: str) -> str:
    s = (raw_path or "").strip()
    if not s:
        return ""
    p = Path(s)
    if p.is_file():
        return str(p.resolve())
    if not p.is_absolute():
        candidate = (_REPO_ROOT / p).resolve()
        try:
            if candidate.is_relative_to(_REPO_ROOT) and candidate.is_file():
                return str(candidate)
        except (ValueError, OSError):
            return ""
    return ""


def _lookup_company_logo_asset(company_id: Any) -> str:
    """Fetch active tenant logo from company_brand_assets. Strictly tenant-scoped; never falls back."""
    if company_id is None or str(company_id).strip() == "":
        return ""
    try:
        cid = int(company_id)
    except (TypeError, ValueError):
        return ""
    try:
        import db

        asset = db.get_active_brand_asset(cid, "logo")
        if not asset or int(asset.get("company_id", -1)) != cid:
            return ""
        return _resolve_existing_logo(str(asset.get("storage_key") or ""))
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not resolve active logo asset for company_id=%s: %s", company_id, exc)
        return ""


def resolve_brand_palette(
    company: dict[str, Any] | None,
    *,
    locked_tagline: str = "",
) -> BrandPalette:
    """Resolve brand palette strictly from the supplied company dict (zero cross-tenant defaults)."""
    c = company or {}
    name = str(c.get("company_name") or "Your Brand").strip()
    website = _sanitize_website(str(c.get("website") or ""))
    tagline = (locked_tagline or "").strip() or str(c.get("tagline") or "").strip() or "Excellence You Can Trust."
    logo_path = _resolve_existing_logo(str(c.get("logo_path") or ""))
    if not logo_path:
        logo_path = _lookup_company_logo_asset(c.get("id"))

    primary = _hex_to_rgb(str(c.get("primary_color") or ""), (11, 56, 66))
    secondary = _hex_to_rgb(str(c.get("secondary_color") or ""), (16, 38, 62))
    accent = _hex_to_rgb(str(c.get("accent_color") or ""), (46, 196, 212))
    return BrandPalette(
        company_name=name,
        website=website,
        tagline=tagline,
        primary=primary,
        secondary=secondary,
        accent=accent,
        logo_path=logo_path,
    )


def _detect_language(text: str, explicit: str | None = None) -> str:
    if explicit in ("en", "ar"):
        return explicit
    if any("\u0600" <= ch <= "\u06FF" for ch in (text or "")):
        return "ar"
    return "en"


def build_commercial_storyboard(
    company: dict[str, Any] | None,
    brief: str,
    *,
    duration: float = 12.0,
    language: str | None = None,
    objective: str = "brand_awareness",
    locked_voiceover: str = "",
    locked_tagline: str = "",
) -> CommercialStoryboard:
    """Create a complete 4-beat narrative commercial storyboard."""
    c = company or {}
    palette = resolve_brand_palette(c, locked_tagline=locked_tagline)
    combined = f"{c.get('company_name') or ''} {c.get('what_they_do') or ''} {c.get('industry') or ''} {brief}"
    culture = detect_culture(combined)
    env = select_environment(combined, culture=culture)
    lang = _detect_language(brief, explicit=language)
    industry = str(c.get("industry") or env.replace("_", " ").title()).strip()
    audience = str(c.get("audience") or "Business leaders and decision-makers").strip()
    services = str(c.get("what_they_do") or "Professional solutions tailored to your needs.").strip()

    target = max(6.0, float(duration))
    # Weighted 4-beat commercial arc: 22% hook, 26% context, 28% solution, 24% CTA
    weights = (0.22, 0.26, 0.28, 0.24)
    durs = [round(target * w, 2) for w in weights]
    durs[-1] = round(target - sum(durs[:-1]), 2)

    if lang == "ar":
        beat_specs = [
            ("hook", "01", palette.company_name, services[:70], f"{palette.company_name}. جودة واحترافية."),
            ("context", "02", "فهم التحديات", "حلول عملية مصممة لاحتياجات سوقكم.", "نفهم احتياجات أعمالكم بدقة."),
            ("solution", "03", "خدمات متكاملة", "منهجية واضحة ونتائج موثوقة.", "نقدم خدمات احترافية لدعم نموكم."),
            ("cta", "CTA", palette.company_name, palette.tagline, palette.tagline),
        ]
    else:
        short_svc = _trim_words(services.split(".")[0], 64)
        short_aud = _trim_words(audience, 48).rstrip(".")
        beat_specs = [
            ("hook", "01", palette.company_name, short_svc, f"{palette.company_name}."),
            ("context", "02", "Built for Precision", f"Trusted support for {short_aud}.", "Clarity drives confident decisions."),
            ("solution", "03", "Core Capabilities", short_svc, "Structured execution built for growth."),
            ("cta", "CTA", palette.company_name, palette.tagline, palette.tagline),
        ]

    shots = ("wide", "medium", "close", "wide")
    kpis = ((0.35, 0.52, 0.68, 0.80), (0.42, 0.60, 0.74, 0.88), (0.48, 0.66, 0.82, 0.96), (0.55, 0.72, 0.86, 1.0))

    beats: list[StoryboardBeat] = []
    cursor = 0.0
    for i, (btype, lbl, hl, sub, narr) in enumerate(beat_specs):
        dur = durs[i]
        end = round(cursor + dur, 2)
        chars, _note = cast_characters_for_scene(env, culture, i)
        beats.append(StoryboardBeat(
            index=i,
            beat_type=btype,
            label=lbl,
            headline=hl,
            subtext=sub,
            narration=narr,
            start=round(cursor, 2),
            end=end,
            duration=dur,
            environment=env,
            shot=shots[i],
            camera_move=CAMERA_MOVES[i],
            transition=TRANSITIONS[i],
            kpi_bars=kpis[i],
            characters=[ch.to_dict() for ch in chars],
        ))
        cursor = end

    locked_vo = (locked_voiceover or "").strip()
    full_script = locked_vo if locked_vo else " ".join(b.narration for b in beats if b.narration.strip())
    return CommercialStoryboard(
        company_name=palette.company_name,
        industry=industry,
        culture=culture,
        language=lang,
        duration=round(sum(b.duration for b in beats), 2),
        objective=objective,
        target_audience=audience,
        palette=palette,
        beats=beats,
        full_script=full_script,
    )
