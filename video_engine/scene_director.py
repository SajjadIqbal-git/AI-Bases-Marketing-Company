"""Phase 2 Scene Director: industry-aware environments, cultural context, and multi-character casting.

Selects environments, multiple interacting characters, cultural outfits, and GLB vs
procedural assets directly from the user's brief and company context.
Never defaults every video to a Saudi office.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MODELS_DIR = Path(__file__).resolve().parent.parent / "assets" / "3d" / "models"
MANIFEST_PATH = MODELS_DIR / "MANIFEST.json"

SUPPORTED_ENVIRONMENTS: tuple[str, ...] = (
    "automotive_workshop",
    "hospital",
    "airport",
    "office",
    "boardroom",
    "financial_institution",
    "hotel",
    "restaurant",
    "retail_store",
    "construction_site",
    "international_hq",
)

_ENV_KEYWORDS: dict[str, tuple[str, ...]] = {
    "automotive_workshop": ("automotive", "car", "cars", "garage", "mechanic", "workshop", "auto", "vehicle", "tire", "engine", "repair", "service bay", "oil change"),
    "hospital": ("hospital", "clinic", "medical", "doctor", "nurse", "patient", "healthcare", "pharmacy", "dental"),
    "airport": ("airport", "terminal", "flight", "airline", "aviation", "runway", "boarding", "plane"),
    "hotel": ("hotel", "hospitality", "resort", "lobby", "concierge", "suite", "reception"),
    "restaurant": ("restaurant", "cafe", "dining", "chef", "kitchen", "coffee", "bakery", "menu"),
    "retail_store": ("retail", "shop", "store", "boutique", "mall", "checkout", "pos", "showroom", "supermarket"),
    "construction_site": ("construction", "building site", "crane", "contractor", "engineering", "helmet", "scaffold", "infrastructure"),
    "boardroom": ("boardroom", "conference room", "executive meeting", "board meeting"),
    "financial_institution": ("bank", "banking", "accounting", "audit", "cpa", "financial advisory", "finance", "tax", "ledger"),
    "international_hq": ("international", "global", "london", "new york", "singapore", "europe", "tokyo", "worldwide", "multinational"),
    "office": ("office", "workspace", "desk", "laptop", "corporate", "startup", "software"),
}


@dataclass(frozen=True)
class CharacterSlot:
    continuity_id: str
    preset: str
    role: str
    culture: str
    gender: str
    outfit: str
    x: float
    z: float
    face_x: float
    face_z: float
    gesture: str
    glb_path: str | None = None
    asset_source: str = "procedural"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DirectedScene:
    index: int
    environment: str
    environment_glb: str | None
    environment_source: str
    culture: str
    shot: str
    duration: float
    start: float
    end: float
    characters: list[CharacterSlot] = field(default_factory=list)
    interaction_note: str = ""
    headline: str = ""
    subtitle: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["characters"] = [c.to_dict() for c in self.characters]
        return d


def load_manifest() -> dict[str, Any]:
    if MANIFEST_PATH.is_file():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"characters": [], "environments": []}


def _resolve_glb(kind: str, asset_id: str) -> str | None:
    candidate = MODELS_DIR / kind / f"{asset_id}.glb"
    if candidate.is_file():
        return f"models/{kind}/{asset_id}.glb"
    return None


def detect_culture(text: str) -> str:
    raw = text or ""
    low = raw.lower()
    if re.search(r"\b(saudi|riyadh|kafd|jeddah|dammam|ksa|zatca|socpa|vision 2030|thobe|shemagh|ghutra|abaya)\b", low):
        return "saudi"
    if any(w in raw for w in ("الرياض", "السعودية", "جدة", "الدمام", "المملكة")):
        return "saudi"
    if re.search(r"\b(uae|dubai|abu dhabi|emirati)\b", low):
        return "uae"
    if re.search(r"\b(london|new york|tokyo|paris|berlin|singapore|europe|global|international|multinational)\b", low):
        return "international"
    return "international"


def select_environment(text: str, *, culture: str = "international", previous: str | None = None) -> str:
    low = (text or "").lower()
    scores: dict[str, int] = {}
    for env, vocab in _ENV_KEYWORDS.items():
        scores[env] = sum(1 for kw in vocab if kw in low)
    best = max(scores.values()) if scores else 0
    if best == 0:
        if previous:
            return previous
        return "international_hq" if culture == "international" else "office"
    tied = [e for e, s in scores.items() if s == best]
    if previous in tied:
        return previous
    # Prefer the most specific industry environment on ties
    for env in (
        "automotive_workshop", "hospital", "airport", "construction_site",
        "hotel", "restaurant", "retail_store", "boardroom",
        "financial_institution", "international_hq", "office",
    ):
        if env in tied:
            return env
    return "office"


def _make_slot(
    continuity_id: str,
    preset: str,
    role: str,
    culture: str,
    gender: str,
    outfit: str,
    x: float,
    z: float,
    face_x: float,
    face_z: float,
    gesture: str,
) -> CharacterSlot:
    glb = _resolve_glb("characters", preset)
    return CharacterSlot(
        continuity_id=continuity_id,
        preset=preset,
        role=role,
        culture=culture,
        gender=gender,
        outfit=outfit,
        x=round(x, 2),
        z=round(z, 2),
        face_x=round(face_x, 2),
        face_z=round(face_z, 2),
        gesture=gesture,
        glb_path=glb,
        asset_source="glb" if glb else "procedural",
    )


def cast_characters_for_scene(env: str, culture: str, scene_index: int) -> tuple[list[CharacterSlot], str]:
    """Cast 2 interacting role-appropriate characters per scene with continuity IDs."""
    is_saudi = culture in ("saudi", "uae")

    if env == "automotive_workshop":
        cust_preset = "saudi_male_thobe_shemagh" if is_saudi else "intl_male_suit"
        cust_outfit = "thobe_shemagh" if is_saudi else "casual_suit"
        return [
            _make_slot("lead_mechanic", "mechanic_coverall", "technician", "neutral", "male", "coverall", -0.85, 0.25, 0.85, 0.25, "point"),
            _make_slot("service_client", cust_preset, "client", culture, "male", cust_outfit, 0.85, 0.35, -0.85, 0.25, "explain" if scene_index % 2 else "wave"),
        ], "Technician points out vehicle inspection findings to the customer."

    if env in ("financial_institution", "boardroom", "office"):
        if is_saudi:
            return [
                _make_slot("saudi_advisor", "saudi_male_thobe_shemagh", "advisor", "saudi", "male", "thobe_shemagh", -0.78, 0.2, 0.78, 0.2, "present" if scene_index % 2 == 0 else "explain"),
                _make_slot("saudi_consultant", "saudi_female_abaya_navy", "consultant", "saudi", "female", "abaya_navy", 0.78, 0.2, -0.78, 0.2, "count" if scene_index % 2 == 0 else "point"),
            ], "Saudi male advisor and female financial consultant collaborate over financial insights."
        return [
            _make_slot("exec_lead", "intl_male_suit", "executive", "international", "male", "suit_navy", -0.78, 0.2, 0.78, 0.2, "present"),
            _make_slot("strategy_lead", "intl_female_blazer", "consultant", "international", "female", "blazer_slate", 0.78, 0.2, -0.78, 0.2, "explain"),
        ], "International male and female executives discuss corporate strategy."

    if env == "international_hq":
        return [
            _make_slot("global_director", "intl_male_suit", "director", "international", "male", "suit_navy", -0.80, 0.2, 0.80, 0.2, "welcome" if scene_index == 0 else "present"),
            _make_slot("global_partner", "intl_female_blazer", "partner", "international", "female", "blazer_slate", 0.80, 0.2, -0.80, 0.2, "explain"),
        ], "Global leadership team welcomes partners and reviews international expansion."

    if env == "hospital":
        return [
            _make_slot("physician", "intl_female_blazer" if not is_saudi else "saudi_female_abaya_navy", "doctor", culture, "female", "clinical_coat", -0.75, 0.2, 0.75, 0.2, "explain"),
            _make_slot("patient_visitor", "saudi_male_thobe_ghutra" if is_saudi else "intl_male_suit", "visitor", culture, "male", "thobe_ghutra" if is_saudi else "suit_navy", 0.75, 0.2, -0.75, 0.2, "wave"),
        ], "Medical professional consults with a visitor in a clean clinical atrium."

    if env == "construction_site":
        return [
            _make_slot("site_engineer", "mechanic_coverall", "engineer", culture, "male", "safety_vest", -0.82, 0.25, 0.82, 0.25, "point"),
            _make_slot("project_owner", "saudi_male_thobe_ghutra" if is_saudi else "intl_male_suit", "owner", culture, "male", "thobe_ghutra" if is_saudi else "suit_navy", 0.82, 0.25, -0.82, 0.25, "explain"),
        ], "Site engineer reviews structural progress with the project owner."

    # Default multi-character pair for hotel / restaurant / retail_store / airport
    c1 = "saudi_male_thobe_shemagh" if is_saudi else "intl_male_suit"
    c2 = "saudi_female_abaya_navy" if is_saudi else "intl_female_blazer"
    return [
        _make_slot("host", c1, "host", culture, "male", "thobe_shemagh" if is_saudi else "suit_navy", -0.78, 0.2, 0.78, 0.2, "welcome"),
        _make_slot("guest", c2, "guest", culture, "female", "abaya_navy" if is_saudi else "blazer_slate", 0.78, 0.2, -0.78, 0.2, "explain"),
    ], f"Two interacting professionals in a {env.replace('_', ' ')} setting."


def direct_video(
    brief: str,
    *,
    scenes_text: list[str] | None = None,
    duration: float = 12.0,
    headlines: list[str] | None = None,
) -> dict[str, Any]:
    """Produce a full multi-character, industry-aware direction plan for the 3D engine."""
    culture = detect_culture(brief)
    items = scenes_text if scenes_text else [brief, brief]
    n = len(items)
    base_d = round(duration / max(1, n), 2)
    directed: list[DirectedScene] = []
    cursor = 0.0
    prev_env: str | None = None
    for i, txt in enumerate(items):
        env = select_environment(f"{brief} {txt}", culture=culture, previous=prev_env)
        prev_env = env
        env_glb = _resolve_glb("environments", env)
        dur = base_d if i < n - 1 else round(duration - cursor, 2)
        chars, note = cast_characters_for_scene(env, culture, i)
        shot = ("wide", "medium", "close")[i % 3]
        hl = headlines[i] if headlines and i < len(headlines) else env.replace("_", " ").title()
        directed.append(DirectedScene(
            index=i,
            environment=env,
            environment_glb=env_glb,
            environment_source="glb" if env_glb else "procedural",
            culture=culture,
            shot=shot,
            duration=dur,
            start=round(cursor, 2),
            end=round(cursor + dur, 2),
            characters=chars,
            interaction_note=note,
            headline=hl,
            subtitle=note,
        ))
        cursor = round(cursor + dur, 2)
    return {
        "culture": culture,
        "total_duration": round(duration, 2),
        "scene_count": len(directed),
        "any_glb_used": any(s.environment_source == "glb" or any(c.asset_source == "glb" for c in s.characters) for s in directed),
        "scenes": [s.to_dict() for s in directed],
    }
