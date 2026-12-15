"""Tenant-scoped Character Planning Service.

Retrieves approved character profiles, active approved versions, and reference
assets for storyboard planning, while honestly reporting identity-consistency
limitations for each renderer/provider.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import db


@dataclass
class CharacterBrief:
    character_id: int
    company_id: int
    project_id: int | None
    name: str
    role: str
    gender: str
    cultural_context: str
    personality: str
    voice_config: dict[str, Any] = field(default_factory=dict)
    restrictions: dict[str, Any] = field(default_factory=dict)
    version_id: int | None = None
    version_number: int | None = None
    version_approved: bool = False
    appearance_description: str = ""
    clothing: dict[str, Any] = field(default_factory=dict)
    accessories: dict[str, Any] = field(default_factory=dict)
    dialogue_style: str = ""
    reference_assets: list[dict[str, Any]] = field(default_factory=list)
    consistency_guarantee: str = "partial"   # "strong" | "partial" | "limited"
    consistency_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _loads_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def _provider_consistency(video_mode: str, has_custom_glb: bool = False) -> tuple[str, str]:
    mode = (video_mode or "").lower()
    if mode in ("3d", "anim_3d"):
        if has_custom_glb:
            return "strong", "Custom rigged .glb model provides repeatable 3D identity across scenes."
        return (
            "partial",
            "Procedural Three.js presets preserve outfit/silhouette continuity, not unique facial identity.",
        )
    if mode in ("2d", "anim_2d"):
        return "partial", "Procedural 2D rigs keep consistent outfit/style across scenes."
    if mode == "glass_promo":
        return "limited", "Glassmorphism promo is typography/graphics-led and does not guarantee persistent character likeness."
    if mode == "realistic":
        return (
            "limited",
            "Free-mode stock/still generation cannot guarantee pixel-identical human identity across separate scenes.",
        )
    if mode in ("talking_avatar", "talking_presenter"):
        return "partial", "Identity consistency depends on the configured paid presenter provider and source portrait."
    return "limited", f"Exact identity consistency is not guaranteed for mode '{video_mode}'."


def get_character_brief(
    company_id: int,
    character_id: int,
    *,
    video_mode: str = "3d",
    has_custom_glb: bool = False,
) -> CharacterBrief:
    """Load one tenant-owned character with its approved active version and reference assets."""
    row = db.get_character(int(character_id), int(company_id))
    if not row:
        raise ValueError(f"Character {character_id} does not belong to company {company_id}.")

    versions = db.list_character_versions(int(company_id), int(character_id))
    chosen = None
    active_vid = row.get("active_version_id")
    if active_vid is not None:
        chosen = next((v for v in versions if int(v["id"]) == int(active_vid) and v.get("approved")), None)
    if chosen is None:
        chosen = next((v for v in versions if v.get("approved")), None)

    assets = db.list_character_assets(int(company_id), int(character_id))
    if chosen is not None:
        ver_id = int(chosen["id"])
        # Keep assets tied to this approved version or unversioned general references.
        ref_assets = [
            {
                "id": a["id"],
                "view_type": a["view_type"],
                "storage_key": a["storage_key"],
                "version_id": a["version_id"],
            }
            for a in assets
            if a.get("version_id") is None or int(a["version_id"]) == ver_id
        ]
    else:
        ref_assets = [
            {
                "id": a["id"],
                "view_type": a["view_type"],
                "storage_key": a["storage_key"],
                "version_id": a["version_id"],
            }
            for a in assets
        ]

    guarantee, note = _provider_consistency(video_mode, has_custom_glb=has_custom_glb)
    return CharacterBrief(
        character_id=int(row["id"]),
        company_id=int(row["company_id"]),
        project_id=row.get("project_id"),
        name=str(row["name"]),
        role=str(row.get("role") or ""),
        gender=str(row.get("gender") or "unspecified"),
        cultural_context=str(row.get("cultural_context") or "neutral"),
        personality=str(row.get("personality") or ""),
        voice_config=_loads_dict(row.get("voice_config_json")),
        restrictions=_loads_dict(row.get("restrictions_json")),
        version_id=int(chosen["id"]) if chosen else None,
        version_number=int(chosen["version_number"]) if chosen else None,
        version_approved=bool(chosen and chosen.get("approved")),
        appearance_description=str(chosen["appearance_description"]) if chosen else "",
        clothing=_loads_dict(chosen.get("clothing_json")) if chosen else {},
        accessories=_loads_dict(chosen.get("accessories_json")) if chosen else {},
        dialogue_style=str(chosen.get("dialogue_style") or "") if chosen else "",
        reference_assets=ref_assets,
        consistency_guarantee=guarantee,
        consistency_note=note,
    )


def resolve_characters_for_plan(
    company_id: int,
    *,
    project_id: int | None = None,
    character_ids: list[int] | None = None,
    video_mode: str = "3d",
    has_custom_glb: bool = False,
) -> list[CharacterBrief]:
    """Resolve tenant-owned approved characters for a production plan.

    If ``character_ids`` are supplied, every single ID must belong to ``company_id``.
    """
    if character_ids:
        return [
            get_character_brief(company_id, cid, video_mode=video_mode, has_custom_glb=has_custom_glb)
            for cid in character_ids
        ]
    rows = db.list_characters(int(company_id), project_id=project_id)
    briefs: list[CharacterBrief] = []
    for r in rows:
        if r.get("status") != "active":
            continue
        briefs.append(
            get_character_brief(company_id, int(r["id"]), video_mode=video_mode, has_custom_glb=has_custom_glb)
        )
    return briefs
