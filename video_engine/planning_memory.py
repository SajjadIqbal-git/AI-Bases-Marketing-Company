"""Tenant-scoped Creative Memory retrieval and precedence resolver.

Strict precedence: Generation > Project > Brand > Neutral defaults.
Only retrieves approved memories (`is_approved == 1`), never writes inferred
preferences as approved memories, and surfaces conflicts without discarding
explicit user instructions.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import db


@dataclass(frozen=True)
class MemoryConflict:
    key: str
    layer_overridden: str
    saved_value: Any
    override_value: Any
    is_locked: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResolvedMemoryContext:
    company_id: int
    project_id: int | None
    effective: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)   # key -> "generation" | "project" | "brand" | "default"
    brand_keys: list[str] = field(default_factory=list)
    project_keys: list[str] = field(default_factory=list)
    skipped_unapproved_count: int = 0
    conflicts: list[MemoryConflict] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["conflicts"] = [c.to_dict() for c in self.conflicts]
        return data


NEUTRAL_DEFAULTS: dict[str, Any] = {
    "visual_style": "glass_promo",
    "tone": "professional",
    "language": "en",
    "subtitles": True,
    "music": True,
    "aspect_ratio": "16:9",
    "resolution": "720p",
    "negative_constraints": [],
}


def retrieve_planning_memory(
    company_id: int,
    *,
    project_id: int | None = None,
    generation_overrides: dict[str, Any] | None = None,
    relevant_types: set[str] | None = None,
) -> ResolvedMemoryContext:
    """Retrieve approved brand/project memories for ``company_id`` and resolve precedence.

    Raises ``ValueError`` if ``project_id`` does not belong to ``company_id``.
    """
    ctx = ResolvedMemoryContext(company_id=int(company_id), project_id=project_id)
    for k, v in NEUTRAL_DEFAULTS.items():
        ctx.effective[k] = v
        ctx.provenance[k] = "default"

    locked_map: dict[str, tuple[str, Any]] = {}

    def _apply_rows(rows: list[dict[str, Any]], layer: str) -> None:
        for row in rows:
            if not row.get("is_approved"):
                ctx.skipped_unapproved_count += 1
                continue
            if relevant_types and row.get("memory_type") not in relevant_types:
                continue
            key = str(row["memory_key"])
            try:
                val = json.loads(row["value_json"])
            except (TypeError, json.JSONDecodeError):
                continue
            if layer == "project" and key in ctx.brand_keys and ctx.effective.get(key) != val:
                is_locked = key in locked_map and locked_map[key][0] == "brand"
                ctx.conflicts.append(MemoryConflict(
                    key=key,
                    layer_overridden="brand",
                    saved_value=ctx.effective.get(key),
                    override_value=val,
                    is_locked=is_locked,
                    message=f"Project memory overrides {'locked ' if is_locked else ''}brand memory for '{key}'.",
                ))
            ctx.effective[key] = val
            ctx.provenance[key] = layer
            if layer == "brand":
                ctx.brand_keys.append(key)
            else:
                ctx.project_keys.append(key)
            if row.get("is_locked"):
                locked_map[key] = (layer, val)

    # 1. Brand-level approved memories (project_id IS NULL)
    brand_rows = db.list_creative_memory(int(company_id), project_id=None)
    _apply_rows(brand_rows, "brand")

    # 2. Project-level approved memories (validates project ownership inside db helper)
    if project_id is not None:
        project_rows = db.list_creative_memory(int(company_id), project_id=int(project_id))
        _apply_rows(project_rows, "project")

    # 3. Explicit generation-level overrides (never auto-saved back to creative_memory!)
    for key, val in (generation_overrides or {}).items():
        if val is None or val == "":
            continue
        prev_layer = ctx.provenance.get(key, "default")
        prev_val = ctx.effective.get(key)
        if prev_layer in ("brand", "project") and prev_val != val:
            is_locked = key in locked_map
            ctx.conflicts.append(MemoryConflict(
                key=key,
                layer_overridden=prev_layer,
                saved_value=prev_val,
                override_value=val,
                is_locked=is_locked,
                message=f"Explicit generation instruction overrides {'locked ' if is_locked else ''}{prev_layer} memory for '{key}'.",
            ))
        ctx.effective[key] = val
        ctx.provenance[key] = "generation"

    return ctx
