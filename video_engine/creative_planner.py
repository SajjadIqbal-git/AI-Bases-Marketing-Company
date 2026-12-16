"""Universal Multi-Tenant Creative Planner, Timeline Builder & Planning Validator.

Combines:
- Natural-language requirement extraction (requirements_engine.py)
- Approved Creative Memory retrieval with Generation > Project > Brand precedence (planning_memory.py)
- Tenant-owned character versions & references (character_service.py)
- Structured storyboard + duration/dialogue timing calculation (never truncates locked narration)
- Pre-render planning validation returning PASS / FAIL / PARTIAL / UNVERIFIED
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import db
from video_engine.character_service import CharacterBrief, resolve_characters_for_plan
from video_engine.platform_intelligence import get_platform_profile
from video_engine.planning_memory import ResolvedMemoryContext, retrieve_planning_memory
from video_engine.requirements_engine import VideoRequirements, extract_video_requirements

DURATION_PLAN_TOLERANCE_SECONDS = 0.5
_WORDS_PER_SECOND = {"en": 2.4, "ar": 2.1}


def resolve_scene_environment(text: str, *, previous: str | None = None) -> str:
    """Resolve a scene-specific environment from its visual description."""
    low = (text or "").lower()
    if any(w in low for w in ("kafd", "skyline", "tower", "downtown riyadh", "city view")):
        return "riyadh_skyline"
    if any(w in low for w in ("boardroom", "conference room", "executive meeting")):
        return "boardroom"
    if any(w in low for w in ("airport", "terminal", "flight", "runway")):
        return "airport"
    if any(w in low for w in ("shop", "store", "retail", "cashier", "cafe", "restaurant", "showroom")):
        return "shop"
    if any(w in low for w in ("street", "road", "highway", "traffic", "outdoor", "car", "drive")):
        return "street"
    if any(w in low for w in ("office", "desk", "laptop", "workspace", "accounting", "audit", "dashboard")):
        return "office"
    return previous or "office"


def resolve_effective_engine_style(video_mode: str, animation_style: str = "") -> str:
    """Strict single source of truth mapping mode/animation to engine style.

    Never silently substitutes realistic or 3D modes with 2D animation.
    """
    mode = (video_mode or "").strip().lower()
    anim = (animation_style or "").strip().lower()
    if mode == "glass_promo":
        return "glass_promo"
    if mode == "commercial_3d":
        return "commercial_3d"
    if mode == "realistic":
        return "realistic"
    if mode == "3d":
        return "3d"
    if mode == "2d":
        return "2d"
    if mode == "animated":
        if anim == "anim_2d":
            return "2d"
        if anim in ("anim_3d", "anim_3d_motion", "anim_3d_explainer", ""):
            return "3d"
        raise ValueError(f"Animation style '{animation_style}' is not allowed under animated mode.")
    raise ValueError(f"Unsupported engine video_mode '{video_mode}'.")


@dataclass
class SceneSpec:
    scene_id: str
    order: int
    start_time: float
    end_time: float
    duration: float
    visual_description: str
    character_refs: list[dict[str, Any]] = field(default_factory=list)
    character_actions: list[str] = field(default_factory=list)
    camera_movement: str = "slow_push_in"
    environment: str = "corporate_office"
    voiceover: str = ""
    dialogue: list[dict[str, str]] = field(default_factory=list)
    subtitles: dict[str, Any] = field(default_factory=dict)
    language: str = "en"
    music: str = "subtle_corporate_ambient"
    sfx: list[str] = field(default_factory=list)
    transition: str = "crossfade"
    brand_refs: dict[str, Any] = field(default_factory=dict)
    validation_criteria: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationCheck:
    check: str
    status: str   # "PASS" | "FAIL" | "PARTIAL" | "UNVERIFIED"
    expected: Any
    actual: Any
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProductionPlan:
    company_id: int
    project_id: int | None
    requirements: VideoRequirements
    memory: ResolvedMemoryContext
    characters: list[CharacterBrief]
    scenes: list[SceneSpec]
    total_planned_duration: float
    estimated_speech_seconds: float
    language: str
    platform: str
    validation_status: str
    validation_checks: list[ValidationCheck] = field(default_factory=list)
    missing_info: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "company_id": self.company_id,
            "project_id": self.project_id,
            "requirements": self.requirements.to_dict(),
            "memory": self.memory.to_dict(),
            "characters": [c.to_dict() for c in self.characters],
            "scenes": [s.to_dict() for s in self.scenes],
            "total_planned_duration": self.total_planned_duration,
            "estimated_speech_seconds": self.estimated_speech_seconds,
            "language": self.language,
            "platform": self.platform,
            "validation_status": self.validation_status,
            "validation_checks": [v.to_dict() for v in self.validation_checks],
            "missing_info": self.missing_info,
            "warnings": self.warnings,
        }


def estimate_speech_seconds(text: str, language: str = "en") -> float:
    words = [w for w in (text or "").split() if w.strip()]
    if not words:
        return 0.0
    wps = _WORDS_PER_SECOND.get((language or "en").lower()[:2], 2.4)
    return round(len(words) / wps, 2)


def _split_script_across_scenes(script: str, count: int) -> list[str]:
    words = [w for w in (script or "").split() if w.strip()]
    if not words or count <= 0:
        return [""] * max(1, count)
    base, rem = divmod(len(words), count)
    parts: list[str] = []
    idx = 0
    for i in range(count):
        take = base + (1 if i < rem else 0)
        parts.append(" ".join(words[idx: idx + take]))
        idx += take
    return parts


_EXPLICIT_EN_VO_RE = re.compile(
    r"\b(?:english\s+(?:voiceover|narration|voice|audio)|voiceover\s*[:\-]?\s*[^\n.]{0,20}\benglish\b|in\s+english)\b",
    re.IGNORECASE,
)
_EXPLICIT_AR_VO_RE = re.compile(
    r"\b(?:arabic\s+(?:voiceover|narration|voice|audio)|voiceover\s+in\s+arabic|narration\s+in\s+arabic)\b",
    re.IGNORECASE,
)


def _detect_language(description: str, fallback: str = "en") -> str:
    """Respect explicit user language selection; never flip English videos to Arabic
    merely because the word 'arabic' appears in an optional note.
    """
    text = description or ""
    low = text.lower()
    # Explicit English voiceover/narration always wins over incidental Arabic notes/words.
    if _EXPLICIT_EN_VO_RE.search(low) and not _EXPLICIT_AR_VO_RE.search(low):
        return "en"
    # Genuine Arabic script in the prompt (without explicit English voiceover) -> Arabic.
    if any("\u0600" <= ch <= "\u06FF" for ch in text):
        return "ar"
    # Only explicit Arabic voiceover/narration request overrides the UI selection.
    if _EXPLICIT_AR_VO_RE.search(low):
        return "ar"
    return fallback if fallback in ("en", "ar") else "en"


def _renderer_capability_check(video_mode: str, animation_style: str) -> ValidationCheck:
    free_mode = os.getenv("VIDEO_FREE_MODE", "").strip().lower() in ("1", "true", "yes", "on")
    fal_key = bool(os.getenv("FAL_KEY", "").strip())
    mode = (video_mode or "").lower()

    if mode in ("glass_promo", "commercial_3d", "2d") or (mode == "animated" and animation_style == "anim_2d"):
        return ValidationCheck(
            "renderer_capability",
            "PASS",
            f"Local $0 renderer for {mode}/{animation_style}",
            "available",
            "CPU-friendly local renderer available at $0.",
        )
    if mode in ("3d", "animated") and animation_style in ("anim_3d", "anim_3d_motion", "anim_3d_explainer", ""):
        return ValidationCheck(
            "renderer_capability",
            "PARTIAL",
            "Rigged 3D character animation",
            "procedural_three_js",
            "Procedural Three.js presets available on CPU ($0); custom .glb rigs are not installed.",
        )
    if mode == "realistic":
        if free_mode:
            return ValidationCheck(
                "renderer_capability",
                "PARTIAL",
                "Photorealistic AI motion footage",
                "free_stock_plus_stills",
                "VIDEO_FREE_MODE=1 uses filtered stock clips/stills, not paid text-to-video AI motion.",
            )
        return ValidationCheck(
            "renderer_capability",
            "PASS" if fal_key else "FAIL",
            "Paid realistic AI video provider",
            "configured" if fal_key else "missing_api_key",
            "Paid realistic mode requires FAL_KEY and available balance.",
        )
    if mode in ("talking_avatar", "talking_presenter"):
        if free_mode or not fal_key:
            return ValidationCheck(
                "renderer_capability",
                "FAIL",
                "Paid talking presenter with lip-sync",
                "blocked_in_free_mode" if free_mode else "missing_api_key",
                "Talking Presenter requires VIDEO_FREE_MODE=0 and funded paid provider credentials.",
            )
        return ValidationCheck(
            "renderer_capability",
            "UNVERIFIED",
            "Paid talking presenter with lip-sync",
            "key_present_balance_unverified",
            "API key present; live balance must be verified before generation.",
        )
    return ValidationCheck(
        "renderer_capability",
        "FAIL",
        f"Supported mode",
        f"{mode}/{animation_style}",
        f"Unsupported video_mode '{mode}'.",
    )


def build_production_plan(
    company_id: int,
    description: str,
    *,
    project_id: int | None = None,
    platform: str = "linkedin",
    ui_video_mode: str = "animated",
    ui_animation_style: str = "anim_3d",
    ui_duration: int = 40,
    ui_aspect_ratio: str = "16:9",
    ui_resolution: str = "720p",
    ui_language: str = "en",
    ui_subtitles: bool = True,
    ui_music: bool = True,
    character_ids: list[int] | None = None,
) -> ProductionPlan:
    """Build and validate a complete multi-tenant ProductionPlan without rendering."""
    company = db.get_company(int(company_id))
    if company is None:
        raise ValueError(f"Company {company_id} not found.")

    # Resolve logo strictly from tenant's own brand assets (never another tenant's logo!)
    logo_asset = db.get_active_brand_asset(int(company_id), "logo")
    logo_path = str(logo_asset["storage_key"]) if logo_asset else ""
    company_ctx = dict(company, logo_path=logo_path)

    # Extract explicit prompt requirements & detect UI conflicts
    req = extract_video_requirements(
        description,
        company=company_ctx,
        platform=platform,
        ui_video_mode=ui_video_mode,
        ui_animation_style=ui_animation_style,
        ui_duration=ui_duration,
        ui_aspect_ratio=ui_aspect_ratio,
        ui_resolution=ui_resolution,
        ui_subtitles=ui_subtitles,
        ui_music=ui_music,
    )

    # Generation overrides sent into memory resolver (only explicit values override saved memory)
    gen_overrides: dict[str, Any] = {}
    if description.strip():
        gen_overrides["visual_style"] = req.animation_style or req.video_mode
        gen_overrides["aspect_ratio"] = req.aspect_ratio
        gen_overrides["language"] = _detect_language(description, ui_language)
        if req.locked_tagline:
            gen_overrides["approved_tagline"] = req.tagline
        if req.negative_constraints:
            gen_overrides["negative_constraints"] = req.negative_constraints

    memory = retrieve_planning_memory(
        int(company_id),
        project_id=project_id,
        generation_overrides=gen_overrides,
    )
    language = str(memory.effective.get("language") or ui_language or "en")

    # Resolve tenant-owned characters (checks project & company ownership)
    models_dir = Path(__file__).resolve().parent.parent / "assets" / "3d" / "models"
    has_glb = bool(models_dir.is_dir() and list(models_dir.glob("*.glb")))
    characters = resolve_characters_for_plan(
        int(company_id),
        project_id=project_id,
        character_ids=character_ids,
        video_mode=req.animation_style or req.video_mode,
        has_custom_glb=has_glb,
    )

    # Build scenes from explicit SCENE N blocks or structured default beat count
    profile = get_platform_profile(platform)
    target_dur = float(req.duration)
    if req.scenes:
        raw_scenes = req.scenes
    else:
        n_default = 3 if target_dur <= 18 else (4 if target_dur <= 30 else 6)
        raw_scenes = [
            {
                "scene_number": i + 1,
                "timing_hint": "",
                "description": description.strip() or f"{company.get('company_name') or 'Brand'} scene {i + 1}",
            }
            for i in range(n_default)
        ]

    # Allocate scene durations evenly so total equals target_dur exactly
    n_scenes = len(raw_scenes)
    base_dur = round(target_dur / n_scenes, 2)
    vo_source = req.voiceover if req.locked_voiceover else ""
    vo_parts = _split_script_across_scenes(vo_source, n_scenes) if vo_source else [""] * n_scenes

    char_refs_summary = [
        {"character_id": c.character_id, "name": c.name, "version_id": c.version_id, "restrictions": c.restrictions}
        for c in characters
    ]
    brand_refs = {
        "company_id": int(company_id),
        "company_name": str(company.get("company_name") or ""),
        "logo_storage_key": logo_path,
        "brand_colors": str(company.get("brand_colors") or ""),
        "tagline": req.tagline if req.locked_tagline else str(memory.effective.get("approved_tagline") or ""),
    }

    scenes: list[SceneSpec] = []
    cursor = 0.0
    prev_env: str | None = None
    for i, rs in enumerate(raw_scenes):
        dur = base_dur if i < n_scenes - 1 else round(target_dur - cursor, 2)
        end = round(cursor + dur, 2)
        env = resolve_scene_environment(str(rs["description"]), previous=prev_env)
        prev_env = env
        scenes.append(SceneSpec(
            scene_id=f"scene_{i + 1:02d}",
            order=i + 1,
            start_time=round(cursor, 2),
            end_time=end,
            duration=dur,
            visual_description=str(rs["description"]),
            character_refs=char_refs_summary,
            character_actions=["natural_gesture"] if characters else [],
            camera_movement="slow_push_in" if i % 2 == 0 else "gentle_pan",
            environment=env,
            voiceover=vo_parts[i],
            dialogue=[],
            subtitles={
                "enabled": bool(req.subtitles),
                "language": language,
                "safe_zone": profile.subtitle_safe_zone,
            },
            language=language,
            music="subtle_corporate_ambient" if req.music else "none",
            sfx=[],
            transition="crossfade" if i > 0 else "fade_in",
            brand_refs=brand_refs if i in (0, n_scenes - 1) else {"company_id": int(company_id)},
            validation_criteria=[
                f"duration~={dur}s",
                "no_text_character_collision",
                "respect_negative_constraints",
            ],
        ))
        cursor = end

    total_planned = round(sum(s.duration for s in scenes), 2)
    est_speech = estimate_speech_seconds(vo_source, language=language) if vo_source else 0.0

    # --- Phase 5: Planning Validation ---
    missing_info: list[str] = []
    warnings: list[str] = [c.message for c in req.conflicts] + [c.message for c in memory.conflicts]
    if not str(description or "").strip():
        missing_info.append("video_description")
    if not logo_path:
        missing_info.append("company_logo_asset")

    checks: list[ValidationCheck] = []

    # 1. Required duration & scene sum
    dur_delta = abs(total_planned - target_dur)
    checks.append(ValidationCheck(
        "duration_and_timing",
        "PASS" if (5 <= target_dur <= 180 and dur_delta <= DURATION_PLAN_TOLERANCE_SECONDS) else "FAIL",
        f"{target_dur:.2f}s (+/- {DURATION_PLAN_TOLERANCE_SECONDS}s)",
        f"{total_planned:.2f}s ({len(scenes)} scenes)",
        "Planned scene timeline matches requested duration." if dur_delta <= DURATION_PLAN_TOLERANCE_SECONDS else "Scene duration sum mismatch.",
    ))

    # 2. Dialogue / narration timing (NEVER silently truncate locked voiceover!)
    if req.locked_voiceover:
        fits = est_speech <= (target_dur + 0.25)
        checks.append(ValidationCheck(
            "voiceover_timing",
            "PASS" if fits else "FAIL",
            f"<= {target_dur:.2f}s",
            f"~{est_speech:.2f}s ({len(req.voiceover.split())} words)",
            "Locked voiceover fits requested duration." if fits else f"Locked voiceover (~{est_speech:.1f}s) exceeds target {target_dur:.0f}s; do not truncate — extend duration or approve shorter script.",
        ))
    else:
        checks.append(ValidationCheck(
            "voiceover_timing",
            "UNVERIFIED",
            f"<= {target_dur:.2f}s",
            "script_not_locked_yet",
            "Narration will be generated to fit the requested duration during production.",
        ))

    # 3. Aspect ratio & platform match
    ar_ok = req.aspect_ratio in ("16:9", "9:16", "1:1")
    checks.append(ValidationCheck(
        "aspect_ratio_and_platform",
        "PASS" if ar_ok else "FAIL",
        "16:9 | 9:16 | 1:1",
        f"{req.aspect_ratio} ({profile.display_name})",
        f"Supported aspect ratio for {profile.display_name}.",
    ))

    # 4. Character references & restrictions
    if characters:
        unapproved = [c.name for c in characters if not c.version_approved]
        checks.append(ValidationCheck(
            "character_references",
            "PARTIAL" if unapproved else "PASS",
            "Approved character versions",
            {"total": len(characters), "unapproved": unapproved},
            f"Resolved {len(characters)} tenant-owned character(s). {characters[0].consistency_note}",
        ))
    else:
        checks.append(ValidationCheck(
            "character_references",
            "PASS" if req.video_mode == "glass_promo" else "PARTIAL",
            "Character profile (optional for graphics-led modes)",
            "none_assigned",
            "No custom tenant character assigned; renderer defaults or description hints will apply.",
        ))

    # 5. Brand assets & non-fabricated claims
    checks.append(ValidationCheck(
        "brand_assets",
        "PASS" if logo_path else "PARTIAL",
        "Tenant-owned active logo asset",
        logo_path or "missing_logo_using_neutral_branding",
        "Using tenant's own logo asset." if logo_path else "No logo uploaded for this company; neutral branding will be used (never another tenant's logo).",
    ))

    # 6. Renderer / provider capability
    checks.append(_renderer_capability_check(req.video_mode, req.animation_style))

    # 7. Prompt / memory conflicts
    if req.conflicts or memory.conflicts:
        checks.append(ValidationCheck(
            "instruction_conflicts",
            "PARTIAL",
            "Zero conflicting instructions",
            len(req.conflicts) + len(memory.conflicts),
            "Conflicts detected and preserved as warnings; explicit generation instructions take precedence.",
        ))
    else:
        checks.append(ValidationCheck(
            "instruction_conflicts",
            "PASS",
            "Zero conflicting instructions",
            0,
            "No conflicts between prompt, UI, and approved creative memory.",
        ))

    statuses = {c.status for c in checks}
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "PARTIAL" in statuses:
        overall = "PARTIAL"
    elif "UNVERIFIED" in statuses:
        overall = "UNVERIFIED"
    else:
        overall = "PASS"

    return ProductionPlan(
        company_id=int(company_id),
        project_id=project_id,
        requirements=req,
        memory=memory,
        characters=characters,
        scenes=scenes,
        total_planned_duration=total_planned,
        estimated_speech_seconds=est_speech,
        language=language,
        platform=profile.platform,
        validation_status=overall,
        validation_checks=checks,
        missing_info=missing_info,
        warnings=warnings,
    )
