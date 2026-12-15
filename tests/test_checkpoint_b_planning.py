"""Automated tests for Checkpoint B: Universal Intelligence & Creative Planning."""

from __future__ import annotations

from pathlib import Path

import pytest

import db
from video_engine.character_service import get_character_brief, resolve_characters_for_plan
from video_engine.creative_planner import build_production_plan, estimate_speech_seconds
from video_engine.planning_memory import retrieve_planning_memory


@pytest.fixture()
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "cb_test.db"
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", test_db)
    db._ready.clear()
    db.init_db()
    yield test_db
    db._ready.clear()


def _company(email: str, name: str, what: str = "Consulting") -> dict:
    return db.create_company(
        email=email,
        password_hash="pw-hash",
        company_name=name,
        what_they_do=what,
        audience="Executives",
        offer="Advisory",
        proof="",
        voice="Clear",
        brand_colors="#112233",
        website="https://example.com",
    )


def test_multi_tenant_profiles_and_brand_isolation(temp_db: Path):
    c_alpha = _company("alpha@test.io", "Alpha Healthcare", "Medical clinics")
    c_beta = _company("beta@test.io", "Beta Logistics", "Freight & shipping")
    db.add_brand_asset(c_alpha["id"], asset_type="logo", storage_key="assets/alpha/logo.png")
    db.upsert_creative_memory(
        c_alpha["id"], memory_type="tone", memory_key="tone", value="empathetic", is_approved=True
    )

    plan_a = build_production_plan(c_alpha["id"], "Create a 15-second glass_promo video.", ui_video_mode="glass_promo", ui_duration=15)
    plan_b = build_production_plan(c_beta["id"], "Create a 15-second glass_promo video.", ui_video_mode="glass_promo", ui_duration=15)

    assert plan_a.memory.effective["tone"] == "empathetic"
    assert plan_b.memory.effective["tone"] == "professional"  # neutral default, NOT alpha's tone!
    assert plan_a.scenes[0].brand_refs["logo_storage_key"] == "assets/alpha/logo.png"
    assert plan_b.scenes[0].brand_refs["logo_storage_key"] == ""
    assert "company_logo_asset" in plan_b.missing_info


def test_memory_retrieval_skips_unapproved_and_applies_precedence(temp_db: Path):
    c = _company("mem@test.io", "Gamma Tech")
    cid = c["id"]
    proj = db.create_project(cid, name="Q4 Launch")

    # Approved brand memory
    db.upsert_creative_memory(cid, memory_type="visual_style", memory_key="visual_style", value="anim_2d", is_approved=True, is_locked=True)
    # Unapproved brand memory (MUST be ignored!)
    db.upsert_creative_memory(cid, memory_type="tone", memory_key="tone", value="sarcastic", is_approved=False)
    # Approved project memory overriding brand
    db.upsert_creative_memory(cid, memory_type="visual_style", memory_key="visual_style", value="anim_3d", project_id=proj["id"], is_approved=True)

    ctx = retrieve_planning_memory(cid, project_id=proj["id"], generation_overrides={"visual_style": "glass_promo"})
    assert ctx.effective["visual_style"] == "glass_promo"
    assert ctx.provenance["visual_style"] == "generation"
    assert ctx.effective["tone"] == "professional"  # skipped unapproved "sarcastic"
    assert ctx.skipped_unapproved_count == 1
    assert any(conf.is_locked for conf in ctx.conflicts)


def test_character_version_and_reference_retrieval_and_isolation(temp_db: Path):
    c1 = _company("c1@test.io", "One Corp")
    c2 = _company("c2@test.io", "Two Corp")
    ch = db.create_character(
        c1["id"],
        name="Tariq",
        role="advisor",
        gender="male",
        cultural_context="saudi",
        restrictions={"no_visible_faces": True, "no_lip_sync": True},
    )
    v1 = db.create_character_version(c1["id"], ch["id"], appearance_description="White thobe", approve=True)
    v2 = db.create_character_version(c1["id"], ch["id"], appearance_description="Draft navy suit", approve=False)
    db.add_character_asset(c1["id"], ch["id"], view_type="front", storage_key="refs/tariq_v1.png", version_id=v1["id"])
    db.add_character_asset(c1["id"], ch["id"], view_type="side", storage_key="refs/tariq_v2.png", version_id=v2["id"])

    brief = get_character_brief(c1["id"], ch["id"], video_mode="3d", has_custom_glb=False)
    assert brief.version_id == v1["id"]
    assert brief.version_approved is True
    assert brief.appearance_description == "White thobe"
    assert [a["storage_key"] for a in brief.reference_assets] == ["refs/tariq_v1.png"]
    assert brief.restrictions["no_lip_sync"] is True
    assert brief.consistency_guarantee == "partial"

    # Cross-tenant access must raise ValueError
    with pytest.raises(ValueError):
        resolve_characters_for_plan(c2["id"], character_ids=[ch["id"]])


def test_timeline_duration_matches_target_and_locks_script_timing(temp_db: Path):
    c = _company("time@test.io", "Delta Advisory")
    long_vo = " ".join(["clarity"] * 60)  # ~25s of English narration
    prompt = f"DURATION: 15 seconds\nSTYLE: glass_promo\nVOICEOVER: {long_vo}\nTAGLINE: Built for Trust."

    plan = build_production_plan(c["id"], prompt, ui_video_mode="glass_promo", ui_duration=15)
    assert plan.total_planned_duration == 15.0
    assert plan.requirements.locked_voiceover is True
    assert plan.requirements.voiceover == long_vo  # never truncated!
    assert plan.estimated_speech_seconds == estimate_speech_seconds(long_vo, "en")

    vo_check = next(ch for ch in plan.validation_checks if ch.check == "voiceover_timing")
    assert vo_check.status == "FAIL"
    assert plan.validation_status == "FAIL"


def test_unsupported_paid_mode_blocked_in_free_mode(temp_db: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VIDEO_FREE_MODE", "1")
    c = _company("free@test.io", "Epsilon Co")
    plan = build_production_plan(
        c["id"],
        "Create a 20-second talking presenter video.",
        ui_video_mode="talking_avatar",
        ui_duration=20,
    )
    cap_check = next(ch for ch in plan.validation_checks if ch.check == "renderer_capability")
    assert cap_check.status == "FAIL"
    assert plan.validation_status == "FAIL"


def test_invalid_empty_and_arabic_requirements(temp_db: Path):
    c = _company("ar@test.io", "Riyadh Ventures")
    empty_plan = build_production_plan(c["id"], "")
    assert "video_description" in empty_plan.missing_info

    ar_plan = build_production_plan(c["id"], "فيديو تعريفي مدته 20 ثانية باللغة العربية")
    assert ar_plan.language == "ar"
    assert ar_plan.scenes[0].subtitles["language"] == "ar"

    # Cross-company project_id raises ValueError
    c_other = _company("other2@test.io", "Other Co")
    p_other = db.create_project(c_other["id"], name="Private")
    with pytest.raises(ValueError):
        build_production_plan(c["id"], "Test", project_id=p_other["id"])
