"""Phase 2 GLB asset, licensing, skeleton/clip readiness, and visual-fix tests."""

from __future__ import annotations

from pathlib import Path

from video_engine.scene_director import _resolve_glb, direct_video, load_manifest


def test_verified_mit_glb_present_with_license():
    glb = Path("assets/3d/models/characters/xbot_rigged.glb")
    lic = Path("assets/3d/models/THREEJS_LICENSE.txt")
    assert glb.is_file() and glb.stat().st_size > 1_000_000
    assert glb.read_bytes()[:4] == b"glTF"
    assert lic.is_file() and b"MIT License" in lic.read_bytes()

    manifest = load_manifest()
    xbot = next((c for c in manifest["characters"] if c["id"] == "xbot_rigged"), None)
    assert xbot is not None
    assert xbot["license"] == "MIT"
    assert xbot["license_file"] == "THREEJS_LICENSE.txt"


def test_missing_glb_falls_back_cleanly_to_procedural():
    assert _resolve_glb("characters", "nonexistent_character_xyz") is None
    d = direct_video("Saudi financial advisory commercial in Riyadh.")
    assert d["scene_count"] >= 1
    assert all(c["asset_source"] == "procedural" for c in d["scenes"][0]["characters"])


def test_visual_bug_fixes_present_in_scene_js():
    src = Path("assets/3d/scene.js").read_text(encoding="utf-8")
    # 1. No unwanted duplicate static coworker in buildOffice()
    assert "no unrequested duplicate background coworker" in src
    assert "poseCharacter(mate," not in src
    # 2. Brightened automotive workshop epoxy floor
    assert 'pbr("#667382", 0.72, 0.04' in src
    # 3. Brightened SUV glass
    assert 'glass = pbr("#6c9dc4", 0.18, 0.22)' in src


def test_cultural_presets_and_continuity_preserved():
    sa = direct_video("Saudi automotive workshop with mechanic and Saudi customer.")
    sf = direct_video("Saudi financial advisory office in Riyadh.")
    ib = direct_video("International business headquarters in London.")
    assert sa["culture"] == "saudi" and sa["scenes"][0]["environment"] == "automotive_workshop"
    assert sf["culture"] == "saudi" and sf["scenes"][0]["environment"] == "financial_institution"
    assert ib["culture"] == "international" and ib["scenes"][0]["environment"] == "international_hq"
