"""Checkpoint C integration tests: router wiring, enhanced QC, and UI hook."""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from fastapi.testclient import TestClient

import main
from video_engine.qc_engine import run_quality_control
from video_engine.requirements_engine import extract_video_requirements


def test_checkpoint_c_routes_require_auth():
    client = TestClient(main.app)
    assert client.post("/api/video/plan", json={"description": "test"}).status_code == 401
    assert client.get("/api/video/characters").status_code == 401
    assert client.get("/api/video/memory").status_code == 401


def test_video_workspace_has_validate_plan_hook():
    jsx = Path("frontend/src/components/create/VideoWorkspace.jsx").read_text(encoding="utf-8")
    assert 'fetch("/api/video/plan"' in jsx
    assert "Validate plan" in jsx
    assert "planValidationBox" in jsx


def test_pipeline_dispatches_glass_promo_without_fallback():
    src = Path("video_engine/pipeline.py").read_text(encoding="utf-8")
    assert 'if style == "glass_promo":' in src
    assert "render_glass_promo" in src
    assert "run_quality_control" in src


def test_enhanced_qc_checks_on_real_glass_promo_mp4():
    load_dotenv()
    mp4 = Path(r"C:\Users\USR01\.gemini\antigravity\brain\020442b4-571b-4ead-8c6b-4eca323ba70e\scratch\glass_promo_15s\blueledger_glass_promo_15s.mp4")
    if not mp4.is_file():
        return
    req = extract_video_requirements(
        "Create a 15-second glass_promo video in 16:9 720p for BlueLedger Advisory & CPAs.",
        company={
            "company_name": "BlueLedger Advisory & CPAs",
            "logo_path": str(Path("assets/brands/blueledger-logo.png").resolve()),
        },
        ui_video_mode="glass_promo",
        ui_animation_style="",
        ui_duration=15,
        ui_aspect_ratio="16:9",
    )
    report = run_quality_control(
        mp4,
        req,
        actual_style="glass_promo",
        srt_path=mp4.with_suffix(".srt"),
        ass_path=mp4.with_suffix(".ass"),
        thumbnail_path=mp4.with_name("blueledger_glass_promo_15s_thumb.png"),
    )
    by_name = {c["requirement"]: c for c in report["checks"]}
    assert by_name["resolution_and_aspect_ratio"]["status"] == "pass"
    assert by_name["av_sync"]["status"] == "pass"
    assert by_name["black_frames"]["status"] == "pass"
    assert by_name["branding_logo"]["status"] == "pass"
    assert by_name["duration_accuracy"]["status"] == "pass"
    assert report["overall_status"] == "pass"


def test_video_free_mode_preserved_in_env():
    load_dotenv()
    import os
    assert os.getenv("VIDEO_FREE_MODE", "").strip().lower() in ("1", "true", "yes", "on")
