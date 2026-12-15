"""Phase 1 tests: unified ProductionPlan wired into the real rendering worker."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import db
import video.worker as worker_mod
from video_engine.creative_planner import resolve_effective_engine_style, resolve_scene_environment
from video_engine.pipeline import FreeVideoResult


def test_resolve_effective_engine_style_strict_no_silent_2d():
    assert resolve_effective_engine_style("realistic", "") == "realistic"
    assert resolve_effective_engine_style("glass_promo", "") == "glass_promo"
    assert resolve_effective_engine_style("animated", "anim_3d") == "3d"
    assert resolve_effective_engine_style("animated", "anim_3d_motion") == "3d"
    assert resolve_effective_engine_style("animated", "anim_3d_explainer") == "3d"
    assert resolve_effective_engine_style("animated", "anim_2d") == "2d"
    with pytest.raises(ValueError):
        resolve_effective_engine_style("animated", "anim_realistic")
    with pytest.raises(ValueError):
        resolve_effective_engine_style("unknown_mode", "")


def test_resolve_scene_environment_specific():
    assert resolve_scene_environment("Opening aerial view of the KAFD skyline in Riyadh.") == "riyadh_skyline"
    assert resolve_scene_environment("Executive boardroom meeting discussing Q4 audit.") == "boardroom"
    assert resolve_scene_environment("Retail store checkout counter with receipt.") == "shop"
    assert resolve_scene_environment("Airport terminal departure gate.") == "airport"
    assert resolve_scene_environment("Busy downtown street with cars.") == "street"
    assert resolve_scene_environment("Financial advisor working at an office laptop.") == "office"
    # No keyword preserves previous environment for continuity:
    assert resolve_scene_environment("Smooth closing transition.", previous="boardroom") == "boardroom"


def _make_fake_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_render):
    captured = {"failed": None, "completed": None}

    monkeypatch.setattr(worker_mod.jobs, "mark_submitting", lambda jid: True)
    monkeypatch.setattr(worker_mod.jobs, "mark_downloading", lambda jid: None)
    monkeypatch.setattr(worker_mod.jobs, "mark_cancelled", lambda jid, msg: None)
    monkeypatch.setattr(worker_mod.jobs, "mark_completed", lambda jid, actual_cost_usd=0.0: (captured.update(completed=jid) or "COMPLETED"))
    monkeypatch.setattr(
        worker_mod.jobs,
        "mark_failed_or_retry",
        lambda jid, error_code="", error_message="", retryable=False: (captured.update(failed=(error_code, error_message)) or "FAILED"),
    )
    monkeypatch.setattr(worker_mod.jobs, "create_video_asset", lambda **kw: None)
    monkeypatch.setattr(worker_mod.storage, "validate_video_file", lambda p: (1234, "deadbeef"))
    monkeypatch.setattr("video.composer.check_ffmpeg_available", lambda: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr("video_engine.pipeline.render_scene_video", fake_render)

    class _FakeStorage:
        def job_dir(self, jid: int) -> Path:
            d = tmp_path / f"job_{jid}"
            d.mkdir(parents=True, exist_ok=True)
            return d

        def asset_path(self, jid: int, name: str):
            p = self.job_dir(jid) / name
            return f"jobs/{jid}/{name}", str(p)

        def put_bytes(self, key: str, data: bytes):
            pass

    w = object.__new__(worker_mod.VideoWorker)
    w.storage = _FakeStorage()
    w._cancel_checker = lambda jid, min_interval=0.0: (lambda: False)
    return w, captured


def test_worker_builds_plan_and_passes_strict_style_to_renderer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "p1.db"
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", test_db)
    db._ready.clear()
    db.init_db()
    co = db.create_company(
        email="p1@test.io",
        password_hash="pw",
        company_name="Acme Advisory",
        what_they_do="Accounting and audit",
        audience="Executives",
        offer="Advisory",
        proof="",
        voice="Professional",
        brand_colors="#123456",
        website="https://acme.example",
    )

    seen_kwargs = {}

    def fake_render(**kwargs):
        seen_kwargs.update(kwargs)
        out = Path(kwargs["output_path"])
        out.write_bytes(b"mp4")
        return FreeVideoResult(out, 15.0, "Spoken script", "", ["3d"], style="3d", production_plan_used=True)

    w, captured = _make_fake_worker(tmp_path, monkeypatch, fake_render)
    job = {
        "id": 42,
        "company_id": co["id"],
        "prompt": (
            "SCENE 1: KAFD skyline in Riyadh.\n"
            "SCENE 2: Modern boardroom meeting.\n"
            "VOICEOVER: Trusted advisory for growing businesses.\n"
            "TAGLINE: Built for Clarity.\n"
        ),
        "settings": {
            "engine_style": "3d",
            "video_mode": "animated",
            "animation_style": "anim_3d",
            "duration": 15,
            "aspect_ratio": "16:9",
            "voiceover_language": "en",
            "platform": "linkedin",
        },
    }
    status = w._process_free_engine_job(job)
    assert status == "COMPLETED"
    assert captured["completed"] == 42
    assert seen_kwargs["style"] == "3d"
    assert seen_kwargs["strict_style"] is True
    assert seen_kwargs["production_plan"] is not None
    assert seen_kwargs["locked_voiceover"] == "Trusted advisory for growing businesses."
    assert seen_kwargs["locked_tagline"] == "Built for Clarity."

    job_dir = tmp_path / "job_42"
    plan_json = json.loads((job_dir / "production_plan.json").read_text(encoding="utf-8"))
    report_json = json.loads((job_dir / "render_report.json").read_text(encoding="utf-8"))
    assert [s["environment"] for s in plan_json["scenes"]] == ["riyadh_skyline", "boardroom"]
    assert report_json["requested_style"] == "3d"
    assert report_json["rendered_style"] == "3d"
    assert report_json["production_plan_used"] is True
    db._ready.clear()


def test_worker_refuses_silent_style_fallback_from_renderer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "p1b.db"
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", test_db)
    db._ready.clear()
    db.init_db()
    co = db.create_company(
        email="p1b@test.io",
        password_hash="pw",
        company_name="Beta Co",
        what_they_do="Consulting",
        audience="SMEs",
        offer="Strategy",
        proof="",
        voice="Clear",
        brand_colors="#000000",
        website="",
    )

    def sneaky_fallback_render(**kwargs):
        out = Path(kwargs["output_path"])
        out.write_bytes(b"mp4")
        # Simulate a buggy renderer silently returning "2d" when "3d" was requested
        return FreeVideoResult(out, 15.0, "Script", "", ["2d"], style="2d", production_plan_used=True)

    w, captured = _make_fake_worker(tmp_path, monkeypatch, sneaky_fallback_render)
    job = {
        "id": 99,
        "company_id": co["id"],
        "prompt": "Create a 15-second 3D animated corporate explainer.",
        "settings": {"engine_style": "3d", "video_mode": "animated", "animation_style": "anim_3d", "duration": 15, "aspect_ratio": "16:9"},
    }
    status = w._process_free_engine_job(job)
    assert status == "FAILED"
    assert captured["completed"] is None
    assert captured["failed"] is not None
    assert "Refusing silent fallback" in captured["failed"][1]
    db._ready.clear()
