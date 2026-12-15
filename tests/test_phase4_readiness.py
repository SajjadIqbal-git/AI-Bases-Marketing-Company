"""Phase 4 readiness, parity, cleanup, and Validate Plan regression tests."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from video_engine.creative_planner import build_production_plan
from video_engine.motion_graphics import has_arabic, shape_text, wrap_text


def test_glass_promo_uses_shared_arabic_shaping_and_wrapping():
    src = Path("video_engine/renderers/glass_promo.py").read_text(encoding="utf-8")
    assert "from video_engine.motion_graphics import has_arabic, shape_text, wrap_text" in src
    assert "wrap_text(d, tagline, f_end_tag" in src
    assert "shape_text(active_cap)" in src
    assert "if website:" in src


def test_render_3d_uses_windows_process_tree_kill():
    src = Path("video_engine/renderers/render_3d.py").read_text(encoding="utf-8")
    assert '"taskkill", "/T", "/F", "/PID"' in src
    assert "proc.wait(timeout=10)" in src


def test_production_engine_cleans_silent_mp4_in_finally():
    src = Path("video_engine/production_engine.py").read_text(encoding="utf-8")
    assert "finally:" in src
    assert "silent_mp4.unlink(missing_ok=True)" in src


def test_validate_plan_commercial_3d_en_and_ar():
    import db

    db.init_db()
    plan_en = build_production_plan(
        company_id=1,
        description="Saudi corporate accounting promo in Riyadh with 3D animated advisors.",
        platform="linkedin",
        ui_video_mode="commercial_3d",
        ui_animation_style="",
        ui_duration=12,
        ui_aspect_ratio="16:9",
        ui_language="en",
    )
    assert plan_en.requirements.video_mode == "commercial_3d"
    assert plan_en.language == "en"
    assert plan_en.validation_status in ("PASS", "PARTIAL", "WARN")

    plan_ar = build_production_plan(
        company_id=1,
        description="أنشئ فيديو ترويجي احترافي لشركة بلو ليدجر في الرياض.",
        platform="tiktok",
        ui_video_mode="commercial_3d",
        ui_animation_style="",
        ui_duration=10,
        ui_aspect_ratio="9:16",
        ui_language="ar",
    )
    assert plan_ar.requirements.video_mode == "commercial_3d"
    assert plan_ar.language == "ar"


def test_mixed_arabic_english_wrap_and_shape():
    from PIL import Image, ImageDraw
    from video_engine.motion_graphics import load_font

    img = Image.new("RGBA", (640, 200), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    font = load_font(20)
    mixed = "شركة BlueLedger CPA تقدم حلول مالية متكاملة للشركات في الرياض."
    assert has_arabic(mixed) is True
    lines = wrap_text(d, mixed, font, max_width=280, max_lines=3)
    assert 1 <= len(lines) <= 3
    assert any("BlueLedger" in ln for ln in lines)


def test_video_free_mode_enforced():
    val = os.getenv("VIDEO_FREE_MODE", "1").strip().lower()
    assert val in ("1", "true", "yes", "on")


def test_close_browser_only_handles_active_process_cleanly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import video_engine.renderers.render_3d as r3d

    killed = []
    waited = []

    class _FakeProc:
        pid = 999999
        _alive = True

        def poll(self):
            return None if self._alive else 0

        def kill(self):
            killed.append("kill")
            self._alive = False

        def wait(self, timeout=None):
            waited.append(timeout)
            self._alive = False
            return 0

    def fake_run(cmd, **kw):
        killed.append(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(r3d.subprocess, "run", fake_run)
    inst = object.__new__(r3d.ThreeRenderer)
    inst.ws = None
    inst.proc = _FakeProc()
    inst._stderr_file = None
    inst.profile = tmp_path / "prof"
    inst.profile.mkdir()

    inst._close_browser_only()
    assert inst.proc is None
    assert not (tmp_path / "prof").exists()
    assert waited == [10]
    if os.name == "nt":
        assert any(isinstance(c, list) and "taskkill" in c for c in killed)


def test_docs_and_glb_readme_exist():
    assert Path("assets/3d/models/README.md").is_file()
    assert Path("docs/PHASE4_RELEASE_RUNBOOK.md").is_file()
