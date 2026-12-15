"""Phase 3 UI/API/Worker integration tests for `commercial_3d`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import db
import video.worker as worker_mod
from video.router import free_engine_style
from video_engine.config import STYLES
from video_engine.creative_planner import resolve_effective_engine_style
from video_engine.pipeline import FreeVideoResult


def test_commercial_3d_registered_without_breaking_existing_modes():
    for expected in ("realistic", "glass_promo", "commercial_3d", "2d", "3d"):
        assert expected in STYLES
    assert free_engine_style("commercial_3d", "commercial_3d", "") == "commercial_3d"
    assert free_engine_style("glass_promo", "glass_promo", "") == "glass_promo"
    assert free_engine_style("animated", "animated", "anim_3d") == "3d"
    assert free_engine_style("animated", "animated", "anim_2d") == "2d"
    assert free_engine_style("realistic", "text_to_video", "") == "realistic"
    assert resolve_effective_engine_style("commercial_3d", "") == "commercial_3d"


def test_video_workspace_exposes_commercial_3d_card():
    jsx = Path("frontend/src/components/create/VideoWorkspace.jsx").read_text(encoding="utf-8")
    assert 'id="styleCardCommercial3D"' in jsx
    assert 'handleSelectStyle("commercial_3d")' in jsx
    assert '"Commercial 3D"' in jsx
    assert 'id="styleCardGlassPromo"' in jsx


def test_pipeline_dispatches_commercial_3d_to_production_engine():
    src = Path("video_engine/pipeline.py").read_text(encoding="utf-8")
    assert 'if style == "commercial_3d":' in src
    assert "from video_engine.production_engine import produce_commercial_video" in src
    assert "produce_commercial_video(" in src


def test_worker_executes_commercial_3d_and_records_render_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "p3_int.db"
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", test_db)
    db._ready.clear()
    db.init_db()
    co = db.create_company(
        email="p3@blueledger.test",
        password_hash="pw",
        company_name="BlueLedger Advisory & CPAs",
        what_they_do="Accounting, auditing, and strategic financial advisory.",
        audience="Saudi business leaders",
        offer="Advisory",
        proof="",
        voice="Professional",
        brand_colors="#0b3842",
        website="https://blueledger.sa/",
    )

    seen = {}

    def fake_render(**kwargs):
        seen.update(kwargs)
        out = Path(kwargs["output_path"])
        out.write_bytes(b"mp4")
        return FreeVideoResult(out, 12.0, "Spoken", "", ["commercial_3d"], style="commercial_3d", production_plan_used=True)

    monkeypatch.setattr(worker_mod.jobs, "mark_submitting", lambda jid: True)
    monkeypatch.setattr(worker_mod.jobs, "mark_downloading", lambda jid: None)
    monkeypatch.setattr(worker_mod.jobs, "mark_cancelled", lambda jid, msg: None)
    monkeypatch.setattr(worker_mod.jobs, "mark_completed", lambda jid, actual_cost_usd=0.0: "COMPLETED")
    monkeypatch.setattr(worker_mod.jobs, "mark_failed_or_retry", lambda jid, **kw: "FAILED")
    monkeypatch.setattr(worker_mod.jobs, "create_video_asset", lambda **kw: None)
    monkeypatch.setattr(worker_mod.storage, "validate_video_file", lambda p: (500, "abc"))
    monkeypatch.setattr("video.composer.check_ffmpeg_available", lambda: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr("video_engine.pipeline.render_scene_video", fake_render)

    class _FakeStorage:
        def job_dir(self, jid: int) -> Path:
            d = tmp_path / f"job_{jid}"
            d.mkdir(parents=True, exist_ok=True)
            return d

        def asset_path(self, jid: int, name: str):
            return f"jobs/{jid}/{name}", str(self.job_dir(jid) / name)

        def put_bytes(self, key: str, data: bytes):
            pass

    w = object.__new__(worker_mod.VideoWorker)
    w.storage = _FakeStorage()
    w._cancel_checker = lambda jid, min_interval=0.0: (lambda: False)

    status = w._process_free_engine_job({
        "id": 901,
        "company_id": co["id"],
        "prompt": "Saudi accounting and financial advisory commercial in Riyadh.",
        "settings": {
            "engine_style": "commercial_3d",
            "video_mode": "commercial_3d",
            "duration": 12,
            "aspect_ratio": "16:9",
            "voiceover_language": "en",
            "platform": "linkedin",
        },
    })
    assert status == "COMPLETED"
    assert seen["style"] == "commercial_3d"
    assert seen["strict_style"] is True
    assert seen["production_plan"] is not None

    report = json.loads((tmp_path / "job_901" / "render_report.json").read_text(encoding="utf-8"))
    assert report["requested_style"] == "commercial_3d"
    assert report["rendered_style"] == "commercial_3d"
    assert report["production_plan_used"] is True
    db._ready.clear()


def test_storyboard_resolves_logo_from_company_brand_assets_with_tenant_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from video_engine.storyboard_director import resolve_brand_palette

    test_db = tmp_path / "p3_logo.db"
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", test_db)
    db._ready.clear()
    db.init_db()

    co_a = db.create_company(
        email="a@tenant.test",
        password_hash="pw",
        company_name="Tenant Alpha",
        what_they_do="Accounting",
        audience="SMEs",
        offer="",
        proof="",
        voice="",
        brand_colors="#0b3842",
        website="https://alpha.test",
    )
    co_b = db.create_company(
        email="b@tenant.test",
        password_hash="pw",
        company_name="Tenant Beta",
        what_they_do="Logistics",
        audience="Enterprises",
        offer="",
        proof="",
        voice="",
        brand_colors="#1a2b3c",
        website="https://beta.test",
    )
    logo_a = tmp_path / "alpha_logo.png"
    logo_a.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
    db.add_brand_asset(
        company_id=co_a["id"],
        asset_type="logo",
        label="Alpha Logo",
        storage_key=str(logo_a),
        content_type="image/png",
    )

    pal_a = resolve_brand_palette(co_a)
    pal_b = resolve_brand_palette(co_b)
    assert Path(pal_a.logo_path).resolve() == logo_a.resolve()
    assert pal_b.logo_path == ""
    db._ready.clear()


def test_storyboard_forwards_locked_tagline_and_voiceover():
    from video_engine.storyboard_director import build_commercial_storyboard

    company = {
        "company_name": "BlueLedger Advisory & CPAs",
        "what_they_do": "Accounting, audit, and advisory.",
        "audience": "Saudi executives",
        "website": "https://blueledger.sa/",
    }
    sb = build_commercial_storyboard(
        company,
        "Corporate advisory promo",
        duration=12.0,
        language="en",
        locked_tagline="Your Partner in Financial Confidence.",
        locked_voiceover="Exact locked narration script for testing.",
    )
    assert sb.palette.tagline == "Your Partner in Financial Confidence."
    assert sb.beats[-1].subtext == "Your Partner in Financial Confidence."
    assert sb.full_script == "Exact locked narration script for testing."

    sb_default = build_commercial_storyboard(company, "Corporate advisory promo", duration=12.0, language="en")
    assert sb_default.palette.tagline == "Excellence You Can Trust."
    assert "BlueLedger" in sb_default.full_script


def test_music_track_validation_and_ambient_fallback(tmp_path: Path):
    from video_engine.production_engine import _resolve_music_track

    work = tmp_path / "work"
    work.mkdir()
    allowed = (Path("assets/music").resolve(), work.resolve())

    # None -> ambient fallback
    p_none, src_none = _resolve_music_track(None, work, 2.0, allowed)
    assert src_none == "ambient_fallback"
    assert p_none.is_file() and p_none.stat().st_size > 0

    # Valid custom file inside work dir -> custom
    custom = work / "track.wav"
    custom.write_bytes(b"RIFF" + b"0" * 100)
    p_custom, src_custom = _resolve_music_track(custom, work, 2.0, allowed)
    assert src_custom == "custom"
    assert p_custom == custom.resolve()

    # Valid repo music asset -> custom
    repo_music = Path("assets/music/corporate.wav")
    if repo_music.is_file():
        p_repo, src_repo = _resolve_music_track(repo_music, work, 2.0, allowed)
        assert src_repo == "custom"
        assert p_repo == repo_music.resolve()

    # Invalid extension -> fallback
    bad_ext = work / "notes.txt"
    bad_ext.write_text("not audio", encoding="utf-8")
    _, src_ext = _resolve_music_track(bad_ext, work, 2.0, allowed)
    assert src_ext == "ambient_fallback"

    # Outside allowed root -> fallback
    outside_dir = tmp_path / "other_tenant"
    outside_dir.mkdir()
    outside = outside_dir / "secret.wav"
    outside.write_bytes(b"RIFF" + b"0" * 100)
    _, src_out = _resolve_music_track(outside, work, 2.0, allowed)
    assert src_out == "ambient_fallback"

    # Missing file -> fallback
    _, src_miss = _resolve_music_track(work / "missing.wav", work, 2.0, allowed)
    assert src_miss == "ambient_fallback"


def test_pipeline_forwards_locked_fields_and_music_to_production_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from video_engine.pipeline import render_scene_video

    captured: dict = {}

    def fake_produce(**kwargs):
        captured.update(kwargs)
        out = Path(kwargs["output_path"])
        out.write_bytes(b"mp4")
        return {
            "output_path": str(out),
            "storyboard_path": str(out.with_name(f"{out.stem}_storyboard.json")),
            "srt_path": str(out.with_suffix(".srt")),
            "ass_path": str(out.with_suffix(".ass")),
            "duration": kwargs["duration"],
            "voice_seconds": 11.2,
            "environment": "financial_office",
            "culture": "saudi",
            "script": kwargs["locked_voiceover"],
            "tagline": kwargs["locked_tagline"],
            "logo_path": "",
            "music_source": "custom",
            "music_path": str(kwargs["music"]),
            "size_mb": 0.01,
        }

    monkeypatch.setattr("video_engine.production_engine.produce_commercial_video", fake_produce)
    monkeypatch.setattr("video_engine.qc_engine.extract_thumbnail", lambda *a, **kw: None)
    monkeypatch.setattr("video_engine.qc_engine.run_quality_control", lambda *a, **kw: {"overall": "PASS"})

    music_file = tmp_path / "custom.wav"
    music_file.write_bytes(b"RIFF" + b"0" * 100)
    res = render_scene_video(
        company={"id": 1, "company_name": "BlueLedger Advisory & CPAs"},
        brief="Saudi advisory promo",
        output_path=tmp_path / "out.mp4",
        aspect_ratio="16:9",
        seconds=12.0,
        language="en",
        voice_gender="male",
        style="commercial_3d",
        locked_voiceover="Exact narration.",
        locked_tagline="Your Partner in Financial Confidence.",
        music=music_file,
    )
    assert captured["locked_voiceover"] == "Exact narration."
    assert captured["locked_tagline"] == "Your Partner in Financial Confidence."
    assert captured["music"] == music_file
    assert res.script == "Exact narration."
    assert res.style == "commercial_3d"


def test_website_validation_never_displays_email():
    from video_engine.storyboard_director import _sanitize_website, resolve_brand_palette

    assert _sanitize_website("https://abdulbais@blueledger.sa") == ""
    assert _sanitize_website("info@example.com") == ""
    assert _sanitize_website("not a url") == ""
    assert _sanitize_website("localhost") == ""
    assert _sanitize_website("https://blueledger.sa/") == "blueledger.sa"
    assert _sanitize_website("http://example.org/services/") == "example.org/services"

    pal = resolve_brand_palette({
        "company_name": "BlueLedger CPA",
        "website": "https://abdulbais@blueledger.sa",
    })
    assert pal.website == ""


def test_glass_card_text_wrapping_and_word_boundary_trim():
    from PIL import Image, ImageDraw
    from video_engine.motion_graphics import load_font
    from video_engine.production_engine import _wrap_text
    from video_engine.storyboard_director import _trim_words

    assert not _trim_words("Small and medium-sized businesses in Riyadh", 28).endswith("busines")
    img = Image.new("RGBA", (640, 200), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    font = load_font(16)
    lines = _wrap_text(d, "Trusted support for Small and medium-sized businesses in Riyadh.", font, max_width=240, max_lines=2)
    assert 1 <= len(lines) <= 2
    assert "Trusted support" in lines[0]


def test_requirements_parser_accepts_inline_and_multiline_locked_fields():
    from video_engine.requirements_engine import extract_locked_tagline, extract_locked_voiceover

    multiline = (
        "Create a 12-second promo.\n"
        "VOICEOVER: Line-based narration script.\n"
        "TAGLINE: Line-based tagline."
    )
    assert extract_locked_voiceover(multiline) == ("Line-based narration script.", True)
    assert extract_locked_tagline(multiline) == ("Line-based tagline.", True)

    inline_quoted = (
        'Create a 12-second promo. VOICEOVER: "Inline narration script." '
        'TAGLINE: "Inline tagline."'
    )
    assert extract_locked_voiceover(inline_quoted) == ("Inline narration script.", True)
    assert extract_locked_tagline(inline_quoted) == ("Inline tagline.", True)

    inline_unquoted = "Create a promo. VOICEOVER: Unquoted narration. TAGLINE: Unquoted tagline."
    assert extract_locked_voiceover(inline_unquoted) == ("Unquoted narration.", True)
    assert extract_locked_tagline(inline_unquoted) == ("Unquoted tagline.", True)


def test_arabic_shaping_and_mixed_text_preservation():
    from video_engine.motion_graphics import has_arabic, shape_text

    assert has_arabic("شريكك الموثوق") is True
    assert has_arabic("BlueLedger CPA") is False
    en = "BlueLedger Advisory & CPAs"
    assert shape_text(en) == en
    ar = "شريكك الموثوق في النجاح المالي."
    shaped = shape_text(ar)
    assert shaped != ar  # reshaped & BiDi-ordered
    mixed = "شركة BlueLedger في الرياض"
    shaped_mixed = shape_text(mixed)
    assert "BlueLedger" in shaped_mixed


def test_endcard_wraps_arabic_tagline_across_aspect_ratios():
    from PIL import Image
    from video_engine.motion_graphics import draw_brand_endcard
    from video_engine.storyboard_director import BrandPalette

    pal = BrandPalette(
        company_name="BlueLedger CPA",
        website="",
        tagline="شريكك الموثوق في النجاح المالي والنمو المستدام للشركات.",
        primary=(11, 56, 66),
        secondary=(16, 38, 62),
        accent=(46, 196, 212),
    )
    for w, h in ((1280, 720), (720, 1280), (1080, 1080)):
        canvas = Image.new("RGBA", (w, h), (15, 35, 50, 255))
        draw_brand_endcard(canvas, pal, reveal=1.0)
        assert canvas.size == (w, h)


def test_glass_promo_rejects_email_website():
    from video_engine.renderers.glass_promo import _resolve_tenant_branding

    _name, website, _tag, _logo = _resolve_tenant_branding({
        "id": 1,
        "company_name": "BlueLedger CPA",
        "website": "https://abdulbais@blueledger.sa",
    })
    assert website == ""
    _name2, website2, _tag2, _logo2 = _resolve_tenant_branding({
        "id": 1,
        "company_name": "BlueLedger CPA",
        "website": "https://blueledger.sa/",
    })
    assert website2 == "blueledger.sa"


def test_scene_js_has_responsive_camera_framing():
    js = Path("assets/3d/scene.js").read_text(encoding="utf-8")
    assert "let aspectScale = 0.82;" in js
    assert "aspect < 0.9" in js
    assert "aspect < 1.45" in js
