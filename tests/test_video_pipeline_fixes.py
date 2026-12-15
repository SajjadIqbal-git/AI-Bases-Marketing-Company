"""Regression tests for animated mode separation, caption leak prevention, and stock filtering."""

from pathlib import Path

import pytest
from fastapi import HTTPException

from video.intelligence import generate_platform_caption
from video.router import ENGINE_ANIMATION_STYLES, free_engine_style
from video_engine.ai_clients import OFF_TOPIC_TAGS, stem
from video_engine.captions import contains_production_instructions, generate_platform_captions

BLUELEDGER = {
    "company_name": "BlueLedger CPA",
    "what_they_do": "Professional accounting, trusted auditing, and strategic financial advisory.",
    "audience": "Business leaders and SMEs in Saudi Arabia.",
    "brand_colors": "Navy Blue (#123B73), Royal Blue (#1769AA), Sky Blue (#49A5E8), White (#FFFFFF)",
    "website": "https://blueledger.sa/",
}


def test_animation_styles_exclude_realistic():
    assert "anim_realistic" not in ENGINE_ANIMATION_STYLES
    assert "anim_3d" in ENGINE_ANIMATION_STYLES
    assert "anim_2d" in ENGINE_ANIMATION_STYLES
    assert "anim_3d_motion" in ENGINE_ANIMATION_STYLES
    assert "anim_3d_explainer" in ENGINE_ANIMATION_STYLES


def test_free_engine_style_enforces_mode():
    assert free_engine_style("animated", "animated", "anim_3d") == "3d"
    assert free_engine_style("animated", "animated", "anim_3d_motion") == "3d"
    assert free_engine_style("animated", "animated", "anim_3d_explainer") == "3d"
    assert free_engine_style("animated", "animated", "anim_2d") == "2d"
    assert free_engine_style("realistic", "text_to_video", "") == "realistic"
    assert free_engine_style("realistic", "talking_avatar", "") == "3d"
    with pytest.raises(HTTPException) as exc:
        free_engine_style("animated", "animated", "anim_realistic")
    assert exc.value.status_code == 400


def test_create_html_dropdowns_and_progress_labels():
    jsx = Path("frontend/src/components/create/VideoWorkspace.jsx").read_text(encoding="utf-8")
    assert "anim_realistic" not in jsx
    assert 'useState("anim_3d")' in jsx
    assert '<option value="40">40 seconds</option>' in jsx
    assert '<option value="60">60 seconds</option>' in jsx
    assert "Style: ${jobStyleLabel} · Animation: ${jobAnimLabel}" in jsx


def test_caption_leak_detection():
    bad = "Generate a high-end, cinematic 40-second 3D animated corporate promotional video. Scene 1: Riyadh skyline."
    assert contains_production_instructions(bad)
    # Legitimate use of the word "video" must NOT be rejected.
    good = "Watch our latest video on building financial confidence across Saudi Arabia."
    assert contains_production_instructions(good) == []


def test_generate_platform_caption_never_leaks_prompt():
    raw_prompt = (
        "Generate a high-end, cinematic 40-second 3D animated corporate promotional video for BlueLedger CPA. "
        "Scene 1: Riyadh skyline. Camera movement: slow drone pan."
    )
    res = generate_platform_caption(company=BLUELEDGER, platform="linkedin", prompt=raw_prompt)
    primary = res["caption"]
    assert "Generate a high-end" not in primary
    assert "Perspective: Generate" not in primary
    assert not contains_production_instructions(primary)
    assert "BlueLedger" in primary


def test_generate_platform_captions_rejects_leaked_llm_output():
    def bad_llm(system: str, user: str) -> str:
        return '{"posts": {"linkedin": {"hook": "Generate a 3D animated promotional video.", "body": "Scene 1: office.", "cta": "Contact us.", "hashtags": {"broad": ["#Business"], "niche": ["#Accounting"], "local": ["#SaudiArabia"]}}}}'

    posts = generate_platform_captions(
        company=BLUELEDGER,
        script="Strong accounting drives confident growth.",
        topic="Financial clarity",
        platforms=["linkedin"],
        chat=bad_llm,
    )
    assert len(posts) == 1
    assert not contains_production_instructions(posts[0].caption)
    assert "Financial Clarity" in posts[0].caption


def test_stock_footage_blocks_abstract_and_kaleidoscope():
    for bad_tag in ("kaleidoscope", "fractal", "psychedelic", "abstract", "neon", "particle", "mandala", "disco", "purple"):
        assert stem(bad_tag) in OFF_TOPIC_TAGS


def test_parse_scene_requirements():
    from video_engine.compliance import parse_scene_requirements

    req = parse_scene_requirements(
        "A Saudi male business professional wearing a formal business suit in a modern Riyadh office, "
        "explaining financial growth. No lip-sync is required."
    )
    assert req.has_person is True
    assert req.wants_male is True
    assert req.wants_female is False
    assert req.saudi_context is True
    assert req.environment == "office"
    assert req.clothing_hint == "formal_business_suit"
    assert req.lip_sync_required is False

    req_female = parse_scene_requirements(
        "A Saudi female financial consultant wearing a modest abaya in a KAFD boardroom, without face close-up."
    )
    assert req_female.has_person is True
    assert req_female.wants_female is True
    assert req_female.wants_male is False
    assert req_female.saudi_context is True
    assert req_female.environment == "riyadh_skyline"
    assert req_female.clothing_hint == "saudi_modest_abaya"
    assert req_female.face_visible is False

    req_team = parse_scene_requirements("A team of executives discussing strategy in a boardroom meeting.")
    assert req_team.has_person is True
    assert req_team.wants_team is True
    assert req_team.environment == "boardroom"

    req_none = parse_scene_requirements("Motion graphics only, no people, abstract financial dashboard.")
    assert req_none.has_person is False


def test_overlay_safe_zone_never_overlaps_subject():
    from video_engine.compliance import compute_overlay_safe_zone

    for aspect in ("16:9", "1:1", "9:16"):
        for side in ("left", "right"):
            layout = compute_overlay_safe_zone(has_person=True, subject_side=side, aspect=aspect)
            assert layout.subject_zone is not None
            assert not layout.overlaps_subject(layout.text_zone)
            assert not layout.overlaps_subject(layout.subtitle_zone)

    no_person = compute_overlay_safe_zone(has_person=False, aspect="16:9")
    assert no_person.subject_zone is None
    assert not no_person.overlaps_subject(no_person.text_zone)


def test_validate_duration():
    from video_engine.compliance import validate_duration

    ok = validate_duration(40.8, 40.0, tolerance_seconds=1.5)
    assert ok["passed"] is True
    assert ok["delta_seconds"] == 0.8

    bad = validate_duration(32.0, 40.0, tolerance_seconds=1.5)
    assert bad["passed"] is False
    assert bad["delta_seconds"] == -8.0


def test_evaluate_capabilities_reports_honest_runtime():
    from dotenv import load_dotenv
    from video_engine.compliance import evaluate_capabilities

    load_dotenv()
    caps = evaluate_capabilities()
    assert caps["ffmpeg_available"] is True
    assert caps["three_js_procedural_3d"] is True
    assert caps["custom_glb_models_present"] is False
    assert caps["paid_talking_presenter_ready"] is False


def test_compositor_uses_configured_ffprobe_and_preset():
    src = Path("video_engine/compositor.py").read_text(encoding="utf-8")
    assert "ffprobe_bin()" in src
    assert "limits().ffmpeg_preset" in src
    assert '["ffprobe"' not in src


def test_pipeline_strict_style_enabled_by_default():
    import inspect
    from video_engine.pipeline import render_scene_video

    sig = inspect.signature(render_scene_video)
    assert sig.parameters["strict_style"].default is True

