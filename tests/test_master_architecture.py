"""Comprehensive tests for the Master Architecture engines:
- Video Requirement Intelligence Engine (locked VOICEOVER/TAGLINE, negatives, prompt-vs-UI conflicts)
- Storyboard-driven Saudi character continuity
- Platform Intelligence Engine (all 5 platforms, distinct configs, honest evergreen hashtags)
- QC Engine & Thumbnail Extraction against the real verified 40s 3D MP4
"""

from pathlib import Path

from dotenv import load_dotenv

from video_engine.captions import contains_production_instructions
from video_engine.platform_intelligence import PLATFORM_PROFILES, build_platform_package
from video_engine.qc_engine import extract_thumbnail, run_quality_control
from video_engine.renderers.choreography import choose_character
from video_engine.requirements_engine import extract_video_requirements

BLUELEDGER = {
    "company_name": "BlueLedger CPA",
    "what_they_do": "Professional accounting, trusted auditing, and strategic financial advisory in Saudi Arabia.",
    "audience": "CEOs, CFOs, and SMEs in Saudi Arabia.",
    "brand_colors": "Navy Blue (#123B73), Royal Blue (#1769AA), Sky Blue (#49A5E8), White (#FFFFFF)",
    "website": "https://blueledger.sa/",
}


def test_locked_voiceover_tagline_and_negatives():
    prompt = (
        "STYLE: 3D Character Animation\n"
        "DURATION: 40 seconds\n"
        "SCENE 1 (0-8s): A Saudi male financial advisor in a Riyadh office. No visible faces. No lip-sync.\n"
        "SCENE 2 (8-16s): A Saudi female financial consultant analyzing a dashboard. No text over the presenter.\n"
        "VOICEOVER: Financial clarity starts with trusted accounting and auditing. Partner with BlueLedger CPA today.\n"
        "TAGLINE: Your Partner in Financial Confidence.\n"
    )
    req = extract_video_requirements(
        prompt,
        company=BLUELEDGER,
        platform="linkedin",
        ui_video_mode="animated",
        ui_animation_style="anim_3d",
        ui_duration=40,
    )
    assert req.locked_voiceover is True
    assert req.voiceover == "Financial clarity starts with trusted accounting and auditing. Partner with BlueLedger CPA today."
    assert req.locked_tagline is True
    assert req.tagline == "Your Partner in Financial Confidence."
    assert len(req.scenes) == 2
    assert "no_visible_faces" in req.negative_constraints
    assert "no_lip_sync" in req.negative_constraints
    assert "no_text_over_presenter" in req.negative_constraints
    assert "saudi_male_advisor" in req.characters
    assert "saudi_female_consultant" in req.characters
    assert req.conflicts == []


def test_prompt_ui_conflict_detection():
    req = extract_video_requirements(
        "Create a 15-second ultra-realistic cinematic video in 9:16 vertical format for BlueLedger CPA.",
        company=BLUELEDGER,
        platform="instagram",
        ui_video_mode="animated",
        ui_animation_style="anim_3d",
        ui_duration=40,
        ui_aspect_ratio="16:9",
    )
    fields = {c.field for c in req.conflicts}
    assert "duration" in fields
    assert "video_mode" in fields
    assert "aspect_ratio" in fields
    # Priority order: explicit prompt wins
    assert req.duration == 15
    assert req.video_mode == "realistic"
    assert req.aspect_ratio == "9:16"


def test_storyboard_character_continuity():
    c0 = choose_character("A Saudi male financial advisor reviews reports in an office.", previous=None)
    assert c0 == "male_thobe_shemagh"
    # Follow-up scene with no new person keeps continuity:
    c1 = choose_character("Close-up of financial charts and accounting documents.", previous=c0)
    assert c1 == "male_thobe_shemagh"
    # Explicit transition to female consultant:
    c2 = choose_character("A Saudi female financial consultant analyzes a dashboard.", previous=c1)
    assert c2 == "female_abaya_navy"
    # CTA with no new person preserves the female consultant:
    c3 = choose_character("Branded closing screen with BlueLedger CPA logo.", previous=c2)
    assert c3 == "female_abaya_navy"
    # Explicit suit request switches to suit:
    c4 = choose_character("A male executive in a tailored suit presents growth metrics.", previous=c3)
    assert c4 == "male_suit"


def test_platform_intelligence_all_five_platforms():
    seen_ratios = {}
    for plat in ("linkedin", "facebook", "instagram", "x", "tiktok"):
        pkg = build_platform_package(
            company=BLUELEDGER,
            platform=plat,
            topic="Financial clarity for growing Saudi businesses",
        )
        assert pkg["platform"] == plat
        assert pkg["hashtags"]["trend_verified"] is False
        assert pkg["hashtags"]["source"] == "evergreen_relevant"
        assert len(pkg["hashtags"]["hashtags"]) <= PLATFORM_PROFILES[plat].max_hashtags
        assert not contains_production_instructions(pkg["caption"])
        seen_ratios[plat] = pkg["video_config"]["aspect_ratio"]
    assert seen_ratios["linkedin"] == "16:9"
    assert seen_ratios["instagram"] == "9:16"
    assert seen_ratios["tiktok"] == "9:16"
    assert seen_ratios["facebook"] == "1:1"
    # Only LinkedIn has live backend publishing
    assert PLATFORM_PROFILES["linkedin"].direct_publishing_implemented is True
    for plat in ("facebook", "instagram", "x", "tiktok"):
        assert PLATFORM_PROFILES[plat].direct_publishing_implemented is False


def test_qc_engine_and_thumbnail_on_real_40s_mp4():
    load_dotenv()
    mp4 = Path(r"C:\Users\USR01\.gemini\antigravity\brain\020442b4-571b-4ead-8c6b-4eca323ba70e\scratch\e2e_3d_v2\blueledger_3d_40s_v2.mp4")
    if not mp4.is_file():
        return
    thumb = mp4.with_name("blueledger_3d_40s_v2_thumb.png")
    extract_thumbnail(mp4, thumb, at_seconds=2.0)
    assert thumb.is_file() and thumb.stat().st_size > 10_000

    req = extract_video_requirements(
        "Create a 40-second 3D animated corporate promotional video for BlueLedger CPA. No lip-sync.",
        company=BLUELEDGER,
        platform="linkedin",
        ui_video_mode="animated",
        ui_animation_style="anim_3d",
        ui_duration=40,
    )
    report = run_quality_control(
        mp4,
        req,
        caption="Financial Clarity. Stronger Decisions. Partner with BlueLedger CPA today. #BlueLedgerCPA #SaudiArabia",
        actual_style="3d",
        srt_path=mp4.with_suffix(".srt"),
        ass_path=mp4.with_suffix(".ass"),
        thumbnail_path=thumb,
    )
    assert report["overall_status"] == "pass"
    assert report["actual_duration_seconds"] == 40.0
    assert all(c["status"] == "pass" for c in report["checks"])
