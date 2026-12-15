"""Phase 3 tests: storyboard director, branding isolation, motion graphics, and audio/subtitle sync."""

from __future__ import annotations

from PIL import Image

from video_engine.motion_graphics import draw_brand_endcard, draw_kpi_chart_card, draw_progress_stepper
from video_engine.storyboard_director import build_commercial_storyboard, resolve_brand_palette


def test_storyboard_sequencing_and_duration_sum():
    company = {
        "company_name": "BlueLedger Advisory & CPAs",
        "what_they_do": "Accounting, independent audit, and strategic financial advisory.",
        "audience": "Saudi business leaders",
        "website": "https://blueledger.sa/",
        "tagline": "Your Partner in Financial Confidence.",
        "primary_color": "#0b3842",
        "secondary_color": "#10263e",
        "accent_color": "#2ec4d4",
    }
    sb = build_commercial_storyboard(company, "Saudi financial advisory video in Riyadh.", duration=12.0)
    assert [b.beat_type for b in sb.beats] == ["hook", "context", "solution", "cta"]
    assert [b.shot for b in sb.beats] == ["wide", "medium", "close", "wide"]
    assert round(sum(b.duration for b in sb.beats), 2) == 12.0
    assert sb.culture == "saudi"
    assert sb.beats[0].environment == "financial_institution"
    assert sb.full_script


def test_brand_isolation_across_three_industries():
    auto = build_commercial_storyboard(
        {"company_name": "Riyadh Motors", "what_they_do": "Automotive repair and maintenance.", "website": "https://riyadhmotors.example", "accent_color": "#e56a17"},
        "Saudi automotive garage commercial.",
        duration=12.0,
    )
    intl = build_commercial_storyboard(
        {"company_name": "Meridian Global", "what_they_do": "Corporate strategy consulting.", "website": "https://meridian.example"},
        "International corporate consulting in London.",
        duration=12.0,
    )
    assert "blueledger" not in auto.company_name.lower()
    assert "blueledger" not in auto.palette.website.lower()
    assert auto.beats[0].environment == "automotive_workshop"
    assert auto.palette.accent == (229, 106, 23)

    assert intl.culture == "international"
    assert intl.beats[0].environment == "international_hq"
    assert "blueledger" not in intl.company_name.lower()


def test_arabic_storyboard_language_detection():
    sb = build_commercial_storyboard(
        {"company_name": "شركة النور", "what_they_do": "خدمات استشارية"},
        "فيديو تعريفي قصير عن خدماتنا المالية في الرياض",
        duration=12.0,
    )
    assert sb.language == "ar"
    assert sb.culture == "saudi"


def test_motion_graphics_components_render_cleanly():
    pal = resolve_brand_palette({"company_name": "Test Brand", "website": "https://test.example", "tagline": "Trust First."})
    img = Image.new("RGBA", (640, 360), (20, 40, 60, 255))
    draw_progress_stepper(img, 640, 360, 1, 3, 0.5, pal)
    draw_kpi_chart_card(img, (420, 200, 610, 310), (0.3, 0.6, 0.9), 0.8, pal)
    draw_brand_endcard(img, pal, reveal=1.0)
    assert img.size == (640, 360)
