"""Phase 2 tests: GLB manifest licensing, industry environments, cultural casting, and multi-character continuity."""

from __future__ import annotations

from video_engine.scene_director import (
    SUPPORTED_ENVIRONMENTS,
    detect_culture,
    direct_video,
    load_manifest,
    select_environment,
)


def test_glb_manifest_has_licensing_and_cpu_budgets():
    m = load_manifest()
    assert "licensing_policy" in m
    assert "CC0" in m["licensing_policy"]
    assert m["optimization_budget"]["max_texture_resolution"] <= 1024
    assert len(m["characters"]) >= 8
    assert len(m["environments"]) >= 10
    for item in m["characters"] + m["environments"]:
        assert item["id"] and item["file"] and "license" in item


def test_environment_selection_is_industry_specific():
    assert select_environment("Car repair and oil change service bay") == "automotive_workshop"
    assert select_environment("Modern hospital clinic with doctors") == "hospital"
    assert select_environment("Global hotel lobby and concierge") == "hotel"
    assert select_environment("Fine dining restaurant kitchen") == "restaurant"
    assert select_environment("Construction site with tower crane") == "construction_site"
    assert select_environment("International executive headquarters in London", culture="international") == "international_hq"
    assert select_environment("Accounting and audit firm advisory", culture="saudi") == "financial_institution"
    assert "automotive_workshop" in SUPPORTED_ENVIRONMENTS


def test_three_demo_briefs_produce_distinct_cultures_envs_and_interacting_pairs():
    auto = direct_video("Saudi automotive service commercial in Riyadh garage with mechanic and customer.")
    fin = direct_video("Saudi financial advisory commercial in Riyadh office for accounting firm.")
    intl = direct_video("International business commercial in London headquarters with global executives.")

    assert auto["culture"] == "saudi"
    assert auto["scenes"][0]["environment"] == "automotive_workshop"
    auto_presets = {c["preset"] for c in auto["scenes"][0]["characters"]}
    assert auto_presets == {"mechanic_coverall", "saudi_male_thobe_shemagh"}

    assert fin["culture"] == "saudi"
    assert fin["scenes"][0]["environment"] in ("financial_institution", "office")
    fin_presets = {c["preset"] for c in fin["scenes"][0]["characters"]}
    assert fin_presets == {"saudi_male_thobe_shemagh", "saudi_female_abaya_navy"}

    assert intl["culture"] == "international"
    assert intl["scenes"][0]["environment"] == "international_hq"
    intl_presets = {c["preset"] for c in intl["scenes"][0]["characters"]}
    assert intl_presets == {"intl_male_suit", "intl_female_blazer"}

    # Continuity IDs stay consistent across scenes of the same video:
    assert [c["continuity_id"] for c in auto["scenes"][0]["characters"]] == [
        c["continuity_id"] for c in auto["scenes"][1]["characters"]
    ]
    assert len(auto["scenes"][0]["characters"]) == 2
