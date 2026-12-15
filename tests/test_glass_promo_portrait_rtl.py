"""Regression tests for Glass Promo 9:16 portrait font scaling and Arabic step localization."""

from __future__ import annotations

from pathlib import Path

from video_engine.motion_graphics import has_arabic, shape_text
from video_engine.renderers.glass_promo import ARABIC_STEPS, DEFAULT_STEPS


def test_arabic_steps_mirror_default_steps_and_contain_arabic():
    assert len(ARABIC_STEPS) == len(DEFAULT_STEPS) == 3
    for ar, en in zip(ARABIC_STEPS, DEFAULT_STEPS):
        assert ar.num == en.num
        assert ar.bars == en.bars
        assert has_arabic(ar.label)
        assert has_arabic(ar.title)
        assert has_arabic(ar.subtitle)
        assert shape_text(ar.label) != ar.label


def test_glass_promo_uses_min_wh_scaling_and_portrait_layout():
    src = Path("video_engine/renderers/glass_promo.py").read_text(encoding="utf-8")
    assert "ref = min(w, h)" in src
    assert "int(ref * 0.048)" in src
    assert "int(ref * 0.028)" in src
    assert "active_steps = ARABIC_STEPS if language == \"ar\" else DEFAULT_STEPS" in src
    assert "max_lines=2 if portrait_mode else 1" in src
    assert "max_lines=3 if portrait_mode else 2" in src
