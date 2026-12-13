"""Modular CPU-friendly animated business video engine (Pillow + FFmpeg)."""

from video.animated.planner import (
    ANIMATION_STYLES,
    VISUAL_THEMES,
    AnimatedScene,
    AnimatedScenePlan,
    plan_animated_scenes,
)
from video.animated.renderer import (
    AnimatedRenderError,
    AnimatedRenderResult,
    render_animated_video,
)

__all__ = [
    "ANIMATION_STYLES",
    "AnimatedRenderError",
    "AnimatedRenderResult",
    "AnimatedScene",
    "AnimatedScenePlan",
    "VISUAL_THEMES",
    "plan_animated_scenes",
    "render_animated_video",
]
