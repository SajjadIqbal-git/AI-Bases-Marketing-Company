"""Scene planner for company-aware, Saudi-validated animated videos."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from guidelines.brand_guidelines import resolve_brand_guidelines
from video.cultural import validate_video_content

ANIMATION_STYLES: dict[str, str] = {
    "brand_intro": "Logo & Brand Introduction",
    "promo": "Product & Service Promo",
    "explainer": "Explainer Multi-Scene",
    "typography": "Business Kinetic Typography",
}

VISUAL_THEMES: dict[str, str] = {
    "executive_navy": "Executive Navy",
    "saudi_sand": "Saudi Warm Sand",
    "clean_light": "Clean Corporate Light",
    "dark_slate": "Dark Executive Slate",
}

SUPPORTED_ANIMATED_DURATIONS = (5, 10, 15)
SUPPORTED_ANIMATED_ASPECTS = ("16:9", "9:16", "1:1")
MAX_SCENES = 4


@dataclass(frozen=True)
class AnimatedScene:
    index: int
    duration_seconds: float
    kicker: str
    headline: str
    subtext: str
    show_logo: bool
    transition: str = "fade"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnimatedScenePlan:
    brand_slug: str
    company_name: str
    animation_style: str
    visual_theme: str
    aspect_ratio: str
    total_duration_seconds: int
    scenes: tuple[AnimatedScene, ...] = field(default_factory=tuple)
    cultural_passed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "brand_slug": self.brand_slug,
            "company_name": self.company_name,
            "animation_style": self.animation_style,
            "visual_theme": self.visual_theme,
            "aspect_ratio": self.aspect_ratio,
            "total_duration_seconds": self.total_duration_seconds,
            "scenes": [s.to_dict() for s in self.scenes],
            "cultural_passed": self.cultural_passed,
        }


def plan_animated_scenes(
    company: dict[str, Any] | None,
    *,
    prompt: str,
    animation_style: str = "brand_intro",
    visual_theme: str = "executive_navy",
    duration: int = 5,
    aspect_ratio: str = "16:9",
) -> AnimatedScenePlan:
    if animation_style not in ANIMATION_STYLES:
        raise ValueError(f"Unsupported animation_style: {animation_style}")
    if visual_theme not in VISUAL_THEMES:
        raise ValueError(f"Unsupported visual_theme: {visual_theme}")
    if duration not in SUPPORTED_ANIMATED_DURATIONS:
        raise ValueError(f"Unsupported duration {duration}s. Allowed: {SUPPORTED_ANIMATED_DURATIONS}")
    if aspect_ratio not in SUPPORTED_ANIMATED_ASPECTS:
        raise ValueError(f"Unsupported aspect_ratio {aspect_ratio}. Allowed: {SUPPORTED_ANIMATED_ASPECTS}")

    clean_prompt = (prompt or "").strip()
    validation = validate_video_content(
        company,
        scene_prompt=clean_prompt,
        script_en=clean_prompt,
    )
    if not validation["passed"]:
        issues = validation["scene_report"]["issues"] + validation["script_report"]["issues"]
        msg = "; ".join(i["explanation"] for i in issues if i["severity"] == "error")
        raise ValueError(f"Saudi cultural validation failed: {msg}")

    brand = resolve_brand_guidelines(company)
    offer = str((company or {}).get("offer") or brand.industry)[:110]
    proof = str((company or {}).get("proof") or brand.positioning)[:110]
    website = str((company or {}).get("website") or brand.website or "").strip()

    if duration == 5:
        scenes = (
            AnimatedScene(
                index=1,
                duration_seconds=2.5,
                kicker=brand.official_name,
                headline=clean_prompt[:90] or offer,
                subtext=brand.industry[:80],
                show_logo=True,
                transition="fade",
            ),
            AnimatedScene(
                index=2,
                duration_seconds=2.5,
                kicker=ANIMATION_STYLES[animation_style],
                headline=proof[:90],
                subtext=website or brand.market,
                show_logo=True,
                transition="fade",
            ),
        )
    else:
        # 10s or 15s -> 3 scenes (bounded <= MAX_SCENES)
        s_dur = round(duration / 3.0, 2)
        scenes = (
            AnimatedScene(
                index=1,
                duration_seconds=s_dur,
                kicker=brand.official_name,
                headline=clean_prompt[:90] or brand.industry[:90],
                subtext=brand.market,
                show_logo=True,
                transition="fade",
            ),
            AnimatedScene(
                index=2,
                duration_seconds=s_dur,
                kicker="How We Help",
                headline=offer,
                subtext=proof,
                show_logo=False,
                transition="fade",
            ),
            AnimatedScene(
                index=3,
                duration_seconds=round(duration - (2 * s_dur), 2),
                kicker="Connect With Us",
                headline=brand.official_name,
                subtext=website or brand.positioning[:90],
                show_logo=True,
                transition="fade",
            ),
        )

    return AnimatedScenePlan(
        brand_slug=brand.slug,
        company_name=brand.official_name,
        animation_style=animation_style,
        visual_theme=visual_theme,
        aspect_ratio=aspect_ratio,
        total_duration_seconds=duration,
        scenes=scenes[:MAX_SCENES],
        cultural_passed=True,
    )
