"""Platform-Intelligent Social Media Strategy & Evergreen Hashtag Engine.

Produces distinct, configurable strategy packages for LinkedIn, Facebook,
Instagram Reels, X (Twitter), and TikTok without fabricating trend rankings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PlatformProfile:
    platform: str
    display_name: str
    default_aspect_ratio: str
    recommended_duration_range: tuple[int, int]
    audience: str
    tone: str
    hook_style: str
    cta_style: str
    max_hashtags: int
    subtitle_safe_zone: dict[str, float]
    direct_publishing_implemented: bool
    publishing_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PLATFORM_PROFILES: dict[str, PlatformProfile] = {
    "linkedin": PlatformProfile(
        platform="linkedin",
        display_name="LinkedIn",
        default_aspect_ratio="16:9",
        recommended_duration_range=(30, 60),
        audience="CEOs, CFOs, business owners, finance leaders, and corporate decision-makers.",
        tone="Professional, credible, insightful, and trust-building.",
        hook_style="Executive business insight or high-stakes financial challenge.",
        cta_style="Connect or schedule a consultation.",
        max_hashtags=5,
        subtitle_safe_zone={"bottom_margin_pct": 0.08, "top_margin_pct": 0.06},
        direct_publishing_implemented=True,
        publishing_note="Live OAuth + REST publishing integration enabled.",
    ),
    "facebook": PlatformProfile(
        platform="facebook",
        display_name="Facebook",
        default_aspect_ratio="1:1",
        recommended_duration_range=(15, 60),
        audience="Business owners, local organizations, entrepreneurs, and community viewers.",
        tone="Clear, relatable, story-driven, and shareable.",
        hook_style="Relatable everyday business question or scenario.",
        cta_style="Ask a question or invite a message/visit.",
        max_hashtags=5,
        subtitle_safe_zone={"bottom_margin_pct": 0.12, "top_margin_pct": 0.06},
        direct_publishing_implemented=False,
        publishing_note="Meta Graph API publishing not connected yet; download MP4 and caption to post.",
    ),
    "instagram": PlatformProfile(
        platform="instagram",
        display_name="Instagram Reels",
        default_aspect_ratio="9:16",
        recommended_duration_range=(15, 45),
        audience="Mobile-first entrepreneurs, young professionals, and brand followers.",
        tone="Crisp, visual-first, energetic yet polished.",
        hook_style="Immediate first-second visual & value hook.",
        cta_style="Save, share, or tap the link in bio.",
        max_hashtags=6,
        subtitle_safe_zone={"bottom_margin_pct": 0.30, "top_margin_pct": 0.14},
        direct_publishing_implemented=False,
        publishing_note="Instagram Graph publishing not connected yet; download MP4 and caption to post.",
    ),
    "x": PlatformProfile(
        platform="x",
        display_name="X (Twitter)",
        default_aspect_ratio="16:9",
        recommended_duration_range=(15, 45),
        audience="Professionals, industry commentators, and fast-moving business discussions.",
        tone="Concise, direct, sharp, and discussion-oriented.",
        hook_style="One-line thesis or surprising financial takeaway.",
        cta_style="Invite replies or link to resource.",
        max_hashtags=3,
        subtitle_safe_zone={"bottom_margin_pct": 0.10, "top_margin_pct": 0.06},
        direct_publishing_implemented=False,
        publishing_note="X API media publishing not connected yet; download MP4 and caption to post.",
    ),
    "tiktok": PlatformProfile(
        platform="tiktok",
        display_name="TikTok",
        default_aspect_ratio="9:16",
        recommended_duration_range=(15, 45),
        audience="Mobile-first viewers, entrepreneurs, and short-form educational learners.",
        tone="Authentic, fast-paced, educational, and approachable.",
        hook_style="Pattern-interrupt opening statement in the first 2 seconds.",
        cta_style="Follow for more tips or comment your question.",
        max_hashtags=5,
        subtitle_safe_zone={"bottom_margin_pct": 0.34, "top_margin_pct": 0.14},
        direct_publishing_implemented=False,
        publishing_note="TikTok Content Posting API not connected yet; download MP4 and caption to post.",
    ),
}


def get_platform_profile(platform: str) -> PlatformProfile:
    key = (platform or "linkedin").strip().lower()
    if key in ("twitter", "x/twitter"):
        key = "x"
    elif key in ("reels", "instagram_reels", "ig"):
        key = "instagram"
    return PLATFORM_PROFILES.get(key, PLATFORM_PROFILES["linkedin"])


def build_evergreen_hashtags(company: dict[str, Any] | None, platform: str) -> dict[str, Any]:
    """Return honest evergreen hashtags with selection rationale (never claims fake trend status)."""
    profile = get_platform_profile(platform)
    c = company or {}
    name = "".join(ch for ch in str(c.get("company_name") or "Brand") if ch.isalnum())
    text = f"{c.get('what_they_do') or ''} {c.get('audience') or ''}".lower()

    tags: list[dict[str, str]] = []
    if name:
        tags.append({"tag": f"#{name}", "category": "brand", "reason": "Brand discovery & recall."})
    if any(w in text for w in ("account", "audit", "cpa", "tax", "financ")):
        tags.extend([
            {"tag": "#Accounting", "category": "industry", "reason": "Core service category."},
            {"tag": "#FinancialAdvisory", "category": "industry", "reason": "High-value decision-maker topic."},
            {"tag": "#Auditing", "category": "niche", "reason": "Trust & compliance positioning."},
        ])
    if any(w in text for w in ("saudi", "riyadh", "ksa", "jeddah", "zatca", "vision 2030")):
        tags.append({"tag": "#SaudiArabia", "category": "location", "reason": "Target regional market."})
    tags.append({"tag": "#BusinessGrowth", "category": "audience", "reason": "Primary executive outcome."})

    selected = tags[: profile.max_hashtags]
    return {
        "platform": profile.platform,
        "hashtags": [t["tag"] for t in selected],
        "details": selected,
        "trend_verified": False,
        "source": "evergreen_relevant",
        "note": "No live trend API connected; selected evergreen industry, brand, and location hashtags.",
    }


def build_platform_package(
    *,
    company: dict[str, Any] | None,
    platform: str,
    topic: str = "",
    script: str = "",
    objective: str = "",
) -> dict[str, Any]:
    """Generate a distinct platform-specific strategy package."""
    from video.intelligence import generate_platform_caption

    profile = get_platform_profile(platform)
    hashtag_bundle = build_evergreen_hashtags(company, profile.platform)
    cap_res = generate_platform_caption(
        company=company or {},
        platform=profile.platform,
        prompt=script or topic or objective,
    )
    return {
        "platform": profile.platform,
        "profile": profile.to_dict(),
        "video_config": {
            "aspect_ratio": profile.default_aspect_ratio,
            "recommended_duration_range": list(profile.recommended_duration_range),
            "subtitle_safe_zone": profile.subtitle_safe_zone,
        },
        "caption": cap_res.get("caption", ""),
        "hashtags": hashtag_bundle,
        "hook_strategy": profile.hook_style,
        "cta_strategy": profile.cta_style,
        "direct_publishing_implemented": profile.direct_publishing_implemented,
        "publishing_note": profile.publishing_note,
    }
