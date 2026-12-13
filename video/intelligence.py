"""Platform-specific content intelligence, honest trend context, duration estimation, and AI video planning."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any

from guidelines.brand_guidelines import resolve_brand_guidelines
from video.providers.fal_provider import CAPABILITIES, H3_T2V_MODEL

PLATFORM_ALIASES: dict[str, str] = {
    "linkedin": "linkedin",
    "facebook": "facebook_page",
    "facebook_page": "facebook_page",
    "instagram": "instagram_reels",
    "instagram_reels": "instagram_reels",
    "tiktok": "tiktok",
    "x": "twitter_x",
    "twitter": "twitter_x",
    "twitter_x": "twitter_x",
}

PLATFORM_DEFAULTS: dict[str, dict[str, Any]] = {
    "linkedin": {
        "display_name": "LinkedIn",
        "content_type": "image_or_video",
        "recommended_aspect": "1:1",
        "hook_style": "Executive business insight backed by measurable outcomes",
        "cta_style": "Invite professional discussion or advisory consultation",
        "base_hashtags": ["#BusinessStrategy", "#CorporateLeadership", "#FinancialAdvisory"],
        "saudi_hashtags": ["#SaudiBusiness", "#Vision2030", "#RiyadhBusiness"],
    },
    "facebook_page": {
        "display_name": "Facebook",
        "content_type": "video",
        "recommended_aspect": "1:1",
        "hook_style": "Clear, relatable business problem and practical solution",
        "cta_style": "Learn how our team helps your business grow — message us today",
        "base_hashtags": ["#BusinessGrowth", "#SmallBusinessTips", "#CorporateAdvisory"],
        "saudi_hashtags": ["#SaudiEnterprises", "#KSA", "#ZATCA"],
    },
    "instagram_reels": {
        "display_name": "Instagram",
        "content_type": "video",
        "recommended_aspect": "9:16",
        "hook_style": "High-impact visual opening hook in the first 2 seconds",
        "cta_style": "Save this Reel for your finance team and follow for weekly insights",
        "base_hashtags": ["#ReelsBusiness", "#FinanceTips", "#BrandGrowth"],
        "saudi_hashtags": ["#SaudiReels", "#Riyadh", "#Vision2030"],
    },
    "tiktok": {
        "display_name": "TikTok",
        "content_type": "video",
        "recommended_aspect": "9:16",
        "hook_style": "Fast, punchy opening question or bold 3-second statement",
        "cta_style": "Follow for more quick business & compliance breakdowns",
        "base_hashtags": ["#BusinessTok", "#FinanceExplained", "#LearnOnTikTok"],
        "saudi_hashtags": ["#SaudiBusiness", "#Riyadh", "#EntrepreneurKSA"],
    },
    "twitter_x": {
        "display_name": "X (Twitter)",
        "content_type": "video",
        "recommended_aspect": "16:9",
        "hook_style": "Crisp, informative takeaway fit for fast timeline reading",
        "cta_style": "Watch the breakdown and share with your leadership team",
        "base_hashtags": ["#FinTech", "#CorporateGovernance"],
        "saudi_hashtags": ["#SaudiEconomy", "#Vision2030"],
    },
}


def normalize_platform(platform: str | None) -> str:
    raw = (platform or "").strip().lower()
    if raw in PLATFORM_ALIASES:
        return PLATFORM_ALIASES[raw]
    return raw


def _is_saudi_context(company: dict[str, Any] | None, prompt: str) -> bool:
    blob = " ".join(
        str(x or "")
        for x in (
            (company or {}).get("what_they_do"),
            (company or {}).get("audience"),
            (company or {}).get("offer"),
            prompt,
        )
    ).lower()
    return any(k in blob for k in ("saudi", "riyadh", "jeddah", "ksa", "zatca", "socpa", "vision 2030", "الرياض", "السعود"))


def get_platform_trend_context(platform: str, company: dict[str, Any] | None = None, prompt: str = "") -> dict[str, Any]:
    """Return honest platform trend intelligence with explicit fallback attribution."""
    norm = normalize_platform(platform)
    meta = PLATFORM_DEFAULTS.get(norm, PLATFORM_DEFAULTS["facebook_page"])
    saudi = _is_saudi_context(company, prompt)
    hashtags = list(meta["base_hashtags"])
    if saudi:
        hashtags.extend(meta["saudi_hashtags"])
    return {
        "platform": norm,
        "display_name": meta["display_name"],
        "live_trends_available": False,
        "trend_source": "platform_industry_knowledge_fallback",
        "trend_note": (
            "Live platform trending-topic APIs require restricted enterprise access; "
            "using verified platform format intelligence and industry context."
        ),
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "recommended_aspect_ratio": meta["recommended_aspect"],
        "hook_style": meta["hook_style"],
        "cta_style": meta["cta_style"],
        "suggested_hashtags": hashtags[:5],
        "saudi_context_applied": saudi,
    }


def recommend_duration(
    *,
    prompt: str,
    platform: str,
    video_mode: str = "animated",
    model: str | None = None,
    voiceover_language: str = "none",
) -> dict[str, Any]:
    """Estimate optimal video duration within actual provider capabilities."""
    norm = normalize_platform(platform)
    words = len(re.findall(r"\S+", prompt or ""))
    lower = (prompt or "").lower()

    detail_keywords = (
        "explain", "explainer", "guide", "step", "steps", "how to", "compliance",
        "reporting", "audit", "governance", "detailed", "breakdown", "overview",
        "strategy", "tutorial", "تحليل", "شرح", "تفاصيل",
    )
    promo_keywords = ("promo", "offer", "launch", "announce", "discount", "intro", "brand")

    complexity_score = words
    if any(k in lower for k in detail_keywords):
        complexity_score += 22
    if any(k in lower for k in promo_keywords):
        complexity_score += 6
    if voiceover_language in ("en", "ar"):
        complexity_score += 8

    if complexity_score >= 42:
        ideal = 45
        reason = "Detailed explanation / multi-point business story suits a ~45-second video."
    elif complexity_score >= 22:
        ideal = 30
        reason = "Product or service explanation fits a ~30-second multi-scene flow."
    elif complexity_score >= 10:
        ideal = 15
        reason = "Focused promotional message fits a ~15-second video."
    else:
        ideal = 10
        reason = "Short, punchy brand highlight fits a ~10-second clip."

    if norm in ("tiktok", "twitter_x") and ideal > 30:
        ideal = 30
        reason += f" Adjusted to {ideal}s for {PLATFORM_DEFAULTS[norm]['display_name']} pacing."

    provider_limit_applied = False
    if video_mode == "realistic":
        caps = CAPABILITIES.get(model or H3_T2V_MODEL) or CAPABILITIES[H3_T2V_MODEL]
        supported = sorted(caps.supported_durations)
        chosen = min(supported, key=lambda d: abs(d - ideal))
        if chosen != ideal:
            provider_limit_applied = True
            reason += f" Constrained to {chosen}s by selected AI video model capability ({supported})."
        ideal = chosen

    est_scenes = 2 if ideal <= 7 else (3 if ideal <= 24 else 4)
    return {
        "recommended_duration": ideal,
        "estimated_scenes": est_scenes,
        "reason": reason,
        "provider_limit_applied": provider_limit_applied,
    }


def generate_platform_caption(
    *,
    company: dict[str, Any] | None,
    platform: str,
    prompt: str,
    language: str = "en",
) -> dict[str, Any]:
    """Generate distinct, platform-tailored caption and hashtags."""
    norm = normalize_platform(platform)
    brand = resolve_brand_guidelines(company)
    trend = get_platform_trend_context(norm, company, prompt)
    core = (prompt or brand.industry or brand.official_name).strip()
    tags = " ".join(trend["suggested_hashtags"])

    if norm == "linkedin":
        caption = (
            f"{brand.official_name} Perspective: {core}\n\n"
            f"Built for finance leaders and decision-makers seeking measurable compliance and clarity.\n\n"
            f"{tags}"
        )
    elif norm == "facebook_page":
        caption = (
            f"How {brand.official_name} helps your team move faster: {core}\n\n"
            f"{trend['cta_style']}.\n\n{tags}"
        )
    elif norm == "instagram_reels":
        caption = (
            f"Watch this 1-minute takeaway from {brand.official_name}: {core}\n\n"
            f"Save this Reel & follow for more insights.\n\n{tags}"
        )
    elif norm == "tiktok":
        short_core = core[:120]
        caption = f"Stop scrolling if your business needs this: {short_core} {tags}"
    else:  # twitter_x
        short_core = core[:170]
        caption = f"{brand.official_name}: {short_core} {' '.join(trend['suggested_hashtags'][:3])}"

    if language == "ar" and not re.search(r"[\u0600-\u06FF]", caption):
        caption = f"{brand.official_name} — {core}\n{tags}"

    return {
        "platform": norm,
        "caption": caption.strip(),
        "hashtags": trend["suggested_hashtags"],
        "trend_context": trend,
    }


_INSTRUCTION_PREFIX_RE = re.compile(
    r"^\s*(please\s+)?(create|generate|make|produce|design|build|write|draft)\s+"
    r"(me\s+)?(an?\s+|the\s+)?([\w\-]+\s+){0,4}?(video|ad|advert|commercial|reel|clip|post)\s*"
    r"((for|about|on|showing|that|to)\s+)?",
    re.IGNORECASE,
)
_BRIEF_MARKERS = (
    "developer brief",
    "on-screen copy",
    "production note",
    "timing",
    "voiceover:",
    "visual:",
    "commercial ",
    "color palette",
    "no embedded text",
)


def _on_screen_hook(prompt: str | None, company: dict[str, Any] | None, brand: Any) -> str:
    """Short, viewer-facing headline. Never echo the user's production instructions on screen."""
    raw = " ".join((prompt or "").split())
    low = raw.lower()
    candidate = ""
    if raw and not any(m in low for m in _BRIEF_MARKERS) and "\t" not in (prompt or ""):
        candidate = _INSTRUCTION_PREFIX_RE.sub("", raw).strip(" .,:;-")
        # Keep only the first sentence; headlines must be short.
        candidate = re.split(r"(?<=[.!?؟])\s", candidate)[0].strip()
        if candidate.lower().startswith(str(brand.official_name).lower()) and len(candidate) <= len(brand.official_name) + 3:
            candidate = ""
    if not candidate or len(candidate.split()) < 2 or len(candidate) > 80:
        positioning = str((company or {}).get("proof") or getattr(brand, "positioning", "") or "").strip()
        industry = str(getattr(brand, "industry", "") or "").strip()
        candidate = positioning or (f"Trusted {industry}" if industry else str(brand.official_name))
    candidate = candidate[:75]
    return candidate[0].upper() + candidate[1:] if candidate else str(brand.official_name)


def build_ai_video_plan(
    *,
    company: dict[str, Any] | None,
    prompt: str,
    platform: str,
    video_mode: str = "animated",
    duration: int | None = None,
    aspect_ratio: str | None = None,
    animation_style: str = "brand_intro",
    language: str = "en",
    model: str | None = None,
) -> dict[str, Any]:
    """Convert user prompt into a structured multi-scene plan and platform caption."""
    norm = normalize_platform(platform)
    brand = resolve_brand_guidelines(company)
    trend = get_platform_trend_context(norm, company, prompt)
    rec = recommend_duration(
        prompt=prompt,
        platform=norm,
        video_mode=video_mode,
        model=model,
        voiceover_language=language if language in ("en", "ar") else "en",
    )
    final_duration = int(duration) if duration is not None else int(rec["recommended_duration"])
    final_aspect = aspect_ratio or trend["recommended_aspect_ratio"]

    clean_prompt = (prompt or brand.industry or brand.official_name).strip()
    hook = _on_screen_hook(prompt, company, brand)
    offer = str((company or {}).get("offer") or brand.industry or "Advisory Services")[:110]
    proof = str((company or {}).get("proof") or brand.positioning or "Trusted Corporate Partner")[:110]

    scene_count = 2 if final_duration <= 7 else (3 if final_duration <= 24 else 4)
    per_scene = round(final_duration / scene_count, 2)
    templates = [
        ("Opening Hook", hook, f"Brand intro with {brand.official_name} logo and {final_aspect} framing"),
        ("Core Value", offer, f"Highlight key business benefit for {brand.market} audience"),
        ("Proof & Trust", proof, "Clean data/credential emphasis with Saudi corporate tone"),
        ("Call to Action", trend["cta_style"], f"Closing branded card for {brand.official_name}"),
    ]

    scenes: list[dict[str, Any]] = []
    used = 0.0
    for idx in range(scene_count):
        title, text, visual = templates[idx]
        s_dur = round(final_duration - used, 2) if idx == scene_count - 1 else per_scene
        used += s_dur
        scenes.append({
            "index": idx + 1,
            "title": title,
            "duration_seconds": s_dur,
            "description": f"{title}: {text}",
            "visual_instructions": visual,
            "narration": text,
            "on_screen_text": text[:75],
            "transition": "fade",
        })

    cap_data = generate_platform_caption(
        company=company,
        platform=norm,
        prompt=clean_prompt,
        language=language,
    )

    return {
        "platform": norm,
        "platform_name": trend["display_name"],
        "video_mode": video_mode,
        "duration_seconds": final_duration,
        "duration_recommendation": rec,
        "aspect_ratio": final_aspect,
        "scene_count": len(scenes),
        "scenes": scenes,
        "background_music_instruction": "Corporate or Ambient background track ducked smoothly under narration.",
        "final_cta": trend["cta_style"],
        "platform_caption": cap_data["caption"],
        "hashtags": cap_data["hashtags"],
        "trend_context": trend,
    }
