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


_CAPTION_HEADER_RE = re.compile(
    r"^\s*(?:linkedin|facebook|instagram|tiktok|x|twitter|post|social)?\s*caption\s*:?\s*$",
    re.IGNORECASE,
)
_CAPTION_INLINE_RE = re.compile(
    r"^\s*(?:linkedin|facebook|instagram|tiktok|x|twitter|post|social)?\s*caption\s*:\s*(.+)$",
    re.IGNORECASE,
)
_SECTION_STOP_RE = re.compile(
    r"^\s*(?:developer brief|timing|visual direction|production note|scene\s+\d+)\b",
    re.IGNORECASE,
)


def _extract_embedded_caption(raw_prompt: str) -> str | None:
    """Detect and extract an explicit caption + hashtags block if the user included one in their brief."""
    lines = (raw_prompt or "").splitlines()
    for idx, line in enumerate(lines):
        inline = _CAPTION_INLINE_RE.match(line)
        if inline:
            collected = [inline.group(1).strip()]
            for nxt in lines[idx + 1 :]:
                if _SECTION_STOP_RE.match(nxt):
                    break
                collected.append(nxt.rstrip())
            text = "\n".join(collected).strip()
            if text:
                return text
        if _CAPTION_HEADER_RE.match(line):
            collected = []
            for nxt in lines[idx + 1 :]:
                if _SECTION_STOP_RE.match(nxt):
                    break
                collected.append(nxt.rstrip())
            text = "\n".join(collected).strip()
            if text:
                return text
    return None


def _clean_topic_for_caption(raw_prompt: str, brand: BrandGuidelines) -> str:
    """Extract a concise, clean topic summary from a raw prompt or brief (never raw timing tables)."""
    skip_prefixes = (
        "developer brief",
        "timing",
        "production note",
        "visual direction",
        "exact on-screen",
        "avoid:",
        "#",
    )
    clean_lines: list[str] = []
    for ln in (raw_prompt or "").splitlines():
        s = ln.strip()
        if not s or "\t" in s:
            continue
        if _CAPTION_HEADER_RE.match(s) or _CAPTION_INLINE_RE.match(s):
            break
        if any(s.lower().startswith(p) for p in skip_prefixes):
            continue
        s = _INSTRUCTION_PREFIX_RE.sub("", s).strip()
        if s:
            clean_lines.append(s)
        if len(" ".join(clean_lines)) >= 180:
            break
    topic = re.sub(r"\s+", " ", " ".join(clean_lines)).strip()
    if not topic:
        topic = (brand.industry or brand.official_name or "our services").strip()
    if len(topic) > 190:
        topic = topic[:187].rsplit(" ", 1)[0].rstrip(".,;:") + "..."
    return topic


def generate_platform_caption(
    *,
    company: dict[str, Any] | None,
    platform: str,
    prompt: str,
    language: str = "en",
) -> dict[str, Any]:
    """Extract an embedded caption if present, or generate distinct platform-tailored caption options."""
    from video_engine.captions import contains_production_instructions, marketing_fallback_caption

    norm = normalize_platform(platform)
    brand = resolve_brand_guidelines(company)
    trend = get_platform_trend_context(norm, company, prompt)
    embedded = _extract_embedded_caption(prompt)
    core = _clean_topic_for_caption(prompt, brand)
    if contains_production_instructions(prompt) or contains_production_instructions(core):
        fb = marketing_fallback_caption(company, language=language)
        core = ""
    else:
        fb = None
    tags = " ".join(trend["suggested_hashtags"])

    if norm == "linkedin":
        if fb is not None:
            opt_primary = f"{fb['hook']}\n\n{fb['body']}\n\n{fb['cta']}\n\n{tags}"
            opt_alt1 = (
                f"Building financial confidence for growing organizations.\n\n"
                f"At {brand.official_name}, we deliver {brand.industry.lower()} built on accuracy, transparency, and strategic clarity.\n\n"
                f"Connect with {brand.official_name} to strengthen your financial foundation.\n\n{tags}"
            )
            opt_alt2 = (
                f"Strong financial governance turns complexity into confident decisions.\n\n"
                f"Discover how {brand.official_name} supports sustainable growth across Saudi Arabia.\n\n{tags}"
            )
        else:
            opt_primary = (
                f"{brand.official_name} Perspective: {core}\n\n"
                f"Built for finance leaders and decision-makers seeking measurable compliance and clarity.\n\n"
                f"{tags}"
            )
            opt_alt1 = (
                f"Key considerations for {brand.official_name} clients: {core}\n\n"
                f"Connect with our advisory team to plan ahead.\n\n{tags}"
            )
            opt_alt2 = f"{brand.official_name}: {core[:150]} {tags}"
    elif norm == "facebook_page":
        topic_line = fb["body"] if fb is not None else f"How {brand.official_name} helps your team move faster: {core}"
        opt_primary = f"{topic_line}\n\n{trend['cta_style']}.\n\n{tags}"
        opt_alt1 = (
            f"{brand.official_name} — {fb['hook'] if fb is not None else core}\n\n"
            f"Message our team today to discuss how we can support your business.\n\n{tags}"
        )
        opt_alt2 = f"Ready for clarity and compliance? {fb['cta'] if fb is not None else core[:150]}\n\n{tags}"
    elif norm == "instagram_reels":
        line = fb["hook"] if fb is not None else core
        opt_primary = (
            f"Watch this quick takeaway from {brand.official_name}: {line}\n\n"
            f"Save this Reel & follow for more insights.\n\n{tags}"
        )
        opt_alt1 = f"{brand.official_name}: {line[:140]}\n\nSave & share with your team.\n\n{tags}"
        opt_alt2 = f"3 things to know from {brand.official_name}: {line[:120]}\n\n{tags}"
    elif norm == "tiktok":
        short_core = (fb["hook"] if fb is not None else core)[:120]
        opt_primary = f"Stop scrolling if your business needs this: {short_core} {tags}"
        opt_alt1 = f"Quick breakdown from {brand.official_name}: {short_core} {tags}"
        opt_alt2 = f"What every business owner should know: {short_core} {tags}"
    else:  # twitter_x
        short_core = (fb["hook"] if fb is not None else core)[:170]
        x_tags = " ".join(trend["suggested_hashtags"][:3])
        opt_primary = f"{brand.official_name}: {short_core} {x_tags}"
        opt_alt1 = f"{short_core} — {brand.official_name} {x_tags}"
        opt_alt2 = f"Key update: {short_core[:140]} {x_tags}"

    if language == "ar" and not re.search(r"[\u0600-\u06FF]", opt_primary):
        opt_primary = f"{brand.official_name} — {core}\n{tags}"

    if embedded:
        if "#" not in embedded:
            embedded = f"{embedded}\n\n{tags}"
        caption = embedded
        caption_options = [embedded, opt_primary.strip(), opt_alt1.strip()]
    else:
        caption = opt_primary.strip()
        caption_options = [opt_primary.strip(), opt_alt1.strip(), opt_alt2.strip()]

    return {
        "platform": norm,
        "caption": caption.strip(),
        "caption_detected": bool(embedded),
        "caption_options": caption_options,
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
        prompt=prompt or clean_prompt,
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
        "caption_detected": cap_data["caption_detected"],
        "caption_options": cap_data["caption_options"],
        "hashtags": cap_data["hashtags"],
        "trend_context": trend,
    }
