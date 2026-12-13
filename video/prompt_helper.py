"""Company-aware and Saudi-culturally-localized video prompt builder."""

from __future__ import annotations

from typing import Any

import generate
from guidelines.brand_guidelines import resolve_brand_guidelines
from guidelines.saudi_cultural import SAUDI_CULTURAL_GUIDELINES
from guidelines.visual_styles import classify_topic
from video.cultural import validate_video_scene


def build_video_prompt(
    company: dict[str, Any],
    *,
    brief: str = "",
    generation_mode: str = "text_to_video",
    aspect_ratio: str = "16:9",
    duration: int = 5,
    use_ai: bool = False,
    ai_provider: str = "openai",
) -> dict[str, Any]:
    """
    Build a brand-aligned, Saudi-culturally-localized video prompt from the company profile
    and optional user brief. Reuses existing guidelines and optional LLM client.
    """
    brand = resolve_brand_guidelines(company)
    clean_brief = (brief or "").strip()
    combined = f"{company.get('what_they_do', '')} {company.get('audience', '')} {clean_brief}".strip()
    topic = classify_topic(combined)

    scene_core = clean_brief
    if use_ai:
        from video.voiceover import free_mode

        # Free mode never calls a paid API: the prompt is drafted on the Gemini free tier.
        provider = generate.normalize_provider("gemini" if free_mode() else ai_provider)
        model = generate.default_model(provider)
        client = generate.chat_client(provider)
        sys_msg = (
            "You are a commercial video director. Write a single concise 2-sentence visual scene prompt "
            f"for a {duration}-second {aspect_ratio} corporate video ({generation_mode}). "
            "Describe concrete camera motion, lighting, and environment. "
            "No on-screen text, letters, watermarks, or AI-invented logos."
        )
        if brand.require_saudi_context:
            sys_msg += (
                " The company operates in Saudi Arabia: use an authentic Riyadh/KAFD modern corporate "
                "environment and respectful Saudi business attire."
            )
        user_msg = (
            f"Company: {brand.official_name}\n"
            f"Industry: {brand.industry}\n"
            f"Audience: {company.get('audience', '')}\n"
            f"Brand colors: {brand.color_summary()}\n"
            f"Brief: {clean_brief or 'Executive brand showcase.'}"
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.7,
        )
        ai_text = (resp.choices[0].message.content or "").strip()
        if ai_text:
            scene_core = ai_text

    if not scene_core:
        scene_core = (
            f"Smooth cinematic camera movement through a modern executive office for {brand.official_name}, "
            f"highlighting {brand.industry.lower()}."
        )

    parts = [
        f"Commercial {duration}s video scene for {brand.official_name} ({brand.industry}).",
        scene_core,
        f"Color palette mood: {brand.color_summary()}.",
    ]
    applied_rules = [f"brand:{brand.slug}", f"topic:{topic}"]

    if brand.require_saudi_context:
        parts.append(SAUDI_CULTURAL_GUIDELINES.environment_instruction)
        applied_rules.append("saudi_cultural_context")
        low = scene_core.lower()
        if any(w in low for w in ("woman", "women", "female", "team", "boardroom", "executive", "cfo")):
            parts.append(SAUDI_CULTURAL_GUIDELINES.female_attire_instruction)
            applied_rules.append("saudi_female_attire")
        if any(w in low for w in ("man", "men", "male", "team", "boardroom", "executive", "auditor")):
            parts.append(SAUDI_CULTURAL_GUIDELINES.male_attire_instruction)
            applied_rules.append("saudi_male_attire")

    parts.append(
        "Clean cinematic footage with natural lighting, no embedded text, no watermarks, and no AI-invented logos."
    )
    applied_rules.append("no_embedded_text_or_logos")

    final_prompt = " ".join(parts)[:1950]
    report = validate_video_scene(company, scene_prompt=final_prompt)

    return {
        "prompt": final_prompt,
        "brand_slug": brand.slug,
        "topic": topic,
        "saudi_context_applied": brand.require_saudi_context,
        "applied_rules": applied_rules,
        "cultural_validation": report.to_dict(),
    }
