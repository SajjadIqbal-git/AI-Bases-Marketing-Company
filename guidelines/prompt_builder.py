"""Dynamic, context-aware image prompt builder integrating Saudi cultural and brand rules."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from guidelines.brand_guidelines import BrandGuidelines, resolve_brand_guidelines
from guidelines.saudi_cultural import SAUDI_CULTURAL_GUIDELINES, SaudiCulturalGuidelines
from guidelines.visual_styles import (
    LinkedInFormat,
    VisualStyle,
    classify_topic,
    resolve_linkedin_format,
    select_visual_style,
)

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


@dataclass(frozen=True)
class ImagePromptPlan:
    prompt: str
    topic: str
    language: str
    visual_style: VisualStyle
    linkedin_format: LinkedInFormat
    has_people: bool
    has_saudi_female: bool
    has_saudi_male: bool
    has_international: bool
    has_saudi_environment: bool
    brand_slug: str
    logo_available: bool
    applied_rules: tuple[str, ...] = field(default_factory=tuple)


def _detect_language(text: str) -> str:
    has_ar = bool(_ARABIC_RE.search(text))
    has_en = bool(re.search(r"[A-Za-z]{3,}", text))
    if has_ar and has_en:
        return "bilingual"
    if has_ar:
        return "ar"
    return "en"


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)


def _detect_characters(scene_text: str, style: VisualStyle) -> tuple[bool, bool, bool, bool]:
    low = scene_text.lower()
    female_hits = _has_word(
        low,
        (
            "woman",
            "women",
            "female",
            "abaya",
            "hijab",
            "shayla",
            "she",
            "her",
            "mixed",
            "team",
            "roundtable",
        ),
    ) or any(w in low for w in ("boardroom meeting", "محاسبة", "سيدة", "موظفة"))
    male_hits = _has_word(
        low,
        (
            "man",
            "men",
            "male",
            "consultant",
            "thobe",
            "shemagh",
            "ghutra",
            "agal",
            "he",
            "his",
            "mixed",
            "team",
            "roundtable",
        ),
    ) or any(w in low for w in ("boardroom meeting", "مستشار", "محاسب"))
    intl_hits = any(w in low for w in ("international", "expatriate", "global partner", "multinational"))
    explicit_no_people = any(
        w in low for w in ("without people", "no people", "empty", "infographic", "architecture only", "still life")
    )

    if explicit_no_people and not (female_hits or male_hits):
        return False, False, False, False

    if style.allows_people and not (female_hits or male_hits):
        # Default human corporate scenes in Saudi context include balanced local representation.
        return True, True, True, intl_hits

    has_people = female_hits or male_hits or (style.allows_people and not explicit_no_people)
    return has_people, female_hits, male_hits, intl_hits


def build_image_prompt(
    company: dict[str, Any] | None,
    image_brief: str,
    *,
    caption: str = "",
    brief: str = "",
    image_format: str = "square",
    visual_style: str = "auto",
    previous_style: str | None = None,
    brand: BrandGuidelines | None = None,
    cultural: SaudiCulturalGuidelines = SAUDI_CULTURAL_GUIDELINES,
) -> ImagePromptPlan:
    """Construct a context-aware, culturally authentic, brand-aligned LinkedIn image prompt."""
    active_brand = brand or resolve_brand_guidelines(company)
    combined_text = " ".join(part for part in (brief, caption, image_brief) if part).strip()
    topic = classify_topic(combined_text)
    language = _detect_language(combined_text)
    fmt = resolve_linkedin_format(image_format)
    style = select_visual_style(combined_text, requested_style=visual_style, previous_style=previous_style)

    has_people, has_saudi_female, has_saudi_male, has_intl = _detect_characters(
        f"{image_brief} {brief}", style
    )

    saudi_market = active_brand.require_saudi_context or any(
        w in combined_text.lower()
        for w in ("saudi", "riyadh", "kafd", "jeddah", "ksa", "vision 2030", "zatca", "socpa", "السعودية", "الرياض")
    )
    # Saudi attire rules only apply to Saudi-market content. Previously these flags stayed True for
    # non-Saudi companies while the matching instructions were never added, so validate_prompt()
    # rejected every people-based image ("Missing mandatory Saudi ... attire instruction").
    has_saudi_female = has_saudi_female and saudi_market
    has_saudi_male = has_saudi_male and saudi_market
    has_saudi_env = saudi_market and (
        has_people
        or style.key in ("business_architecture", "corporate_photography", "corporate_event", "editorial_design")
        or topic in ("saudi_economic", "business_advisory", "auditing", "national_day")
    )

    sections: list[str] = []
    applied_rules: list[str] = []

    # 1. Main visual concept & style
    sections.append(
        f"LinkedIn {fmt.key} visual ({fmt.width}x{fmt.height} composition) for "
        f"{active_brand.official_name} ({active_brand.industry}). "
        f"Visual style: {style.label}. {style.direction}"
    )
    sections.append(f"Primary scene: {image_brief.strip() or 'Executive financial advisory scene.'}")
    applied_rules.append(f"style:{style.key}")
    applied_rules.append(f"format:{fmt.key}")

    # 2 & 3 & 4. Saudi cultural context & attire rules
    if saudi_market:
        applied_rules.append("saudi_cultural_context")
        if has_people:
            if has_saudi_female:
                sections.append(cultural.female_attire_instruction)
                applied_rules.append("mandatory_saudi_female_attire")
            if has_saudi_male:
                sections.append(cultural.male_attire_instruction)
                applied_rules.append("mandatory_saudi_male_attire")
            if has_intl:
                sections.append(cultural.international_attire_instruction)
                applied_rules.append("international_attire_context")
            sections.append(cultural.authenticity_instruction)
        if topic in cultural.occasions:
            sections.append(cultural.occasions[topic])
            applied_rules.append(f"occasion:{topic}")

    # 5. Saudi geographical / corporate environment
    if has_saudi_env:
        sections.append(cultural.environment_instruction)
        applied_rules.append("mandatory_saudi_environment")

    # 6. Brand identity & color mood (never generate fake AI logos)
    sections.append(
        f"Brand color mood and palette: {active_brand.color_summary()}. "
        f"{active_brand.visual_standards} "
        "Leave a clean, unobstructed light-toned empty space in the top-left corner "
        "for official brand logo placement, with no icons, text, or subjects in that corner."
    )
    applied_rules.append(f"brand:{active_brand.slug}")

    # 7 & 8 & 9. Text-free background rule (Section 9) & negative constraints
    sections.append(
        "Important rendering rule: generate a clean visual without embedded words, letters, "
        "numbers, garbled Arabic or English text, watermarks, or AI-invented company logos. "
        "Negative constraints: " + "; ".join(cultural.negative_constraints) + "."
    )
    applied_rules.append("text_and_logo_protection")

    return ImagePromptPlan(
        prompt=" ".join(sections),
        topic=topic,
        language=language,
        visual_style=style,
        linkedin_format=fmt,
        has_people=has_people,
        has_saudi_female=has_saudi_female,
        has_saudi_male=has_saudi_male,
        has_international=has_intl,
        has_saudi_environment=has_saudi_env,
        brand_slug=active_brand.slug,
        logo_available=active_brand.logo_available,
        applied_rules=tuple(applied_rules),
    )
