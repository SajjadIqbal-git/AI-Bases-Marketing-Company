"""Centralized Saudi Arabian cultural representation and corporate setting guidelines."""

from __future__ import annotations

from dataclasses import dataclass

# Mandatory verbatim prompt instructions (Section 10 of Master Prompt).
MANDATORY_FEMALE_CLOTHING_INSTRUCTION = (
    "Depict the Saudi female professional fully covered in an elegant, loose-fitting, "
    "modest black professional abaya with a properly styled hijab/shayla and a modest "
    "Saudi niqab (face veil) covering her face so only her eyes are visible. Her hair, "
    "face, neck, shoulders, and body must be completely and modestly covered. The clothing "
    "must be culturally authentic to contemporary Saudi corporate environments. Maintain "
    "a premium, realistic and respectful executive appearance. Do not generate "
    "Western-style business suits, uncovered face, exposed hair, tight clothing, "
    "revealing outfits, or inappropriate attire."
)

MANDATORY_SAUDI_MALE_CLOTHING_INSTRUCTION = (
    "Depict Saudi male professionals in authentic, properly styled traditional Saudi "
    "attire, including a clean white thobe and an accurately styled white ghutra or "
    "red-and-white shemagh with agal where appropriate. Maintain realistic clothing "
    "details and professional presentation."
)

MANDATORY_SAUDI_ENVIRONMENT_INSTRUCTION = (
    "Use an authentic modern Saudi corporate environment with realistic office interiors, "
    "professional boardrooms, appropriate Saudi commercial architecture, and locally "
    "relevant surroundings. Where relevant, use Riyadh business districts or King "
    "Abdullah Financial District as geographical inspiration. Avoid unrelated foreign "
    "landmarks and inaccurate cultural elements."
)


@dataclass(frozen=True)
class SaudiCulturalGuidelines:
    """Reusable configuration for Saudi Arabian cultural & geographical authenticity."""

    market_name: str = "Saudi Arabia"
    female_attire_instruction: str = MANDATORY_FEMALE_CLOTHING_INSTRUCTION
    male_attire_instruction: str = MANDATORY_SAUDI_MALE_CLOTHING_INSTRUCTION
    environment_instruction: str = MANDATORY_SAUDI_ENVIRONMENT_INSTRUCTION
    international_attire_instruction: str = (
        "Represent international or expatriate professionals in formal corporate business "
        "attire appropriate to their role rather than forcing traditional Saudi clothing "
        "on non-Saudi participants."
    )
    authenticity_instruction: str = (
        "Ensure natural, unposed body language, culturally respectful interactions, "
        "realistic facial features, anatomically accurate hands, and authentic Saudi "
        "corporate realism without stereotypes or exaggerated gestures."
    )
    negative_constraints: tuple[str, ...] = (
        "no Western-style business suits on Saudi female professionals",
        "no uncovered face, exposed hair, tight clothing, or revealing outfits on Saudi female professionals",
        "no foreign landmarks such as New York, London, or European skylines",
        "no cartoon illustrations, exaggerated expressions, or forced handshakes",
        "no garbled text, distorted Arabic script, or fake AI-generated company logos",
        "no excessive neon gradients, glowing effects, or overcrowded clutter",
    )
    occasions: dict[str, str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.occasions is None:
            object.__setattr__(
                self,
                "occasions",
                {
                    "ramadan_eid": (
                        "Incorporate refined, respectful Saudi Ramadan or Eid corporate "
                        "motifs (subtle geometric patterns, warm architectural lighting, "
                        "crescent accents) in a premium executive composition."
                    ),
                    "national_day": (
                        "Align respectfully with Saudi National Day corporate identity "
                        "standards, pairing subtle national green accents with the brand "
                        "palette in an executive composition."
                    ),
                },
            )


SAUDI_CULTURAL_GUIDELINES = SaudiCulturalGuidelines()
