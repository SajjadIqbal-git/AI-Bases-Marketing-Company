"""Reusable brand guidelines configuration with BlueLedger Advisory & CPAs as active preset."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
BRAND_ASSETS_DIR = ROOT_DIR / "assets" / "brands"


@dataclass(frozen=True)
class BrandGuidelines:
    """Configurable visual and cultural identity for a client organization."""

    slug: str
    official_name: str
    website: str
    industry: str
    positioning: str
    market: str
    primary_colors: tuple[str, ...]
    typography_notes: str
    logo_path: Path | None = None
    aliases: tuple[str, ...] = field(default_factory=tuple)
    require_saudi_context: bool = False
    visual_standards: str = (
        "Clean contemporary corporate composition, balanced whitespace, clear visual "
        "hierarchy, realistic editorial lighting, and executive-grade restraint."
    )

    @property
    def logo_available(self) -> bool:
        return bool(self.logo_path and self.logo_path.is_file())

    def color_summary(self) -> str:
        return ", ".join(self.primary_colors)


BLUELEDGER_BRAND = BrandGuidelines(
    slug="blueledger",
    official_name="BlueLedger Advisory & CPAs",
    website="https://blueledger.sa/",
    industry="Accounting, Auditing, Financial Advisory, and Business Consulting",
    positioning=(
        "A premium Saudi professional services firm providing trusted financial, "
        "accounting, auditing, and advisory solutions."
    ),
    market="Saudi Arabia",
    primary_colors=(
        "Navy Blue (#123B73)",
        "Royal Blue (#1769AA)",
        "Sky Blue (#49A5E8)",
        "White (#FFFFFF)",
    ),
    typography_notes=(
        "Clean modern corporate sans-serif for English and legible geometric/Naskh "
        "corporate Arabic typography; never render unverified text inside AI imagery."
    ),
    logo_path=BRAND_ASSETS_DIR / "blueledger-logo.png",
    aliases=("blueledger", "blueledger cpa", "blueledger advisory", "blueledger.sa"),
    require_saudi_context=True,
)

REGISTERED_BRANDS: tuple[BrandGuidelines, ...] = (BLUELEDGER_BRAND,)


def resolve_brand_guidelines(company: dict[str, Any] | None) -> BrandGuidelines:
    """Resolve the active BrandGuidelines for a company record, falling back generically."""
    if not company:
        return BLUELEDGER_BRAND

    name = str(company.get("company_name") or "").strip()
    website = str(company.get("website") or "").strip()
    haystack = f"{name} {website}".lower()

    for brand in REGISTERED_BRANDS:
        if any(alias in haystack for alias in brand.aliases):
            return brand

    colors_raw = str(company.get("brand_colors") or "").strip()
    colors = tuple(c.strip() for c in colors_raw.split(",") if c.strip()) or (
        "Deep Navy",
        "Corporate Blue",
        "White",
    )
    saudi_hint = any(
        token in haystack or token in str(company.get("audience") or "").lower()
        for token in (".sa", "saudi", "riyadh", "jeddah", "ksa")
    )
    return BrandGuidelines(
        slug=name.lower().replace(" ", "-") or "client",
        official_name=name or "Client Company",
        website=website,
        industry=str(company.get("what_they_do") or "Professional Services")[:160],
        positioning=str(company.get("proof") or "Trusted professional services")[:200],
        market="Saudi Arabia" if saudi_hint else "General Corporate",
        primary_colors=colors,
        typography_notes="Clean modern corporate typography.",
        logo_path=None,
        require_saudi_context=saudi_hint,
    )
