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

    import re
    from urllib.parse import urlsplit

    name = str(company.get("company_name") or "").strip()
    website = str(company.get("website") or "").strip()
    haystack = f"{name} {website}".lower()

    # Exact matching only. Substring matching gave ANY company whose name merely contained an alias
    # (e.g. "Not BlueLedger Ltd", "blueledgerx.com") another client's logo, colours and identity.
    norm_name = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    host = ""
    if website:
        try:
            host = (urlsplit(website if "://" in website else f"https://{website}").hostname or "").lower()
        except ValueError:
            host = ""
        host = host[4:] if host.startswith("www.") else host
    for brand in REGISTERED_BRANDS:
        brand_host = (urlsplit(brand.website).hostname or "").lower().removeprefix("www.")
        name_keys = {re.sub(r"[^a-z0-9]+", " ", a.lower()).strip() for a in (brand.official_name, *brand.aliases)}
        if (host and brand_host and host == brand_host) or (norm_name and norm_name in name_keys):
            return brand

    colors_raw = str(company.get("brand_colors") or "").strip()
    colors = tuple(c.strip() for c in colors_raw.split(",") if c.strip()) or (
        "Deep Navy",
        "Corporate Blue",
        "White",
    )
    audience = str(company.get("audience") or "").lower()
    saudi_hint = bool(
        host.endswith(".sa")
        or re.search(r"\b(saudi|riyadh|jeddah|dammam|ksa|السعودية|الرياض|جدة)\b", f"{haystack} {audience}")
    )
    return BrandGuidelines(
        slug=re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60] or "client",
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
