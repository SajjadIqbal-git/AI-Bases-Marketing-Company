"""Pre-generation and post-generation visual quality control."""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from guidelines.brand_guidelines import BrandGuidelines
from guidelines.prompt_builder import ImagePromptPlan
from guidelines.saudi_cultural import (
    MANDATORY_FEMALE_CLOTHING_INSTRUCTION,
    MANDATORY_SAUDI_ENVIRONMENT_INSTRUCTION,
    MANDATORY_SAUDI_MALE_CLOTHING_INSTRUCTION,
)
from guidelines.visual_styles import resolve_linkedin_format


@dataclass(frozen=True)
class QualityReport:
    passed: bool
    checks: dict[str, bool]
    warnings: list[str]
    dimensions: str
    logo_applied: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_prompt(plan: ImagePromptPlan) -> list[str]:
    """Verify that all triggered Saudi cultural and brand rules are present in the prompt."""
    errors: list[str] = []
    if plan.has_saudi_female and MANDATORY_FEMALE_CLOTHING_INSTRUCTION not in plan.prompt:
        errors.append("Missing mandatory Saudi female modest attire instruction.")
    if plan.has_saudi_male and MANDATORY_SAUDI_MALE_CLOTHING_INSTRUCTION not in plan.prompt:
        errors.append("Missing mandatory Saudi male traditional attire instruction.")
    if plan.has_saudi_environment and MANDATORY_SAUDI_ENVIRONMENT_INSTRUCTION not in plan.prompt:
        errors.append("Missing mandatory Saudi corporate environment instruction.")
    return errors


def validate_image_bytes(
    png_bytes: bytes,
    *,
    image_format: str = "square",
    brand: BrandGuidelines | None = None,
    plan: ImagePromptPlan | None = None,
    logo_applied: bool = False,
) -> QualityReport:
    """Validate in-memory PNG bytes for LinkedIn dimensions, integrity, and cultural/brand rules."""
    fmt = resolve_linkedin_format(image_format)
    warnings: list[str] = []
    checks: dict[str, bool] = {
        "file_exists": len(png_bytes) > 0,
        "valid_png": False,
        "linkedin_dimensions": False,
        "prompt_rules_verified": True,
        "logo_asset_verified": bool(brand and brand.logo_available),
    }

    dimensions = "0x0"
    if checks["file_exists"]:
        try:
            with Image.open(io.BytesIO(png_bytes)) as img:
                img.verify()
            with Image.open(io.BytesIO(png_bytes)) as img:
                w, h = img.size
                dimensions = f"{w}x{h}"
                checks["valid_png"] = True
                checks["linkedin_dimensions"] = (w == fmt.width and h == fmt.height)
                if not checks["linkedin_dimensions"]:
                    warnings.append(f"Expected {fmt.width}x{fmt.height}, got {dimensions}.")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Image integrity check failed: {exc}")

    if plan is not None:
        prompt_errors = validate_prompt(plan)
        if prompt_errors:
            checks["prompt_rules_verified"] = False
            warnings.extend(prompt_errors)

    if brand and not brand.logo_available:
        warnings.append(
            f"Official logo file not found at {brand.logo_path}; no AI logo was generated."
        )

    passed = (
        checks["file_exists"]
        and checks["valid_png"]
        and checks["linkedin_dimensions"]
        and checks["prompt_rules_verified"]
    )
    return QualityReport(
        passed=passed,
        checks=checks,
        warnings=warnings,
        dimensions=dimensions,
        logo_applied=logo_applied,
    )


def validate_generated_image(
    image_path: str | Path,
    *,
    image_format: str = "square",
    brand: BrandGuidelines | None = None,
    plan: ImagePromptPlan | None = None,
    logo_applied: bool = False,
) -> QualityReport:
    """Validate a generated image file on disk using validate_image_bytes."""
    path = Path(image_path)
    png_bytes = path.read_bytes() if path.is_file() else b""
    return validate_image_bytes(
        png_bytes,
        image_format=image_format,
        brand=brand,
        plan=plan,
        logo_applied=logo_applied,
    )
