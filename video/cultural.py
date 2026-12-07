"""Modular Saudi cultural validation service for video scripts and visual scenes."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from guidelines.brand_guidelines import resolve_brand_guidelines
from guidelines.saudi_cultural import SAUDI_CULTURAL_GUIDELINES

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")

_FORBIDDEN_VISUAL_TERMS: tuple[tuple[str, str, str], ...] = (
    (
        "alcohol_or_bar",
        r"\b(alcohol|wine|beer|champagne|cocktail|bar|nightclub|pub)\b",
        "Remove alcohol, bars, or nightlife references; replace with a Saudi corporate boardroom or executive lounge.",
    ),
    (
        "immodest_attire",
        r"\b(bikini|swimwear|sleeveless|miniskirt|short skirt|strapless|revealing)\b",
        "Replace with modest, culturally authentic Saudi corporate attire (abaya/hijab/niqab for Saudi women; thobe/shemagh for Saudi men).",
    ),
    (
        "western_suit_saudi_female",
        r"(saudi\s+(woman|female)|female\s+saudi).{0,40}\b(western\s+suit|blazer|uncovered\s+hair|no\s+hijab)\b",
        "Depict Saudi female professionals in an elegant loose black abaya, properly styled hijab/shayla, and modest Saudi niqab.",
    ),
)

_FOREIGN_LANDMARK_RE = re.compile(
    r"\b(new york|manhattan|wall street|london|big ben|paris|eiffel tower|tokyo|las vegas)\b",
    re.IGNORECASE,
)
_CARTOON_STYLE_RE = re.compile(r"\b(cartoon|anime|caricature|neon cyberpunk)\b", re.IGNORECASE)
_EMBEDDED_TEXT_RE = re.compile(
    r"\b(render text|text overlay|logo on the wall|company logo visible|arabic text on screen)\b",
    re.IGNORECASE,
)
_UNVERIFIED_CLAIM_RE = re.compile(
    r"\b(100%\s+guaranteed|risk-free|zero\s+risk|number\s+one\s+in\s+saudi|#1\s+in\s+ksa)\b",
    re.IGNORECASE,
)
_GARBLED_PLACEHOLDER_RE = re.compile(r"(\?\?\?+|lorem ipsum|\[insert|\{\{)", re.IGNORECASE)


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    scope: str  # "script" | "scene"
    severity: str  # "error" | "warning" | "info"
    explanation: str
    suggested_correction: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CulturalValidationReport:
    scope: str  # "script" | "scene"
    passed: bool
    requires_human_approval: bool
    saudi_context_required: bool
    brand_slug: str
    issues: tuple[ValidationIssue, ...] = field(default_factory=tuple)
    suggested_revised_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "passed": self.passed,
            "requires_human_approval": self.requires_human_approval,
            "saudi_context_required": self.saudi_context_required,
            "brand_slug": self.brand_slug,
            "issues": [i.to_dict() for i in self.issues],
            "suggested_revised_text": self.suggested_revised_text,
        }


def validate_video_script(
    company: dict[str, Any] | None,
    *,
    script_en: str = "",
    script_ar: str = "",
    dialect: str = "msa",
) -> CulturalValidationReport:
    """
    Validate English and Arabic voiceover/subtitle scripts for Saudi marketing tone,
    terminology, dialect clarity, and unverified claims. Never mutates input text.
    """
    brand = resolve_brand_guidelines(company)
    en_clean = (script_en or "").strip()
    ar_clean = (script_ar or "").strip()
    combined = f"{en_clean} {ar_clean}".strip()
    issues: list[ValidationIssue] = []

    if not combined:
        issues.append(
            ValidationIssue(
                code="empty_script",
                scope="script",
                severity="warning",
                explanation="No English or Arabic script text was provided.",
                suggested_correction="Provide an approved English or Arabic script before voiceover/subtitle generation.",
            )
        )

    if _GARBLED_PLACEHOLDER_RE.search(combined):
        issues.append(
            ValidationIssue(
                code="placeholder_text",
                scope="script",
                severity="error",
                explanation="Script contains unfinished template placeholders or '???' markers.",
                suggested_correction="Replace all placeholders with verified company copy.",
            )
        )

    if _UNVERIFIED_CLAIM_RE.search(en_clean):
        issues.append(
            ValidationIssue(
                code="unverified_marketing_claim",
                scope="script",
                severity="warning",
                explanation="Script uses absolute claims (e.g., '100% guaranteed' or '#1') that may conflict with Saudi financial/advisory standards.",
                suggested_correction="Use measured, proof-backed phrasing aligned with the company profile.",
            )
        )

    if ar_clean:
        if not _ARABIC_RE.search(ar_clean):
            issues.append(
                ValidationIssue(
                    code="missing_arabic_script",
                    scope="script",
                    severity="error",
                    explanation="Arabic script field does not contain Arabic characters.",
                    suggested_correction="Provide valid Arabic text or switch language selection to English.",
                )
            )
        elif (dialect or "msa").strip().lower() == "saudi":
            issues.append(
                ValidationIssue(
                    code="arabic_saudi_dialect_review",
                    scope="script",
                    severity="warning",
                    explanation="Saudi regional dialect selected; verify regional phrasing and pronunciation with a native Saudi reviewer.",
                    suggested_correction="Confirm dialect wording or switch to Modern Standard Arabic (MSA) for formal corporate narration.",
                )
            )
        else:
            issues.append(
                ValidationIssue(
                    code="arabic_msa_verified",
                    scope="script",
                    severity="info",
                    explanation="Arabic script uses Modern Standard Arabic (MSA), which is distinct from regional Saudi dialect.",
                    suggested_correction="No change required unless a specific Saudi regional dialect is desired.",
                )
            )

    has_error = any(i.severity == "error" for i in issues)
    needs_review = any(i.severity in ("error", "warning") for i in issues)
    return CulturalValidationReport(
        scope="script",
        passed=not has_error,
        requires_human_approval=needs_review,
        saudi_context_required=brand.require_saudi_context,
        brand_slug=brand.slug,
        issues=tuple(issues),
        suggested_revised_text=None,
    )


def validate_video_scene(
    company: dict[str, Any] | None,
    *,
    scene_prompt: str,
) -> CulturalValidationReport:
    """
    Validate a video scene prompt against Saudi cultural, modesty, clothing, environment,
    and brand rules. Returns structured issues and a non-destructive suggested revision.
    """
    brand = resolve_brand_guidelines(company)
    clean = (scene_prompt or "").strip()
    low = clean.lower()
    # Strip known verbatim negative-constraint clauses so safety instructions do not false-positive.
    low_for_forbidden = low
    for clause in (
        SAUDI_CULTURAL_GUIDELINES.female_attire_instruction.lower(),
        SAUDI_CULTURAL_GUIDELINES.male_attire_instruction.lower(),
        SAUDI_CULTURAL_GUIDELINES.environment_instruction.lower(),
    ):
        low_for_forbidden = low_for_forbidden.replace(clause, " ")
    issues: list[ValidationIssue] = []

    if not clean:
        issues.append(
            ValidationIssue(
                code="empty_scene_prompt",
                scope="scene",
                severity="error",
                explanation="Scene prompt is empty.",
                suggested_correction="Provide a concrete corporate visual scene prompt.",
            )
        )

    saudi_required = brand.require_saudi_context or any(
        w in low for w in ("saudi", "riyadh", "kafd", "jeddah", "ksa", "vision 2030")
    )

    for code, pattern, fix in _FORBIDDEN_VISUAL_TERMS:
        if re.search(pattern, low_for_forbidden, re.IGNORECASE):
            issues.append(
                ValidationIssue(
                    code=code,
                    scope="scene",
                    severity="error",
                    explanation=f"Scene prompt contains culturally inappropriate or non-compliant visual content ({code}).",
                    suggested_correction=fix,
                )
            )

    if saudi_required and _FOREIGN_LANDMARK_RE.search(low):
        issues.append(
            ValidationIssue(
                code="foreign_landmark",
                scope="scene",
                severity="error",
                explanation="Scene prompt references a non-Saudi foreign landmark for a Saudi-market brand.",
                suggested_correction="Use Riyadh business districts or King Abdullah Financial District (KAFD) as the corporate setting.",
            )
        )

    if _CARTOON_STYLE_RE.search(low):
        issues.append(
            ValidationIssue(
                code="non_executive_style",
                scope="scene",
                severity="warning",
                explanation="Cartoon or neon styles conflict with executive Saudi corporate brand standards.",
                suggested_correction="Use realistic editorial corporate photography or clean architectural visuals.",
            )
        )

    if _EMBEDDED_TEXT_RE.search(low):
        issues.append(
            ValidationIssue(
                code="embedded_text_or_logo_risk",
                scope="scene",
                severity="warning",
                explanation="Asking generative video models to render text or logos often produces garbled Arabic/English script or fake logos.",
                suggested_correction="Keep generated video frames free of embedded text/logos and apply official branding in post-production.",
            )
        )

    has_female = bool(re.search(r"\b(woman|women|female|cfo|team|boardroom|mixed)\b", low))
    has_male = bool(re.search(r"\b(man|men|male|auditor|consultant|team|boardroom|mixed)\b", low))

    additions: list[str] = []
    if saudi_required:
        if "riyadh" not in low and "kafd" not in low and "saudi" not in low:
            issues.append(
                ValidationIssue(
                    code="saudi_environment_unspecified",
                    scope="scene",
                    severity="warning",
                    explanation="Saudi-market brand scene does not specify a Saudi corporate setting.",
                    suggested_correction=SAUDI_CULTURAL_GUIDELINES.environment_instruction,
                )
            )
            additions.append(SAUDI_CULTURAL_GUIDELINES.environment_instruction)

        if has_female and "abaya" not in low:
            issues.append(
                ValidationIssue(
                    code="saudi_female_attire_unspecified",
                    scope="scene",
                    severity="warning",
                    explanation="Scene depicts female professionals without explicit Saudi modest attire instructions.",
                    suggested_correction=SAUDI_CULTURAL_GUIDELINES.female_attire_instruction,
                )
            )
            additions.append(SAUDI_CULTURAL_GUIDELINES.female_attire_instruction)

        if has_male and "thobe" not in low and "shemagh" not in low and "ghutra" not in low:
            issues.append(
                ValidationIssue(
                    code="saudi_male_attire_unspecified",
                    scope="scene",
                    severity="warning",
                    explanation="Scene depicts male professionals without explicit traditional Saudi attire instructions.",
                    suggested_correction=SAUDI_CULTURAL_GUIDELINES.male_attire_instruction,
                )
            )
            additions.append(SAUDI_CULTURAL_GUIDELINES.male_attire_instruction)

    suggested = None
    if additions and clean:
        suggested = f"{clean} {' '.join(additions)}"[:1950]

    has_error = any(i.severity == "error" for i in issues)
    needs_review = any(i.severity in ("error", "warning") for i in issues)
    return CulturalValidationReport(
        scope="scene",
        passed=not has_error,
        requires_human_approval=needs_review,
        saudi_context_required=saudi_required,
        brand_slug=brand.slug,
        issues=tuple(issues),
        suggested_revised_text=suggested,
    )


def validate_video_content(
    company: dict[str, Any] | None,
    *,
    scene_prompt: str = "",
    script_en: str = "",
    script_ar: str = "",
    dialect: str = "msa",
) -> dict[str, Any]:
    """Run separate scene and script cultural validation and return a combined structured result."""
    scene_report = validate_video_scene(company, scene_prompt=scene_prompt)
    script_report = validate_video_script(
        company,
        script_en=script_en,
        script_ar=script_ar,
        dialect=dialect,
    )
    return {
        "passed": scene_report.passed and script_report.passed,
        "requires_human_approval": (
            scene_report.requires_human_approval or script_report.requires_human_approval
        ),
        "scene_report": scene_report.to_dict(),
        "script_report": script_report.to_dict(),
    }
