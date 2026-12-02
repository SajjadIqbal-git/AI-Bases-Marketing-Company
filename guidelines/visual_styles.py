"""Visual styles, topic classification, variety selection, and LinkedIn format presets."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LinkedInFormat:
    key: str
    label: str
    width: int
    height: int
    api_size: str


LINKEDIN_FORMATS: dict[str, LinkedInFormat] = {
    "square": LinkedInFormat("square", "Square (1080 x 1080)", 1080, 1080, "1024x1024"),
    "portrait": LinkedInFormat("portrait", "Portrait (1080 x 1350)", 1080, 1350, "1024x1536"),
    "landscape": LinkedInFormat("landscape", "Landscape (1200 x 627)", 1200, 627, "1536x1024"),
}


@dataclass(frozen=True)
class VisualStyle:
    key: str
    label: str
    direction: str
    allows_people: bool


VISUAL_STYLES: dict[str, VisualStyle] = {
    "corporate_photography": VisualStyle(
        key="corporate_photography",
        label="Corporate Photography",
        direction=(
            "Authentic editorial corporate photography with natural daylight, shallow "
            "depth of field, realistic executive posture, and generous negative space."
        ),
        allows_people=True,
    ),
    "typography_led": VisualStyle(
        key="typography_led",
        label="Typography-Led Graphic",
        direction=(
            "Minimalist executive editorial layout with refined geometric framing, subtle "
            "architectural background texture, generous whitespace, and clean focal area "
            "suitable for headline overlay without rendering random AI text."
        ),
        allows_people=False,
    ),
    "financial_infographic": VisualStyle(
        key="financial_infographic",
        label="Financial Infographic",
        direction=(
            "Structured executive financial visual with clean geometric panels, crisp "
            "ledger-inspired grid lines, and clear visual hierarchy on a bright white and "
            "navy canvas without garbled labels or fake numbers."
        ),
        allows_people=False,
    ),
    "conceptual_illustration": VisualStyle(
        key="conceptual_illustration",
        label="Conceptual Financial Illustration",
        direction=(
            "Sophisticated architectural and geometric 3D/editorial financial illustration "
            "using precision glass, brushed metal, and navy-blue structural forms—never "
            "cartoony."
        ),
        allows_people=False,
    ),
    "business_architecture": VisualStyle(
        key="business_architecture",
        label="Business Architecture",
        direction=(
            "High-resolution architectural photography of modern Saudi commercial towers "
            "and financial districts such as King Abdullah Financial District (KAFD) in "
            "Riyadh under crisp natural daylight."
        ),
        allows_people=False,
    ),
    "editorial_design": VisualStyle(
        key="editorial_design",
        label="Professional Editorial Design",
        direction=(
            "Executive magazine-grade desk and boardroom still-life composition featuring "
            "clean financial reports, architectural surfaces, and refined corporate props."
        ),
        allows_people=False,
    ),
    "data_visualization": VisualStyle(
        key="data_visualization",
        label="Data Visualization",
        direction=(
            "Clean corporate data-visualization composition with ascending bar and trend "
            "forms rendered in the brand's navy, royal blue, and sky blue palette on "
            "generous white space without distorted axis text."
        ),
        allows_people=False,
    ),
    "corporate_event": VisualStyle(
        key="corporate_event",
        label="Corporate Event Imagery",
        direction=(
            "Editorial photograph of a Saudi business conference, panel, or executive "
            "roundtable with authentic stage lighting and realistic audience or panelists."
        ),
        allows_people=True,
    ),
}

TOPIC_STYLE_PRIORITY: dict[str, tuple[str, ...]] = {
    "accounting": ("editorial_design", "financial_infographic", "conceptual_illustration", "corporate_photography"),
    "auditing": ("corporate_photography", "editorial_design", "financial_infographic"),
    "tax_compliance": ("financial_infographic", "data_visualization", "editorial_design", "corporate_photography"),
    "business_advisory": ("corporate_photography", "business_architecture", "conceptual_illustration"),
    "saudi_economic": ("business_architecture", "data_visualization", "corporate_event"),
    "corporate_announcement": ("typography_led", "business_architecture", "corporate_event"),
    "ramadan_eid": ("typography_led", "conceptual_illustration", "editorial_design"),
    "national_day": ("business_architecture", "typography_led", "corporate_event"),
}


def resolve_linkedin_format(format_key: str | None) -> LinkedInFormat:
    key = (format_key or "square").strip().lower()
    return LINKEDIN_FORMATS.get(key, LINKEDIN_FORMATS["square"])


def classify_topic(text: str) -> str:
    low = (text or "").lower()
    if any(w in low for w in ("ramadan", "eid", "رمضان", "عيد")):
        return "ramadan_eid"
    if any(w in low for w in ("national day", "اليوم الوطني")):
        return "national_day"
    if any(w in low for w in ("zatca", "vat", "tax", "compliance", "زكاة", "ضريبة", "الامتثال")):
        return "tax_compliance"
    if any(w in low for w in ("audit", "auditing", "socpa", "assurance", "مراجعة", "تدقيق")):
        return "auditing"
    if any(w in low for w in ("gdp", "vision 2030", "riyadh", "kafd", "economy", "economic", "رؤية 2030", "اقتصاد")):
        return "saudi_economic"
    if any(w in low for w in ("announce", "launch", "partnership", "award", "welcome", "إعلان", "شراكة")):
        return "corporate_announcement"
    if any(w in low for w in ("advisory", "consult", "strategy", "board", "executive", "استشار")):
        return "business_advisory"
    return "accounting"


def select_visual_style(
    text: str,
    requested_style: str | None = None,
    previous_style: str | None = None,
) -> VisualStyle:
    req = (requested_style or "auto").strip().lower()
    if req in VISUAL_STYLES:
        return VISUAL_STYLES[req]
    topic = classify_topic(text)
    candidates = TOPIC_STYLE_PRIORITY.get(topic, ("corporate_photography", "editorial_design"))
    for candidate in candidates:
        if candidate != (previous_style or "").strip().lower():
            return VISUAL_STYLES[candidate]
    return VISUAL_STYLES[candidates[0]]
