"""Scene planner for company-aware, Saudi-validated animated videos.

The planner turns a company profile (+ the user's request) into on-screen marketing copy: a short hook
headline, benefit lines, an optional proof stat and a call to action. It never puts the raw request,
internal style names or URL schemes on screen.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

from guidelines.brand_guidelines import resolve_brand_guidelines
from video.cultural import validate_video_content

ANIMATION_STYLES: dict[str, str] = {
    "brand_intro": "Logo & Brand Introduction",
    "promo": "Product & Service Promo",
    "explainer": "Explainer Multi-Scene",
    "typography": "Business Kinetic Typography",
    # A presenter cartoon (video/animated/cartoon.py): same scene copy, delivered by an anime-style
    # character with lip sync and gestures over an illustrated, moving office background.
    "cartoon_character": "Cartoon character (anime style)",
    # Realistic 3D presenter (video/animated/studio3d.py): film-quality 3D character with mouth-shape lip
    # sync from the real voiceover, gestures, callouts that appear as they are spoken, 3D-rendered sets.
    "character_3d": "3D presenter (realistic, lip-synced)",
}

CARTOON_CHARACTER_STYLE = "cartoon_character"
CHARACTER_3D_STYLE = "character_3d"
# Styles whose picture already carries word-by-word captions (the composer must not burn a second set).
CAPTIONS_IN_PICTURE_STYLES = frozenset({CHARACTER_3D_STYLE})
# Presenter options for the cartoon style. "auto" follows the narrator's voice so lips and voice match.
CARTOON_CHARACTERS: dict[str, str] = {
    "auto": "Auto (match the voiceover)",
    "male": "Saudi professional man (thobe & shemagh)",
    "female": "Saudi professional woman (abaya & hijab)",
}

VISUAL_THEMES: dict[str, str] = {
    "executive_navy": "Executive Navy",
    "saudi_sand": "Saudi Warm Sand",
    "clean_light": "Clean Corporate Light",
    "dark_slate": "Dark Executive Slate",
}

SUPPORTED_ANIMATED_DURATIONS = (5, 10, 15, 20, 30, 45)
MIN_ANIMATED_DURATION = 5
MAX_ANIMATED_DURATION = 60
SUPPORTED_ANIMATED_ASPECTS = ("16:9", "9:16", "1:1")
MAX_SCENES = 12
MAX_HEADLINE_WORDS = 7
# Motion-graphics pacing: no single layout should hold longer than this (seconds) when copy allows.
TARGET_BEAT_SECONDS = 4.6
MAX_BEAT_SECONDS = 6.0
TRANSITIONS = ("slide", "zoom", "wipe", "rise", "slide", "fade")

_ARABIC_RE = re.compile(r"[؀-ۿ]")


@dataclass(frozen=True)
class AnimatedScene:
    index: int
    duration_seconds: float
    kicker: str
    headline: str
    subtext: str
    show_logo: bool
    transition: str = "wipe"
    # "hook" | "benefits" | "stat" | "cta" | "spotlight" | "statement" | "pillars"
    layout: str = "hook"
    bullets: tuple[str, ...] = ()
    cta: str = ""
    highlight: str = ""  # word of the headline drawn in the accent colour
    number: str = ""  # spotlight index badge ("01"), optional

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnimatedScenePlan:
    brand_slug: str
    company_name: str
    animation_style: str
    visual_theme: str
    aspect_ratio: str
    total_duration_seconds: int
    scenes: tuple[AnimatedScene, ...] = field(default_factory=tuple)
    cultural_passed: bool = True
    language: str = "en"

    def to_dict(self) -> dict[str, Any]:
        return {
            "brand_slug": self.brand_slug,
            "company_name": self.company_name,
            "animation_style": self.animation_style,
            "visual_theme": self.visual_theme,
            "aspect_ratio": self.aspect_ratio,
            "total_duration_seconds": self.total_duration_seconds,
            "scenes": [s.to_dict() for s in self.scenes],
            "cultural_passed": self.cultural_passed,
            "language": self.language,
        }


# --------------------------------------------------------------------------------------------------
# Copywriting helpers
# --------------------------------------------------------------------------------------------------

_INSTRUCTION_LEAD_EN = re.compile(
    r"^\s*(?:please\s+)?(?:can you\s+|could you\s+)?"
    r"(?:create|generate|make|produce|build|design|write|render|do|give me|i want|i need|we need|we want)?\s*"
    r"(?:an?\s+|the\s+|our\s+|my\s+)?"
    r"(?:(?:one|single|1)\s+)?"
    r"(?:\d+\s*(?:-|\s)?\s*(?:s|sec|secs|second|seconds)\b\s*)?"
    r"(?:short\s+|quick\s+|animated\s+|motion[- ]graphics?\s+|social\s+|corporate\s+|marketing\s+|promo(?:tional)?\s+|"
    r"linkedin\s+|instagram\s+|tiktok\s+|youtube\s+|facebook\s+|vertical\s+|branded\s+|square\s+|horizontal\s+|"
    r"landscape\s+|portrait\s+|widescreen\s+|(?:1:1|9:16|16:9|4:5)\s+)*"
    r"(?:video|reel|ad|advert|advertisement|clip|animation|post|commercial|teaser|story)?\s*"
    r"(?:that|which|to|about|for|on|of|showing|showcasing|promoting|highlighting|explaining|introducing)?\s*",
    re.IGNORECASE,
)
_ACTION_VERB_EN = re.compile(
    r"^\s*(?:promote|promoting|advertise|advertising|showcase|showcasing|highlight|highlighting|announce|announcing|"
    r"introduce|introducing|explain|explaining|present|presenting|market|marketing|feature|featuring|show|showing|"
    r"launch|launching|celebrate|celebrating|tell people about|talk about)\s+"
    r"(?:our\s+|my\s+|the\s+|a\s+|an\s+|their\s+)?",
    re.IGNORECASE,
)
_TRAILING_AUDIENCE_EN = re.compile(
    r"\s+(?:to|for|targeting|aimed at|aimed to)\s+(?:saudi\s+|our\s+|the\s+|potential\s+|new\s+)*"
    r"(?:cfos?|ceos?|smes?|businesses|companies|clients|customers|audience|owners|founders|leaders|executives|"
    r"decision[- ]makers|finance teams|people|users|everyone)\b.*$",
    re.IGNORECASE,
)
_STYLE_TAIL_EN = re.compile(
    r"\s*(?:,|-|–|—)?\s*(?:in|with|using)\s+(?:a\s+)?(?:\w+\s+){0,3}(?:style|tone|look|theme|colou?rs?|music|voiceover)\b.*$",
    re.IGNORECASE,
)
_META_LINE = re.compile(
    r"^\s*(?:developer brief|commercial|timing|production note|linkedin caption|caption|hashtags?|duration|aspect|"
    r"style|theme|music|voice(?:over)?|scene \d+|note)\b",
    re.IGNORECASE,
)
_LABELLED = re.compile(r"^\s*(headline|hook|title|tagline|cta|call to action|subtext|benefits?)\s*[:\-–]\s*(.+)$", re.IGNORECASE)

_INSTRUCTION_LEAD_AR = re.compile(
    r"^\s*(?:من فضلك\s+)?(?:أنشئ|انشئ|اصنع|اعمل|سو|صمم|أريد|اريد|نريد|اكتب|قدم|روج|روّج|أعلن|اعلن)\s*"
    r"(?:لنا\s+|لي\s+)?(?:فيديو|مقطع|إعلان|اعلان|ريل)?\s*(?:قصير\s+|متحرك\s+|ترويجي\s+|تسويقي\s+)*"
    r"(?:مدته\s+\d+\s*(?:ثانية|ثوان|ثواني)\s*)?(?:عن|ل|لـ|يروج|يعرض|يشرح)?\s*",
)

_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "for", "in", "on", "with", "our", "your", "we", "you", "is", "are",
    "at", "by", "from", "that", "this", "it", "its", "be", "as", "&",
}


def strip_url_scheme(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw if "://" in raw else f"https://{raw}")
        host = (parts.hostname or "").lower()
    except ValueError:
        host = ""
    if not host:
        return re.sub(r"^[a-z]+://", "", raw, flags=re.IGNORECASE).strip("/")
    host = host[4:] if host.startswith("www.") else host
    path = (parts.path or "").strip("/")
    return f"{host}/{path}" if path and len(path) < 18 else host


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"\s+", (text or "").strip()) if w]


def _limit_words(text: str, n: int) -> str:
    ws = _words(text)
    if len(ws) <= n:
        return " ".join(ws)
    cut = ws[:n]
    # Do not end a headline on a dangling connector ("... audit and").
    while len(cut) > 2 and cut[-1].lower().strip(",.;:") in _STOPWORDS:
        cut.pop()
    return " ".join(cut).rstrip(",;:-–—")


def _title_case(text: str) -> str:
    out: list[str] = []
    for i, w in enumerate(_words(text)):
        if any(ch.isupper() for ch in w[1:]) or w.isupper() or any(ch.isdigit() for ch in w):
            out.append(w)  # keep acronyms / brand casing (ZATCA, BlueLedger, 100+)
        elif i > 0 and w.lower() in _STOPWORDS:
            out.append(w.lower())
        else:
            # "year-end" -> "Year-End"
            out.append("-".join(p[:1].upper() + p[1:] for p in w.split("-")))
    return " ".join(out)


_GENERIC_NAME_WORDS = {
    "the", "al", "مكتب", "شركة", "مؤسسة", "مجموعة", "مركز", "دار", "بيت", "مصنع", "متجر", "معهد", "أكاديمية",
}


def _short_brand(name: str) -> str:
    ws = _words(re.split(r"\s+(?:&|and|LLC|Ltd|Co\.?|Inc\.?|Company|Group)\b", name or "", maxsplit=1)[0])
    while len(ws) > 1 and ws[0].lower() in _GENERIC_NAME_WORDS:
        ws = ws[1:]
    if not ws:
        return name or ""
    return ws[0] if len(ws[0]) >= 4 else " ".join(ws[:2])


def _split_items(text: str) -> list[str]:
    """Split a list-like field into items.

    Line breaks / bullets / semicolons win; commas next; a bare "and" only separates the *last* item of a
    comma list ("A, B and C"). "External and internal audit services" stays one item (it used to become
    "External" + "internal audit services").
    """
    src = (text or "").replace("\r", "\n")
    if _ARABIC_RE.search(src):
        raw = re.split(r"\s*(?:,|;|\||•|·|\n|،|\sو\s)\s*", src)
    else:
        lines = [ln for ln in re.split(r"\s*(?:\n|;|\||•|·|•)\s*", src) if ln.strip()]
        raw = []
        for ln in lines:
            if "," in ln:
                raw.extend(re.split(r"\s*,\s*(?:and\s+|&\s+)?|\s+(?:and|&)\s+(?=[^,]+$)", ln))
            else:
                raw.append(ln)
    out = []
    for r in raw:
        r = (r or "").strip(" .-–—:")
        r = re.sub(r"^(?:and|&|or)\s+", "", r, flags=re.IGNORECASE)
        if len(r) > 2:
            out.append(r)
    return out


# Format / production words that must never become on-screen copy ("Square Video for ...", "20-second",
# "LinkedIn video", "Developer brief").
_LEAK_RE = re.compile(
    r"(?:\b(?:(?:square|vertical|horizontal|landscape|portrait|widescreen|short|quick|animated|branded|one|single|"
    r"linkedin|instagram|tiktok|youtube|facebook|snapchat|social(?:\s+media)?|promo(?:tional)?|marketing|corporate|"
    r"\d+\s*[-–]?\s*(?:s|sec|secs|second|seconds))\s+)+(?:video|reel|clip|ad|advert|teaser|animation)s?\b"
    r"|\b(?:video|reel|clip)s?\s+(?:for|about|of|on)\b"
    r"|\b\d+\s*[-–]?\s*(?:sec|secs|second|seconds)\b"
    r"|\bdeveloper\s+brief\b|\bproduction\s+note\b|\bon[- ]screen\s+copy\b|\bvisual\s+direction\b"
    r"|\b(?:1:1|9:16|16:9|4:5)\b)",
    re.IGNORECASE,
)


def is_meta_copy(text: str) -> bool:
    """True when text contains brief/format wording that must not be shown on screen."""
    return bool(_LEAK_RE.search(text or ""))


def scrub_meta_copy(text: str) -> str:
    """Remove brief/format wording from a candidate on-screen line (may return an empty string)."""
    out = _LEAK_RE.sub(" ", text or "")
    out = re.sub(r"\s{2,}", " ", out).strip(" .,:;-–—")
    out = re.sub(r"^(?:for|about|of|on|a|an|the)\s+", "", out, flags=re.IGNORECASE)
    return out.strip()


_CAMEL_WORDS = {
    "linkedin", "youtube", "tiktok", "iphone", "ipad", "powerpoint", "whatsapp", "paypal", "quickbooks", "mckinsey",
    "javascript", "github", "openai", "chatgpt", "sharepoint", "salesforce", "hubspot", "macbook", "ebay", "einvoicing",
}
_TIMING_CELL = re.compile(
    r"^\s*\d+(?:[.,]\d+)?\s*(?:s|sec|secs|seconds)?\s*(?:[–\-—]|to)\s*\d+(?:[.,]\d+)?\s*(?:s|sec|secs|seconds)\b",
    re.IGNORECASE,
)


def _split_joined_copy(text: str, protected: set[str]) -> tuple[str, str]:
    """Split a table cell whose headline and subline were pasted without a separator.

    "External AuditIndependent audit of ..." -> ("External Audit", "Independent audit of ...").
    CamelCase brand words ("BlueLedger", "LinkedIn") are never split.
    """
    s = (text or "").strip()
    for sep in (" — ", " – ", " | ", " / "):
        if sep in s:
            a, b = s.split(sep, 1)
            return a.strip(), b.strip()
    for m in re.finditer(r"(?<=[a-z0-9\)!?%])(?=[A-Z])", s):
        p = m.start()
        tok_start = s.rfind(" ", 0, p) + 1
        tok_end = s.find(" ", p)
        token = s[tok_start: tok_end if tok_end != -1 else len(s)]
        core = re.sub(r"[^A-Za-z0-9]", "", token).lower()
        if core in protected or core in _CAMEL_WORDS:
            continue
        left = s[:p].strip()
        if len(left) < 3 or (" " not in left and len(token[: p - tok_start]) < 3):
            continue
        return left, s[p:].strip()
    return s, ""


@dataclass(frozen=True)
class StoryBeat:
    headline: str
    subtext: str
    bullets: tuple[str, ...]


def parse_storyboard(prompt: str, *, company_name: str = "") -> list[StoryBeat]:
    """Extract the exact on-screen copy from a timed brief table ("0–3 sec<TAB>copy<TAB>direction")."""
    protected = {re.sub(r"[^a-z0-9]", "", w.lower()) for w in _words(company_name)}
    beats: list[StoryBeat] = []
    for ln in (prompt or "").splitlines():
        row = ln.strip().strip("|")
        cells = [c.strip() for c in re.split(r"\t+|\s\|\s|\s{3,}", row) if c.strip()]
        if len(cells) < 2 or not _TIMING_CELL.match(cells[0]):
            continue
        copy = cells[1].strip('"“” ')
        if not copy or is_meta_copy(copy):
            continue
        head, sub = _split_joined_copy(copy, protected)
        bullets: tuple[str, ...] = ()
        for part in (sub, head):
            if part and re.search(r"\s[·•|]\s", part):
                items = tuple(i.strip() for i in re.split(r"\s*[·•|]\s*", part) if i.strip())
                if len(items) >= 2:
                    bullets = items
                    break
        beats.append(StoryBeat(headline=head, subtext=sub, bullets=bullets))
    return beats


def _parse_labelled(prompt: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for ln in (prompt or "").splitlines():
        m = _LABELLED.match(ln)
        if m:
            key = m.group(1).lower()
            key = {"hook": "headline", "title": "headline", "tagline": "headline", "call to action": "cta",
                   "benefit": "benefits"}.get(key, key)
            found.setdefault(key, m.group(2).strip().strip('"“”'))
    return found


def _strip_company_lead(topic: str, company_name: str) -> str:
    """'BlueLedger Advisory & CPAs promoting X' -> 'promoting X' (also the short brand and "'s")."""
    for name in sorted({company_name, _short_brand(company_name)}, key=len, reverse=True):
        if name and len(name) >= 3:
            topic = re.sub(rf"^\s*(?:for\s+)?{re.escape(name)}(?:'s|’s)?\s*", "", topic, count=1, flags=re.IGNORECASE)
    return topic


def extract_topic(prompt: str, *, company_name: str = "") -> str:
    """Strip instruction scaffolding from a request ("Create a 15s video promoting our X to CFOs" -> "X")."""
    for ln in (prompt or "").splitlines():
        s = ln.strip().strip('"“”')
        if not s or "\t" in s or _META_LINE.match(s) or _LABELLED.match(s) or _TIMING_CELL.match(s):
            continue
        first_sentence = re.split(r"(?<=[.!?؟])\s+", s)[0]
        if _ARABIC_RE.search(first_sentence):
            topic = _INSTRUCTION_LEAD_AR.sub("", first_sentence, count=1)
            return topic.strip(" .،!؟")
        topic = first_sentence
        for _ in range(4):
            before = topic
            topic = _INSTRUCTION_LEAD_EN.sub("", topic, count=1)
            topic = _strip_company_lead(topic, company_name)
            topic = _ACTION_VERB_EN.sub("", topic, count=1)
            if topic == before:
                break
        # "three year-end services in Saudi Arabia: external audit, Zakat, ..." -> keep the lead clause.
        topic = re.split(r"\s*[:–—]\s+", topic, maxsplit=1)[0]
        topic = re.sub(r"^(?:one|two|three|four|five|six|several|some|all|\d+)\s+", "", topic.strip(), flags=re.I)
        topic = _STYLE_TAIL_EN.sub("", topic)
        topic = _TRAILING_AUDIENCE_EN.sub("", topic)
        topic = re.sub(r"^(?:our|my|the|a|an)\s+", "", topic.strip(), flags=re.IGNORECASE)
        topic = scrub_meta_copy(topic) if is_meta_copy(topic) else topic
        return topic.strip(" .,:;!-–—")
    return ""


def _looks_like_instruction(text: str) -> bool:
    return bool(
        re.match(
            r"^\s*(?:please|create|generate|make|produce|promote|showcase|highlight|design|write|render|i want|we need)\b",
            text or "",
            re.IGNORECASE,
        )
    )


def _pick_highlight(headline: str) -> str:
    """Choose the most meaningful word of the headline to colour with the accent."""
    best, best_score = "", -1.0
    for w in _words(headline):
        core = w.strip(".,!?؟:;\"'“”")
        if not core or core.lower() in _STOPWORDS:
            continue
        score = len(core) + (6 if core.isupper() and len(core) > 1 else 0) + (5 if any(c.isdigit() for c in core) else 0)
        if score > best_score:
            best, best_score = core, score
    return best


@dataclass(frozen=True)
class MarketingCopy:
    language: str
    hook: str
    hook_sub: str
    value_headline: str
    benefits: tuple[str, ...]
    stat: str
    stat_label: str
    cta: str
    cta_button: str
    brand_short: str
    audience_tag: str
    storyboard: tuple[StoryBeat, ...] = ()
    proof_headline: str = ""
    proof_sub: str = ""
    audience_items: tuple[str, ...] = ()
    offer_items: tuple[str, ...] = ()


def _proof_statement(proof: str) -> tuple[str, str]:
    """'A Saudi firm focused on delivering reliable financial solutions with integrity' ->
    ('Reliable Financial Solutions', 'With integrity')."""
    p = (proof or "").strip().rstrip(".")
    if not p or re.match(r"^\d", p):
        return "", ""
    m = re.search(r"\b(?:focused on|committed to|dedicated to|speciali[sz]ing in|known for|delivering|providing|"
                  r"offering)\s+(?:delivering\s+|providing\s+|offering\s+)?(.+)$", p, re.IGNORECASE)
    core = m.group(1) if m else p
    parts = re.split(r"\s+(with|through|for|across|by)\s+", core, maxsplit=1)
    head = parts[0].strip(" ,.")
    sub = f"{parts[1]} {parts[2]}".strip() if len(parts) == 3 else ""
    if len(_words(head)) > MAX_HEADLINE_WORDS or len(_words(head)) < 2:
        return "", ""
    sub = sub[:1].upper() + sub[1:] if sub else ""
    return _title_case(head), _limit_words(sub, 10)


def build_marketing_copy(
    company: dict[str, Any] | None,
    *,
    prompt: str,
    headline: str | None = None,
    cta: str | None = None,
    benefits: list[str] | tuple[str, ...] | None = None,
    subtext: str | None = None,
    language: str = "auto",
) -> MarketingCopy:
    """Derive concise on-screen copy from planned copy (preferred), the company profile and the request."""
    co = company or {}
    brand = resolve_brand_guidelines(company)
    labelled = _parse_labelled(prompt)
    lang = language if language in ("en", "ar") else ("ar" if _ARABIC_RE.search(prompt or "") else "en")

    offer = str(co.get("offer") or "").strip() or brand.industry
    proof = str(co.get("proof") or "").strip()
    what = str(co.get("what_they_do") or "").strip() or brand.industry
    audience = str(co.get("audience") or "").strip()
    website = strip_url_scheme(str(co.get("website") or brand.website or ""))
    brand_short = _short_brand(brand.official_name)

    storyboard = tuple(parse_storyboard(prompt, company_name=brand.official_name))

    # ---- Hook headline (<= 7 words) ----
    planned = (headline or labelled.get("headline") or "").strip()
    if planned and (_looks_like_instruction(planned) or is_meta_copy(planned)):
        planned = scrub_meta_copy(planned) if not _looks_like_instruction(planned) else ""
        if len(_words(planned)) < 2:
            planned = ""
    if not planned and storyboard:
        planned = storyboard[0].headline
        if planned and planned[:1].islower():
            planned = _title_case(planned)
        elif planned:
            planned = _title_case(planned) if len(_words(planned)) <= MAX_HEADLINE_WORDS else planned
    topic = extract_topic(prompt, company_name=brand.official_name)
    if topic and is_meta_copy(topic):
        topic = scrub_meta_copy(topic)
    if planned:
        hook = _limit_words(planned, MAX_HEADLINE_WORDS)
    elif lang == "ar":
        base = topic or (offer if _ARABIC_RE.search(offer) else "")
        hook = _limit_words(base, MAX_HEADLINE_WORDS) if base else "حلول موثوقة لنمو أعمالك"
    elif topic and len(_words(topic)) <= 6 and not (brand_short and brand_short.lower() in topic.lower()):
        core = re.sub(r"\s+(?:readiness\s+)?(?:services?|solutions?|offerings?|packages?|programs?|readiness)$", "",
                      topic, flags=re.IGNORECASE).strip() or topic
        hook = f"Ready for {_title_case(core)}?"
    elif topic:
        hook = _title_case(_limit_words(topic, MAX_HEADLINE_WORDS))
    else:
        first_offer = (_split_items(offer) or [offer])[0]
        hook = _title_case(_limit_words(f"Expert {first_offer}", MAX_HEADLINE_WORDS))
    hook = _limit_words(hook, MAX_HEADLINE_WORDS)

    # ---- Supporting line under the hook ----
    if subtext or labelled.get("subtext"):
        hook_sub = (subtext or labelled.get("subtext") or "").strip()
    elif storyboard and storyboard[0].subtext and not headline:
        hook_sub = storyboard[0].subtext
    elif lang == "ar":
        hook_sub = what if _ARABIC_RE.search(what) else brand.official_name
    else:
        hook_sub = _limit_words(_title_case(what) if len(_words(what)) <= 4 else what[:1].upper() + what[1:], 12)

    # ---- Benefits ----
    if benefits:
        items = [str(b).strip() for b in benefits if str(b).strip()]
    elif labelled.get("benefits"):
        items = _split_items(labelled["benefits"])
    else:
        items = []
        for src in (offer, what):
            for it in _split_items(src):
                if it.lower() not in {x.lower() for x in items}:
                    items.append(it)
        if proof and lang == "en":
            items.append(proof if re.match(r"^(trusted|proven|over|more than)\b", proof, re.I) else f"Trusted by {proof}"
                         if re.match(r"^\d", proof) else proof)
        elif proof:
            items.append(proof)
    benefits_out = tuple(
        (_limit_words(it, 6) if lang == "ar" else _limit_words(it[:1].upper() + it[1:], 6)) for it in items[:3]
    )
    if not benefits_out:
        benefits_out = ("خبرة موثوقة", "نتائج ملموسة") if lang == "ar" else ("Trusted expertise", "Measurable results")

    if lang == "ar":
        value_headline = f"لماذا {brand_short}؟" if brand_short else "لماذا نحن؟"
    else:
        value_headline = f"Why {brand_short}?" if brand_short else "Why Choose Us?"

    # ---- Proof stat ("100+ Saudi corporate clients" -> "100+", "Saudi corporate clients") ----
    stat, stat_label = "", ""
    m = re.search(r"(\d[\d,.]*\s*(?:\+|%|k\+?|K\+?|m\+?|M\+?)?)\s+(.+)", proof)
    if m:
        stat, stat_label = m.group(1).strip(), _limit_words(m.group(2).strip(" ."), 6)
        if lang == "en":
            stat_label = stat_label[:1].upper() + stat_label[1:]

    # ---- CTA ----
    planned_cta = (cta or labelled.get("cta") or "").strip()
    if not planned_cta and len(storyboard) >= 2:
        last = storyboard[-1].headline
        if last and not is_meta_copy(last) and len(_words(last)) <= 8:
            planned_cta = _title_case(last)
    if planned_cta:
        cta_text = _limit_words(planned_cta, 6)
    elif lang == "ar":
        cta_text = "احجز استشارتك اليوم"
    else:
        cta_text = "Book Your Free Consultation"
    cta_button = website or (brand_short if brand_short else ("تواصل معنا" if lang == "ar" else "Get in touch"))

    aud = audience
    if lang == "en" and aud and len(_words(aud)) <= 4:
        audience_tag = f"For {aud}"
    elif lang == "ar" and aud and _ARABIC_RE.search(aud):
        audience_tag = aud
    else:
        # The logo already carries the brand name; repeating it as a kicker chip is clutter.
        audience_tag = ""
    hook = scrub_meta_copy(hook) if is_meta_copy(hook) else hook
    if len(_words(hook)) < 2:
        hook = (_title_case(_limit_words(f"Expert {(_split_items(offer) or [offer])[0]}", MAX_HEADLINE_WORDS))
                if lang == "en"
                else "حلول موثوقة لنمو أعمالك")
    if is_meta_copy(hook_sub):
        hook_sub = scrub_meta_copy(hook_sub)
    proof_headline, proof_sub = _proof_statement(proof) if lang == "en" else ("", "")
    audience_items = tuple(_limit_words(a[:1].upper() + a[1:], 5) for a in _split_items(audience)[:3]) \
        if lang == "en" else ()
    offer_items = tuple(
        (_limit_words(it, 6) if lang == "ar" else _limit_words(it[:1].upper() + it[1:], 6))
        for it in _split_items(offer)[:4]
    )
    return MarketingCopy(
        language=lang,
        hook=hook,
        hook_sub=hook_sub,
        value_headline=value_headline,
        benefits=benefits_out,
        stat=stat,
        stat_label=stat_label,
        cta=cta_text,
        cta_button=cta_button,
        brand_short=brand_short,
        audience_tag=audience_tag,
        storyboard=storyboard,
        proof_headline=proof_headline,
        proof_sub=proof_sub,
        audience_items=audience_items,
        offer_items=offer_items,
    )


_LAYOUT_WEIGHT = {"cta": 1.2, "benefits": 1.15, "pillars": 1.1, "statement": 0.85, "spotlight": 1.0, "stat": 0.95}


def _split_durations(total: float, n: int | list[str]) -> list[float]:
    """Split total seconds into scenes; text-heavy layouts and the CTA end card get a slightly longer hold.

    ``n`` is either a scene count (last scene = CTA) or the list of scene layouts.
    """
    layouts = n if isinstance(n, list) else ["hook"] * (int(n) - 1) + ["cta"]
    if len(layouts) == 1:
        return [round(float(total), 2)]
    weights = [_LAYOUT_WEIGHT.get(lay, 1.0) for lay in layouts]
    if total * max(weights) / sum(weights) > MAX_BEAT_SECONDS + 0.5:
        weights = [1.0] * len(layouts)  # long beats already: do not stretch any one layout further
    tot_w = sum(weights)
    out = [round(total * w / tot_w, 2) for w in weights[:-1]]
    out.append(round(total - sum(out), 2))
    return out


def plan_animated_scenes(
    company: dict[str, Any] | None,
    *,
    prompt: str,
    animation_style: str = "brand_intro",
    visual_theme: str = "executive_navy",
    duration: int = 5,
    aspect_ratio: str = "16:9",
    headline: str | None = None,
    cta: str | None = None,
    benefits: list[str] | tuple[str, ...] | None = None,
    subtext: str | None = None,
    language: str = "auto",
) -> AnimatedScenePlan:
    if animation_style not in ANIMATION_STYLES:
        raise ValueError(f"Unsupported animation_style: {animation_style}")
    if visual_theme not in VISUAL_THEMES:
        raise ValueError(f"Unsupported visual_theme: {visual_theme}")
    if not (MIN_ANIMATED_DURATION <= int(duration) <= MAX_ANIMATED_DURATION):
        raise ValueError(
            f"Unsupported duration {duration}s. Allowed: {MIN_ANIMATED_DURATION}-{MAX_ANIMATED_DURATION}s"
        )
    if aspect_ratio not in SUPPORTED_ANIMATED_ASPECTS:
        raise ValueError(f"Unsupported aspect_ratio {aspect_ratio}. Allowed: {SUPPORTED_ANIMATED_ASPECTS}")

    clean_prompt = (prompt or "").strip()
    brand = resolve_brand_guidelines(company)
    copy = build_marketing_copy(
        company,
        prompt=clean_prompt,
        headline=headline,
        cta=cta,
        benefits=benefits,
        subtext=subtext,
        language=language,
    )
    # Validate the request plus everything that will actually appear on screen. An empty request (e.g.
    # a branded end card) is validated on the generated copy alone.
    on_screen = ". ".join([copy.hook, copy.hook_sub, *copy.benefits, copy.cta])
    validation = validate_video_content(
        company,
        scene_prompt=clean_prompt or on_screen,
        script_en=f"{clean_prompt}. {on_screen}" if clean_prompt else on_screen,
    )
    if not validation["passed"]:
        issues = validation["scene_report"]["issues"] + validation["script_report"]["issues"]
        msg = "; ".join(i["explanation"] for i in issues if i["severity"] == "error")
        raise ValueError(f"Saudi cultural validation failed: {msg}")
    ar = copy.language == "ar"

    def _scene(layout: str, headline_: str, subtext_: str = "", *, kicker: str = "", bullets_: tuple[str, ...] = (),
               cta_: str = "", highlight: str | None = None, number: str = "") -> AnimatedScene:
        return AnimatedScene(
            index=0,
            duration_seconds=0.0,
            kicker=kicker,
            headline=headline_,
            subtext=subtext_,
            show_logo=layout in ("hook", "cta"),
            layout=layout,
            bullets=tuple(bullets_),
            cta=cta_,
            highlight=_pick_highlight(headline_) if highlight is None else highlight,
            number=number,
        )

    def _short_head(text: str) -> str:
        t = _limit_words(text, MAX_HEADLINE_WORDS)
        return _title_case(t) if (not ar and len(_words(t)) <= 5) else (t[:1].upper() + t[1:] if not ar else t)

    hook = _scene("hook", copy.hook, copy.hook_sub, kicker=copy.audience_tag)
    value = _scene("benefits", copy.value_headline, kicker=("ما نقدمه" if ar else "What you get"),
                   bullets_=copy.benefits, highlight=copy.brand_short)
    stat_scene = (_scene("stat", copy.stat, copy.stat_label or brand.market,
                         kicker=("نتائج مثبتة" if ar else "Proven results"), highlight=copy.stat)
                  if copy.stat else None)
    cta_scene = _scene("cta", copy.cta, kicker=brand.official_name, cta_=copy.cta_button)
    statement = (_scene("statement", copy.proof_headline, copy.proof_sub, kicker="Our promise")
                 if copy.proof_headline else None)
    audience = (_scene("pillars", "Who We Serve", "", kicker="Built for", bullets_=copy.audience_items,
                       highlight="Serve")
                if len(copy.audience_items) >= 2 else None)

    # (priority, scene): lower priority numbers survive when the duration only allows a few beats.
    pool: list[tuple[int, AnimatedScene]] = [(0, hook)]
    story = [b for b in copy.storyboard if b.headline]
    if len(story) >= 2 and not headline:
        if len(story[0].bullets) >= 2:
            topic = extract_topic(clean_prompt, company_name=brand.official_name)
            pill_head = _short_head(topic) if topic and len(_words(topic)) <= 6 else ("خدماتنا" if ar else "Our Services")
            pool.append((2, _scene("pillars", pill_head, kicker=("ما نقدمه" if ar else "What we cover"),
                                   bullets_=tuple(_limit_words(b, 4) for b in story[0].bullets[:3]))))
        middle = story[1:-1] if len(story) >= 3 else story[1:]
        for i, b in enumerate(middle[:6]):
            sub = b.subtext if not is_meta_copy(b.subtext) else scrub_meta_copy(b.subtext)
            pool.append((1, _scene("spotlight", _short_head(b.headline), _limit_words(sub, 12),
                                   number=f"{i + 1:02d}", highlight="")))
        if stat_scene is not None:
            pool.append((3, stat_scene))
        if statement is not None:
            pool.append((3, statement))
        pool.append((4, value))
        if audience is not None:
            pool.append((5, audience))
    else:
        pool.append((1, value))
        if stat_scene is not None:
            pool.append((2, stat_scene))
        if duration >= 25:
            spot_items = list(copy.benefits[:3])
            if duration >= 50:
                spot_items += [o for o in copy.offer_items if o not in spot_items][:1]
            for i, b in enumerate(spot_items):
                pool.append((4, _scene("spotlight", _short_head(b), number=f"{i + 1:02d}", highlight="")))
        if statement is not None:
            pool.append((3, statement))
        if audience is not None:
            pool.append((5, audience))
    pool.append((0, cta_scene))

    if duration <= 7:
        # Short cut-down: hook with brand -> CTA.
        target = 2
    elif duration <= 12:
        target = 3
    else:
        target = min(MAX_SCENES, max(4, math.ceil(duration / TARGET_BEAT_SECONDS)))
    # Drop the least important beats (latest first among equal priority) until the count fits.
    while len(pool) > target:
        worst = max(range(len(pool)), key=lambda k: (pool[k][0], k))
        pool.pop(worst)
    chosen = [sc for _p, sc in pool]
    if duration / max(1, len(chosen)) > MAX_BEAT_SECONDS and not ar and copy.hook_sub \
            and 2 <= len(_words(copy.hook_sub)) <= MAX_HEADLINE_WORDS and not story:
        # Not enough distinct copy: give the hook's supporting line its own kinetic statement beat.
        chosen.insert(1, _scene("statement", _title_case(copy.hook_sub), ""))
    # Still too few beats for the duration: add recap beats before the CTA (company offer at a glance, then a
    # kinetic reprise of the hook) so no single layout holds for more than ~6 s.
    fillers: list[AnimatedScene] = []
    glance = list(copy.offer_items[:3])
    if len(glance) >= 2 and not ar:
        fillers.append(_scene("pillars", f"{copy.brand_short} at a Glance" if copy.brand_short else "At a Glance",
                              kicker="Our expertise", bullets_=tuple(_limit_words(g, 4) for g in glance),
                              highlight=copy.brand_short))
    fillers.append(_scene("statement", copy.hook, ""))
    while duration / max(1, len(chosen)) > MAX_BEAT_SECONDS * 0.88 and fillers and len(chosen) < MAX_SCENES:
        chosen.insert(max(1, len(chosen) - 1), fillers.pop(0))
    if animation_style == "brand_intro" and not clean_prompt and duration <= 7:
        # End-card use (e.g. after realistic footage): brand + CTA only.
        chosen = [cta_scene]

    durations = _split_durations(float(duration), [sc.layout for sc in chosen])
    scenes = tuple(
        AnimatedScene(**{**sc.to_dict(), "index": i + 1, "duration_seconds": d, "bullets": tuple(sc.bullets),
                         "transition": "fade" if i == 0 else TRANSITIONS[(i - 1) % len(TRANSITIONS)]})
        for i, (sc, d) in enumerate(zip(chosen, durations))
    )

    return AnimatedScenePlan(
        brand_slug=brand.slug,
        company_name=brand.official_name,
        animation_style=animation_style,
        visual_theme=visual_theme,
        aspect_ratio=aspect_ratio,
        total_duration_seconds=duration,
        scenes=scenes[:MAX_SCENES],
        cultural_passed=True,
        language=copy.language,
    )
