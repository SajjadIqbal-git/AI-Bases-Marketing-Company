"""Per-platform post captions for a finished video ($0: Gemini free tier, Cloudflare Llama backup).
Platform-size exports are made by :func:`video_engine.compositor.export_platform_versions`.

Each caption is assembled from parts the model writes separately, so the structure is guaranteed:
``hook`` (first line - what shows before "more"), ``body`` (two short storytelling sentences), ``cta``, and
hashtags in three tiers - broad reach, niche / topic, location / industry - combined per platform:

* TikTok           9 tags = 3 broad + 4 niche + 2 location; hook + 2-sentence story + CTA; <= 2,200 chars.
* Instagram Reels  5 tags = 2 broad + 2 niche + 1 location (Instagram allows at most 5 per post since
                   Dec 2025); same hook / story / CTA shape.
* YouTube Shorts   SEO title under 60 characters (keywords first), keyword-rich description, #Shorts + 2 topic tags.
* LinkedIn         professional value hook (first ~150 chars stand alone), short spaced paragraphs, 3-4 industry tags.
* X                one sharp value line + CTA, 1-2 tags, <= 280 characters in total.
* Facebook Reels   conversational, a question that invites comments / shares / saves, 2-3 tags.
* Snapchat         one casual line, 1-2 tags, <= 160 characters.

"Trending" here means tags the model knows to be high-volume for the niche; no paid trend API is used.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("postroom.video_engine.captions")

PLATFORMS: dict[str, dict[str, Any]] = {
    "tiktok": {"label": "TikTok", "aspect": "9:16", "size": (1080, 1920), "max_chars": 2200,
               "tags": {"broad": 3, "niche": 4, "local": 2},
               "style": "Hook-driven first line (a curiosity gap or bold claim, under 80 characters), then exactly two "
                        "punchy storytelling sentences, then a clear call to action. Native, conversational tone."},
    "instagram": {"label": "Instagram Reels", "aspect": "9:16", "size": (1080, 1920), "max_chars": 2200,
                  "tags": {"broad": 2, "niche": 2, "local": 1},
                  "style": "Hook first line under 125 characters (what shows before 'more'), two short storytelling "
                           "sentences, a clear call to action (save / share / visit)."},
    "youtube_shorts": {"label": "YouTube Shorts", "aspect": "9:16", "size": (1080, 1920), "max_chars": 1000,
                       "tags": {"broad": 0, "niche": 2, "local": 0}, "fixed_tags": ["#Shorts"], "title": 60,
                       "style": "SEO title under 60 characters with the main search keyword first. Description: a "
                                "keyword-rich first sentence (what viewers will learn), one supporting sentence, a call "
                                "to action."},
    "linkedin": {"label": "LinkedIn", "aspect": "16:9", "size": (1920, 1080), "max_chars": 3000,
                 "tags": {"broad": 1, "niche": 2, "local": 1},
                 "style": "Professional, value-focused hook that stands alone in the first 150 characters; body = two "
                          "short paragraphs with one practical takeaway; soft call to action. No emoji."},
    "x": {"label": "X (Twitter)", "aspect": "16:9", "size": (1280, 720), "max_chars": 280,
          "tags": {"broad": 0, "niche": 1, "local": 1},
          "style": "One sharp value statement as the hook, body may be empty, short call to action. Under 220 "
                   "characters before hashtags."},
    "facebook": {"label": "Facebook Reels", "aspect": "9:16", "size": (1080, 1920), "max_chars": 1000,
                 "tags": {"broad": 1, "niche": 1, "local": 1},
                 "style": "Friendly and conversational; body ends with a question that invites comments; call to "
                          "action to share or save for later."},
    "snapchat": {"label": "Snapchat Spotlight", "aspect": "9:16", "size": (1080, 1920), "max_chars": 160,
                 "tags": {"broad": 1, "niche": 1, "local": 0},
                 "style": "One short casual hook line under 90 characters; body and call to action empty or 3-4 words."},
}


@dataclass
class PlatformPost:
    """One platform's ready-to-post caption."""

    platform: str
    label: str
    caption: str
    hashtags: list[str]
    title: str = ""

    @property
    def text(self) -> str:
        """Caption followed by the hashtags, as pasted into the platform."""
        tags = " ".join(self.hashtags)
        return f"{self.caption}\n\n{tags}".strip() if tags else self.caption

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return {"platform": self.platform, "label": self.label, "title": self.title, "caption": self.caption,
                "hashtags": self.hashtags, "text": self.text}


_TAG = re.compile(r"#?([\w؀-ۿ]+)")

# Context-aware patterns detecting internal video-production prompts leaked into captions.
_PRODUCTION_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("generate_video", re.compile(r"\b(?:generate|create|produce|render)\s+(?:a|an|the)?\s*(?:[\w-]+\s+){0,5}video\b", re.I)),
    ("animated_promo", re.compile(r"\b3d\s+animated\s+(?:corporate\s+)?(?:promotional\s+)?video\b", re.I)),
    ("scene_label", re.compile(r"\bscene\s*[#:]?\s*\d+\s*[-–—:]", re.I)),
    ("video_duration", re.compile(r"\b(?:video\s+duration|target\s+duration)\s*[:=]", re.I)),
    ("animation_style", re.compile(r"\banimation\s+style\s*[:=]", re.I)),
    ("camera_movement", re.compile(r"\bcamera\s+(?:movement|angle|pan|zoom)\s*[:=]", re.I)),
    ("voiceover_instr", re.compile(r"\bvoiceover\s+(?:instructions?|script|direction)\s*[:=]", re.I)),
    ("prompt_heading", re.compile(r"^\s*#{1,3}\s*(?:scene|storyboard|prompt|objective|instructions)\b", re.I | re.M)),
)


def contains_production_instructions(text: str) -> list[str]:
    """Return list of leaked production-instruction pattern names found in ``text``."""
    raw = str(text or "")
    return [name for name, rx in _PRODUCTION_LEAK_PATTERNS if rx.search(raw)]


def marketing_fallback_caption(company: dict[str, Any] | None, *, language: str = "en") -> dict[str, str]:
    """Clean, publish-ready marketing caption built purely from the company profile (never from raw prompts)."""
    company = company or {}
    name = str(company.get("company_name") or "our team").strip()
    what = str(company.get("what_they_do") or "professional advisory and business solutions").strip().rstrip(".")
    if language == "ar":
        return {
            "hook": f"وضوح مالي. قرارات أقوى. نمو مستدام.",
            "body": f"وراء كل عمل ناجح أساس مالي قوي. في {name} نساعد الشركات على تعزيز أدائها عبر {what}.",
            "cta": f"تواصل مع {name} لاكتشاف كيف يمكننا دعم أعمالك.",
        }
    return {
        "hook": "Financial Clarity. Stronger Decisions. Sustainable Growth.",
        "body": f"Behind every successful business is a strong financial foundation. At {name}, we support organizations with {what}.",
        "cta": f"Connect with {name} to explore how we can support your business.",
    }


def _clean_tags(raw: Any, limit: int | None = None) -> list[str]:
    tags: list[str] = []
    items = raw if isinstance(raw, list) else re.split(r"[\s,]+", str(raw or ""))
    for t in items:
        m = _TAG.search(str(t))
        if not m:
            continue
        tag = "#" + m.group(1)
        if tag.lower() not in {x.lower() for x in tags}:
            tags.append(tag)
    return tags if limit is None else tags[:limit]


def _tiered_tags(raw: Any, quotas: dict[str, int], fixed: list[str] | None = None) -> list[str]:
    """Combine tag tiers by quota (broad / niche / local), no duplicates; a short tier is topped up from the
    others so the total is kept. ``raw`` may also be a flat list (taken in order)."""
    out: list[str] = list(fixed or [])
    total = len(out) + sum(quotas.values())
    seen = {t.lower() for t in out}

    def take(tags: list[str], n: int) -> None:
        for t in tags:
            if n <= 0:
                break
            if t.lower() not in seen:
                out.append(t)
                seen.add(t.lower())
                n -= 1

    if isinstance(raw, dict):
        tiers = {k: _clean_tags(raw.get(k)) for k in ("broad", "niche", "local")}
        for k in ("broad", "niche", "local"):
            take(tiers[k], quotas.get(k, 0))
        for k in ("niche", "local", "broad"):
            take(tiers[k], total - len(out))
    else:
        take(_clean_tags(raw), total - len(out))
    return out[:total]


def _compose(d: dict[str, Any]) -> str:
    """hook / body / cta -> caption with clean spacing (falls back to a single 'caption' field)."""
    strip_tags = lambda s: re.sub(r"\s*(#[\w؀-ۿ]+\s*)+$", "", str(s or "").strip())  # noqa: E731
    parts = [strip_tags(d.get(k)) for k in ("hook", "body", "cta")]
    parts = [p for p in parts if p]
    if parts:
        return "\n\n".join(parts)
    return strip_tags(d.get("caption"))


def _fit(post: PlatformPost, max_chars: int) -> PlatformPost:
    """Trim the caption (never the hashtags) so caption + hashtags fit the platform limit."""
    tags = " ".join(post.hashtags)
    room = max_chars - (len(tags) + 2 if tags else 0)
    if len(post.caption) > room:
        cut = post.caption[: max(0, room - 1)].rsplit(" ", 1)[0].rstrip(",;:-")
        post.caption = cut + "…"
    return post


def _fit_title(title: str, limit: int) -> str:
    title = re.sub(r"\s+", " ", str(title or "")).strip().strip('"')
    if len(title) <= limit:
        return title
    cut = title[: limit - 1].rsplit(" ", 1)[0].rstrip(",;:-|")
    return cut + "…"


def generate_platform_captions(
    *,
    company: dict[str, Any] | None,
    script: str,
    topic: str = "",
    language: str = "en",
    platforms: list[str] | None = None,
    chat: Callable[[str, str], str] | None = None,
    explicit_caption: str = "",
    main_description: str = "",
    image_description: str = "",
    video_description: str = "",
) -> list[PlatformPost]:
    """Return exact user-supplied caption verbatim when present; otherwise run one free LLM call."""
    platforms = [p for p in (platforms or list(PLATFORMS)) if p in PLATFORMS]

    from video_engine.caption_extractor import extract_explicit_caption

    extracted = extract_explicit_caption(
        explicit_caption=explicit_caption,
        main_description=main_description,
        image_description=image_description,
        video_description=video_description or topic,
    )
    if extracted.is_explicit:
        # Byte-for-byte preservation: never call the LLM, never rewrite, never append tags.
        return [
            PlatformPost(p, PLATFORMS[p]["label"], extracted.text, (), "")
            for p in platforms
        ]

    if chat is None:
        from video_engine.ai_clients import free_chat

        chat = free_chat()
    company = company or {}
    lang_name = "Arabic (Modern Standard, Saudi-friendly)" if language == "ar" else "English"
    rules = []
    for p in platforms:
        spec = PLATFORMS[p]
        q = spec["tags"]
        title = f" Title under {spec['title']} characters." if spec.get("title") else ""
        rules.append(f'- "{p}": {spec["style"]}{title} Hashtags: {q["broad"]} broad, {q["niche"]} niche, '
                     f'{q["local"]} location/industry.')
    system = (
        "You are a senior social media strategist for B2B professional services in Saudi Arabia and the GCC. Write "
        f"posts in {lang_name} for a short marketing video, tuned to each platform's algorithm: strong hook, "
        "watch-time and save/share prompts, native tone. At most 2 emoji (none on LinkedIn or X), no clickbait, no "
        "invented statistics, no 'game-changer', 'unlock', 'elevate', 'delve'. Hashtags: real, high-volume tags "
        "people search in this niche, no spaces inside a tag. Tiers: broad = large reach (e.g. #SmallBusiness "
        "#Business #Entrepreneur), niche = the topic (e.g. #ZATCA #EInvoicing #VAT #Fatoora), local = place or "
        "industry (e.g. #Riyadh #SaudiArabia #KSA #SaudiBusiness). Give 4 tags in every tier.\n"
        'Reply with JSON only: {"posts": {"<platform>": {"title": "", "hook": "", "body": "", "cta": "", '
        '"hashtags": {"broad": ["#..."], "niche": ["#..."], "local": ["#..."]}}}}. "title" only for youtube_shorts.\n'
        "Platforms:\n" + "\n".join(rules)
    )
    user = (f"Company: {company.get('company_name') or ''}\nWebsite: {company.get('website') or ''}\n"
            f"What they do: {company.get('what_they_do') or ''}\nTopic: {topic}\nVideo voiceover script:\n{script[:2500]}")
    try:
        raw = chat(system, user)
        m = re.search(r"\{.*\}", raw or "", re.DOTALL)
        data = json.loads(m.group(0), strict=False) if m else {}  # strict=False: raw newlines inside strings
    except Exception as exc:  # noqa: BLE001 - every free writer failed or replied badly
        logger.warning("Caption writer unavailable (%s); using offline captions.", exc)
        data = {}
    posts_raw = data.get("posts") if isinstance(data, dict) else None
    if not isinstance(posts_raw, dict) or not posts_raw:
        posts_raw = offline_posts(company=company, script=script, topic=topic, language=language)
    out: list[PlatformPost] = []
    for p in platforms:
        spec = PLATFORMS[p]
        d = posts_raw.get(p) or {}
        composed = _compose(d)
        if contains_production_instructions(composed):
            logger.warning("Rejected %s caption containing production instructions; using clean marketing copy.", p)
            fb = marketing_fallback_caption(company, language=language)
            composed = _compose(fb)
        tags = _tiered_tags(d.get("hashtags"), spec["tags"], spec.get("fixed_tags"))
        title = _fit_title(d.get("title"), spec["title"]) if spec.get("title") else ""
        out.append(_fit(PlatformPost(p, spec["label"], composed, tags, title), spec["max_chars"]))
    return out


_OFFLINE_TAGS = {
    "en": {"broad": ["#SmallBusiness", "#Business", "#Entrepreneur", "#Marketing"],
           "niche": ["#Finance", "#Accounting", "#Tax", "#Compliance"],
           "local": ["#SaudiArabia", "#Riyadh", "#KSA", "#SaudiBusiness"]},
    "ar": {"broad": ["#ريادة_الأعمال", "#أعمال", "#مشاريع_صغيرة", "#تسويق"],
           "niche": ["#محاسبة", "#ضريبة", "#مالية", "#امتثال"],
           "local": ["#السعودية", "#الرياض", "#KSA", "#SaudiArabia"]},
}


def offline_posts(*, company: dict[str, Any] | None, script: str, topic: str = "",
                  language: str = "en") -> dict[str, dict[str, Any]]:
    """Plain posts from the script without any AI (same shape as the LLM reply's "posts"): the first sentence
    is the hook, the next two the body, the company CTA closes; generic tiered hashtags plus topic words."""
    company = company or {}
    sentences = [x.strip() for x in re.split(r"(?<=[.!?؟])\s+", " ".join((script or "").split())) if x.strip()]
    hook = sentences[0] if sentences else str(topic or company.get("company_name") or "")
    body = " ".join(sentences[1:3])
    cta = str(company.get("cta") or "") or ("تواصل معنا اليوم" if language == "ar" else "Talk to us today.")
    tags = {k: list(v) for k, v in _OFFLINE_TAGS["ar" if language == "ar" else "en"].items()}
    topic_tags = ["#" + w.capitalize() for w in re.findall(r"[A-Za-z]{4,}", topic or "")
                  if w.lower() not in {"about", "explain", "video", "with", "from", "your", "their", "this", "that", "small",
                                       "businesses", "business", "phase", "saudi"}]
    tags["niche"] = list(dict.fromkeys(topic_tags[:2] + tags["niche"]))
    title = str(topic or hook).strip()
    return {p: {"title": title, "hook": hook, "body": body, "cta": cta, "hashtags": tags} for p in PLATFORMS}


def captions_markdown(posts: list[PlatformPost], *, video_name: str = "") -> str:
    """Markdown with one section per platform (title first for YouTube)."""
    lines = [f"# Social captions{(' - ' + video_name) if video_name else ''}", ""]
    for post in posts:
        lines.append(f"## {post.label}")
        if post.title:
            lines.append(f"**Title:** {post.title}")
            lines.append("")
        lines.append(post.text)
        lines.append("")
    return "\n".join(lines)


def captions_text(posts: list[PlatformPost], *, video_name: str = "") -> str:
    """Plain text, ready to paste: one block per platform."""
    out = [f"Social captions - {video_name}" if video_name else "Social captions", ""]
    for post in posts:
        out.append("=" * 8 + f" {post.label} " + "=" * 8)
        if post.title:
            out.append(f"TITLE: {post.title}")
            out.append("")
        out.append(post.text)
        out.append("")
    return "\n".join(out)


def captions_json(posts: list[PlatformPost]) -> str:
    """JSON object keyed by platform."""
    return json.dumps({p.platform: p.to_dict() for p in posts}, ensure_ascii=False, indent=1)


def write_captions(posts: list[PlatformPost], video: Path) -> Path:
    """Write ``<video>_captions.md`` / ``.txt`` / ``.json`` next to the video; returns the .md path."""
    md = video.with_name(video.stem + "_captions.md")
    md.write_text(captions_markdown(posts, video_name=video.name), encoding="utf-8")
    md.with_suffix(".txt").write_text(captions_text(posts, video_name=video.name), encoding="utf-8")
    md.with_suffix(".json").write_text(captions_json(posts), encoding="utf-8")
    return md


__all__ = ["PLATFORMS", "PlatformPost", "captions_json", "captions_markdown", "captions_text", "generate_platform_captions", "offline_posts",
           "write_captions"]
