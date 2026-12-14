"""Clients for the free online services, each with a chain of free fallbacks. No paid API is ever called.

* **Script / captions** (:func:`free_chat`): every Gemini free-tier model in turn, then every Cloudflare Workers
  AI text model in turn (:data:`CLOUDFLARE_LLM_MODELS`). Each model has its own quota, so one running out just
  moves to the next.
* **Voice** (:func:`synthesize_voice`): Gemini TTS models in turn, then Cloudflare Aura-2 (English), then
  offline Piper (:func:`video.voiceover.free_voice_chain`).
* **Stock footage**: Pixabay (:func:`search_pixabay_video`).
* **AI stills** (:func:`cloudflare_image`): Cloudflare image models in turn (:data:`CLOUDFLARE_IMAGE_MODELS`).

Downloads are cached in :data:`CACHE_DIR` (Pixabay requires caching); :func:`video_engine.compositor.prune_cache`
removes old files. Licence (checked Dec 2026): Pixabay footage is free for commercial use without attribution
in the video; API users are asked to credit it (``<name>_credits.txt``).
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

from video_engine.config import USER_AGENT, cache_dir, has_keys, secret
from video_engine.errors import FreeVideoError

logger = logging.getLogger("postroom.video_engine.ai_clients")

CACHE_DIR = cache_dir()
# Ordered by how well each follows the planner's word count (measured Dec 2026 on 20 s / 40 s briefs:
# Scout 44/84 words for targets 41/87, Mistral 53/83, Llama 3.3 16/34, GPT-OSS 40/13). All return valid JSON;
# llama-3.1-8b was retired (HTTP 410).
CLOUDFLARE_LLM_MODELS = (
    "@cf/meta/llama-4-scout-17b-16e-instruct",
    "@cf/mistralai/mistral-small-3.1-24b-instruct",
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    "@cf/openai/gpt-oss-20b",
)
CLOUDFLARE_IMAGE_MODELS = (
    "@cf/black-forest-labs/flux-1-schnell",
    "@cf/leonardo/lucid-origin",
    "@cf/leonardo/phoenix-1.0",
)
_CF_BASE = "https://api.cloudflare.com/client/v4/accounts/{acct}/ai"

ChatFn = Callable[[str, str], str]


@dataclass(frozen=True)
class Footage:
    """A downloaded (or local) clip or still used as a scene background."""

    path: Path
    kind: str  # "video" | "image"
    source: str  # "pixabay" | "cloudflare" | "library"
    credit: str  # e.g. "Video by Jane Doe on Pixabay"
    page_url: str = ""
    duration: float = 0.0
    uid: str = ""  # "pixabay:123" / "library:<stem>": used to avoid repeating a clip

    def key(self) -> str:
        """Stable identity used to avoid showing the same clip twice."""
        return self.uid or f"{self.source}:{self.path.stem}"


def available_sources() -> list[str]:
    """Online visual sources whose keys are configured."""
    out = []
    if has_keys("PIXABAY_API_KEY"):
        out.append("pixabay")
    if has_keys("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"):
        out.append("cloudflare")
    return out


# ------------------------------------------------------------------------------------ keywords

STOPWORDS = frozenset("a an the of in on at to for with and or by from is are be as that this its their our your".split())
# Stock clips with these tags never suit a business video unless the scene asks for them (stemmed forms).
OFF_TOPIC_TAGS = frozenset(
    "cat kitten dog puppy pet animal bird horse fish wildlife insect baby toddler bikini swimsuit beach party "
    "halloween christmas wedding alcohol beer wine cocktail "
    "kaleidoscope fractal psychedelic trippy mandala abstract neon particles particle purple disco rave concert "
    "fireworks galaxy nebula tunnel vj loop wallpaper colorful rainbow cartoon anime glitter sparkle bokeh "
    "magic fantasy cosmic wormhole hypnotic".split()
)


def stem(word: str) -> str:
    """Crude singular form for tag matching ("businessmen" ~ "businessman", "offices" ~ "office")."""
    w = word.lower()
    if w.endswith("men"):
        return w[:-3] + "man"
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


OFF_TOPIC_TAGS = frozenset(stem(w) for w in OFF_TOPIC_TAGS)


def query_words(text: str) -> set[str]:
    """Stemmed content words of a search query or tag list."""
    return {stem(w) for w in re.findall(r"[A-Za-z]+", text or "") if w.lower() not in STOPWORDS}


# ------------------------------------------------------------------------------------ http helpers

def _cache_path(kind: str, key: str, suffix: str) -> Path:
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
    p = CACHE_DIR / kind / f"{h}{suffix}"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _download(url: str, dest: Path, *, max_bytes: int = 120_000_000) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, timeout=60.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as r:
        r.raise_for_status()
        size = 0
        with tmp.open("wb") as fh:
            for chunk in r.iter_bytes(1 << 16):
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError("download too large")
                fh.write(chunk)
    tmp.replace(dest)
    return dest


_SECRET_PARAM = re.compile(r"((?:key|token|api_key|access_token)=)[^&\s'\"]+", re.IGNORECASE)


def safe_error(exc: BaseException) -> str:
    """Exception text safe to log: API keys in request URLs (Pixabay puts the key in the query) are redacted."""
    return _SECRET_PARAM.sub(r"\1***", str(exc))


def retry_after(resp: httpx.Response, default: float = 5.0, cap: float = 30.0) -> float:
    """Seconds to wait after a 429, from the response headers (bounded)."""
    try:
        return min(cap, max(1.0, float(resp.headers.get("retry-after") or resp.headers.get("x-ratelimit-reset") or default)))
    except ValueError:
        return default


# ------------------------------------------------------------------------------------ stock footage

def _orientation(aspect: str) -> str:
    return "portrait" if aspect == "9:16" else ("square" if aspect == "1:1" else "landscape")


def _pick_file(files: list[dict[str, Any]], aspect: str, *, w_key: str, h_key: str,
               allow_crop: bool = False) -> dict[str, Any] | None:
    """Best rendition: matches the orientation, at least 720 px on the short side, smallest above that.

    ``allow_crop``: also accept the other orientation when it is large enough that the renderer's centre crop
    still has >= 600 px across (a 1920x1080 clip cropped to 9:16 is 607x1080 - most Pixabay clips are
    landscape)."""
    want_portrait = aspect == "9:16"
    ok = []
    for f in files:
        w, h = int(f.get(w_key) or 0), int(f.get(h_key) or 0)
        if not w or not h:
            continue
        if aspect != "1:1" and (h > w) != want_portrait:
            if not allow_crop or min(w, h) < 1080:
                continue
        short = min(w, h)
        if short >= 720:
            ok.append((short, f))
    if not ok:
        return None
    ok.sort(key=lambda x: x[0])
    return ok[0][1]


def search_pixabay_video(query: str, aspect: str, *, min_seconds: float = 4.0, skip: set[str] | None = None) -> Footage | None:
    """Best tag-matched Pixabay clip for ``query`` (downloaded and cached), or None. Needs PIXABAY_API_KEY.

    Only hits whose tags share a word with the query are kept (best overlap first); clips shot in the
    frame's orientation win over large ones that need a centre crop."""
    key = secret("PIXABAY_API_KEY")
    if not key:
        return None
    r = httpx.get("https://pixabay.com/api/videos/", timeout=30.0,
                  params={"key": key, "q": query[:100], "safesearch": "true", "per_page": 20},
                  headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    want = query_words(query)
    # One shared tag is too loose ("accountant tablet finance" matched a cat on a tablet): a multi-word
    # query needs two tag words in common, and clips about animals, babies, etc. are dropped unless asked for.
    need = min(2, len(want))
    scored = []
    for v in r.json().get("hits", []):
        tags = query_words(str(v.get("tags") or ""))
        if (tags & OFF_TOPIC_TAGS) - want:
            continue
        overlap = len(want & tags)
        if overlap >= need or not want or "tags" not in v:
            scored.append((overlap, v))
    scored.sort(key=lambda x: -x[0])
    hits = [v for _, v in scored]
    for allow_crop in (False, True):
        for v in hits:
            vid = f"pixabay:{v.get('id')}"
            if skip and vid in skip:
                continue
            if float(v.get("duration") or 0) < min_seconds:
                continue
            files = [{**(val or {}), "rendition": k} for k, val in (v.get("videos") or {}).items()
                     if isinstance(val, dict)]
            f = _pick_file(files, aspect, w_key="width", h_key="height", allow_crop=allow_crop)
            if not f or not f.get("url"):
                continue
            dest = _download(f["url"], _cache_path("pixabay", vid, ".mp4"))
            return Footage(dest, "video", "pixabay", f"Video by {v.get('user') or 'a Pixabay creator'} on Pixabay",
                           v.get("pageURL", ""), float(v.get("duration") or 0), uid=vid)
    return None


# ------------------------------------------------------------------------------------ Cloudflare

def cloudflare_image_models() -> list[str]:
    """Workers AI image models to try, in order (env CLOUDFLARE_IMAGE_MODELS overrides)."""
    return [m.strip() for m in os.getenv("CLOUDFLARE_IMAGE_MODELS", "").split(",") if m.strip()] or list(CLOUDFLARE_IMAGE_MODELS)


def _cloudflare_image_bytes(acct: str, tok: str, model: str, prompt: str, aspect: str) -> bytes | None:
    """One image from one Workers AI model (JSON base64 or raw image reply), or None."""
    w, h = {"9:16": (768, 1344), "1:1": (1024, 1024)}.get(aspect, (1344, 768))
    body: dict[str, Any] = {"prompt": prompt[:2000]}
    if "flux-1-schnell" in model:
        body["steps"] = 6  # square output; the renderer crops it
    else:
        body.update(width=w, height=h)
    r = httpx.post(f"{_CF_BASE.format(acct=acct)}/run/{model}", json=body,
                   headers={"Authorization": f"Bearer {tok}"}, timeout=120.0)
    r.raise_for_status()
    if (r.headers.get("content-type") or "").startswith("image/"):
        return r.content or None
    img = (r.json().get("result") or {}).get("image")
    return base64.b64decode(img) if img else None


def cloudflare_image(prompt: str, aspect: str) -> Footage | None:
    """Free AI still from Cloudflare Workers AI (cached): each model in :func:`cloudflare_image_models` in turn
    (FLUX.1 schnell, then Leonardo Lucid Origin, then Phoenix). None when Cloudflare is not configured or
    every model fails."""
    acct, tok = secret("CLOUDFLARE_ACCOUNT_ID"), secret("CLOUDFLARE_API_TOKEN")
    if not (acct and tok):
        return None
    dest = _cache_path("cloudflare", f"{aspect}|{prompt}", ".jpg")
    if dest.is_file():
        return Footage(dest, "image", "cloudflare", "", "", uid=f"cloudflare:{dest.stem}")
    for model in cloudflare_image_models():
        try:
            data = _cloudflare_image_bytes(acct, tok, model, prompt, aspect)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            logger.warning("Cloudflare image %s failed: %s", model, safe_error(exc))
            continue
        if data:
            dest.write_bytes(data)
            return Footage(dest, "image", "cloudflare", "", "", uid=f"cloudflare:{dest.stem}")
    return None


def cloudflare_models() -> list[str]:
    """Workers AI text models to try, in order (env CLOUDFLARE_LLM_MODELS overrides)."""
    return [m.strip() for m in os.getenv("CLOUDFLARE_LLM_MODELS", "").split(",") if m.strip()] or list(CLOUDFLARE_LLM_MODELS)


def cloudflare_chat(system: str, user: str, *, max_tokens: int = 1600, temperature: float = 0.6) -> str:
    """Reply from a free Workers AI text model (each of :func:`cloudflare_models` in turn); one retry on 429
    per model. Markdown code fences around a JSON reply are removed.

    Raises RuntimeError when Cloudflare is not configured or every model fails."""
    acct, tok = secret("CLOUDFLARE_ACCOUNT_ID"), secret("CLOUDFLARE_API_TOKEN")
    if not (acct and tok):
        raise RuntimeError("Cloudflare Workers AI is not configured (CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN).")
    last: Exception | None = None
    for model in cloudflare_models():
        for attempt in range(2):
            try:
                r = httpx.post(f"{_CF_BASE.format(acct=acct)}/v1/chat/completions",
                               headers={"Authorization": f"Bearer {tok}"}, timeout=120.0,
                               json={"model": model, "max_tokens": max_tokens, "temperature": temperature,
                                     "messages": [{"role": "system", "content": system},
                                                  {"role": "user", "content": user}]})
                if r.status_code == 429 and attempt == 0:
                    time.sleep(retry_after(r))
                    continue
                r.raise_for_status()
                text = ((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text)
                if text.strip():
                    return text
                raise ValueError("empty reply")
            except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
                last = exc
                logger.warning("Cloudflare %s failed: %s", model, safe_error(exc))
                break
    raise RuntimeError(f"Cloudflare Workers AI unavailable: {last}")


# ------------------------------------------------------------------------------------ Gemini

def free_chat() -> ChatFn:
    """JSON-returning chat on free tiers only: every Gemini free model in turn (each has its own quota), then
    Cloudflare Workers AI (Llama). The returned function raises :class:`FreeVideoError` when all fail."""
    import generate

    client = generate.chat_client("gemini") if secret("GEMINI_API_KEY") else None
    models = generate.models_for("gemini") if client is not None else []

    def chat(system: str, user: str) -> str:
        last: Exception | None = None
        for model in models:
            try:
                r = client.chat.completions.create(
                    model=model, temperature=0.6, max_tokens=1600, response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                text = r.choices[0].message.content or ""
                if text.strip():
                    return text
            except Exception as exc:  # noqa: BLE001 - quota / transient: try the next free model
                last = exc
                logger.warning("Gemini %s failed: %s", model, exc)
        try:
            return cloudflare_chat(system + "\nReply with one JSON object only.", user)
        except RuntimeError as exc:
            raise FreeVideoError(f"No free script writer available (Gemini: {last}; Cloudflare: {exc})") from exc

    return chat


def synthesize_voice(text: str, dest: Path, *, language: str = "en", gender: str = "male") -> float:
    """Voice-over WAV at ``dest`` from the free voice chain (Gemini TTS models -> Cloudflare Aura -> Piper).
    Returns the duration in seconds; raises :class:`FreeVideoError` when every voice fails."""
    from video.voiceover import VoiceoverError, VoiceProfile, free_voice_chain, validate_wav_bytes

    prof = VoiceProfile("free", language, gender, "professional", "Free voice", "gemini_tts", language, age_group="middle")
    try:
        free_voice_chain().synthesize(text, prof, dest)
    except VoiceoverError as exc:
        raise FreeVideoError(f"No free voice available: {exc}") from exc
    seconds, _ = validate_wav_bytes(dest.read_bytes())
    return float(seconds)


__all__ = [
    "CACHE_DIR", "CLOUDFLARE_IMAGE_MODELS", "CLOUDFLARE_LLM_MODELS", "ChatFn", "Footage", "STOPWORDS",
    "available_sources", "cloudflare_chat", "cloudflare_image", "cloudflare_image_models", "cloudflare_models",
    "free_chat", "query_words", "retry_after", "safe_error", "search_pixabay_video", "stem", "synthesize_voice",
]
