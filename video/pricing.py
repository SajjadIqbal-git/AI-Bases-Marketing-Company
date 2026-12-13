"""Centralized, configurable video pricing and spend-limit enforcement."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any


class PricingError(Exception):
    """Base error for pricing configuration and spend-limit checks."""


class SpendApprovalError(PricingError):
    """Raised when a paid generation request lacks explicit user/workflow approval."""


class SpendLimitExceededError(PricingError):
    """Raised when estimated spend exceeds the configured maximum permitted spend."""


@dataclass(frozen=True)
class ModelPricingConfig:
    provider: str
    model: str
    rates_per_second_usd: dict[str, float]
    default_resolution: str
    duration_buffer_seconds: float = 0.0
    notes: tuple[str, ...] = ()


# Conservative upper-bound indicative reference rates (not guaranteed provider charges).
# Rates can be overridden via VIDEO_PRICING_OVERRIDES_JSON in .env.
DEFAULT_MODEL_PRICING: dict[str, ModelPricingConfig] = {
    "minimax/h3-max-turbo/text-to-video": ModelPricingConfig(
        provider="fal",
        model="minimax/h3-max-turbo/text-to-video",
        rates_per_second_usd={
            "480P": 0.025,
            "768P": 0.040,
            "1080P": 0.080,
        },
        default_resolution="768P",
        duration_buffer_seconds=0.7,
        notes=(
            "Conservative estimate: includes +0.7s/scene buffer because H3 Max Turbo output may run ~0.7s longer than requested.",
            "Indicative reference rate only; actual provider billing may differ.",
        ),
    ),
    "minimax/h3-max-turbo/image-to-video": ModelPricingConfig(
        provider="fal",
        model="minimax/h3-max-turbo/image-to-video",
        rates_per_second_usd={
            "480P": 0.025,
            "768P": 0.040,
            "1080P": 0.080,
        },
        default_resolution="768P",
        duration_buffer_seconds=0.7,
        notes=(
            "Conservative estimate: includes +0.7s/scene buffer because H3 Max Turbo output may run ~0.7s longer than requested.",
            "Indicative reference rate only; actual provider billing may differ.",
        ),
    ),
    "fal-ai/minimax/hailuo-02/standard/image-to-video": ModelPricingConfig(
        provider="fal",
        model="fal-ai/minimax/hailuo-02/standard/image-to-video",
        rates_per_second_usd={
            "512P": 0.022,
            "768P": 0.058,
        },
        default_resolution="768P",
        duration_buffer_seconds=0.0,
        notes=(
            "Conservative upper-bound estimate ($0.022/s at 512P from $0.017-$0.022/s range; $0.058/s at 768P from $0.045-$0.058/s range).",
            "Indicative reference rate only; actual provider billing may differ.",
        ),
    ),
    "fal-ai/ltx-video": ModelPricingConfig(
        provider="fal",
        model="fal-ai/ltx-video",
        rates_per_second_usd={
            "480P": 0.004,
            "720P": 0.004,
        },
        default_resolution="720P",
        duration_buffer_seconds=0.0,
        notes=(
            "Ultra-low-cost fal.ai LTX Video (~$0.02 per 5-second clip).",
            "Indicative reference rate only; actual provider billing may differ.",
        ),
    ),
    "fal-ai/kling-video/ai-avatar/v2/standard": ModelPricingConfig(
        provider="fal",
        model="fal-ai/kling-video/ai-avatar/v2/standard",
        rates_per_second_usd={
            "720P": 0.0562,
        },
        default_resolution="720P",
        duration_buffer_seconds=0.0,
        notes=(
            "Kling AI Avatar v2 Standard (~$0.0562/s = ~$0.28 per 5s talking character with lip-sync & gestures).",
            "Indicative reference rate only; actual provider billing may differ.",
        ),
    ),
    "fal-ai/kling-video/ai-avatar/v2/pro": ModelPricingConfig(
        provider="fal",
        model="fal-ai/kling-video/ai-avatar/v2/pro",
        rates_per_second_usd={
            "720P": 0.115,
        },
        default_resolution="720P",
        duration_buffer_seconds=0.0,
        notes=(
            "Kling AI Avatar v2 Pro (~$0.115/s per fal.ai model page) - highest lip-sync/gesture realism.",
            "Indicative reference rate only; actual provider billing may differ.",
        ),
    ),
    "minimax/h3-max/lip-sync/image-to-video": ModelPricingConfig(
        provider="fal",
        model="minimax/h3-max/lip-sync/image-to-video",
        rates_per_second_usd={
            "480P": 0.05,
            "768P": 0.08,
            "1080P": 0.16,
        },
        default_resolution="768P",
        duration_buffer_seconds=0.0,
        notes=(
            "MiniMax H3 Max Lip Sync (~$0.08/s at 768P per fal.ai model page; x1.2 above 15 s) - presenter renders in ~20 s.",
            "Indicative reference rate only; actual provider billing may differ.",
        ),
    ),
    "animated/motion-graphics-v1": ModelPricingConfig(
        provider="local_animated",
        model="animated/motion-graphics-v1",
        rates_per_second_usd={
            "720P": 0.0,
            "1080P": 0.0,
        },
        default_resolution="720P",
        duration_buffer_seconds=0.0,
        notes=("Local Pillow + FFmpeg animated rendering; $0.00 external API cost.",),
    ),
    "stock/realistic-v1": ModelPricingConfig(
        provider="stock",
        model="stock/realistic-v1",
        rates_per_second_usd={
            "720P": 0.0,
            "1080P": 0.0,
        },
        default_resolution="720P",
        duration_buffer_seconds=0.0,
        notes=("Free Pixabay stock video API + local FFmpeg composition; $0.00 API cost.",),
    ),
    "free/scene-video-v1": ModelPricingConfig(
        provider="free_engine",
        model="free/scene-video-v1",
        rates_per_second_usd={
            "720P": 0.0,
            "1080P": 0.0,
        },
        default_resolution="720P",
        duration_buffer_seconds=0.0,
        notes=("Free video engine (video_engine): free-tier script + voice, local render; $0.00 API cost.",),
    ),
    "openai/ai-scene-video-v1": ModelPricingConfig(
        provider="openai_video",
        model="openai/ai-scene-video-v1",
        # Previously $0.00, so these real OpenAI image/TTS/LLM charges were invisible to spend tracking.
        # ~1 medium gpt-image per ~5s of video + narration + script LLM ~= $0.012 per output second.
        rates_per_second_usd={
            "720P": 0.012,
            "1080P": 0.012,
        },
        default_resolution="720P",
        duration_buffer_seconds=0.0,
        notes=(
            "Custom OpenAI scene images + narration + FFmpeg motion composition.",
            "Approximate: ~1 medium-quality image per 5s plus TTS and script tokens; actual OpenAI billing may differ.",
        ),
    ),
}


class CompanyQuotaError(PricingError):
    """Raised when a company exceeds its daily spend or concurrent-job allowance."""


def company_daily_spend_limit_usd() -> float:
    raw = os.getenv("VIDEO_DAILY_SPEND_LIMIT_USD", "25").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 25.0


def company_max_active_jobs() -> int:
    raw = os.getenv("VIDEO_MAX_ACTIVE_JOBS_PER_COMPANY", "3").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 3


@dataclass(frozen=True)
class CostEstimate:
    provider: str
    model: str
    resolution: str
    duration_seconds: float
    billable_duration_upper_bound_seconds: float
    scene_count: int
    rate_per_second_usd: float
    estimated_total_usd: float
    max_spend_limit_usd: float
    within_spend_limit: bool
    pricing_source: str
    is_verified_live_price: bool
    assumptions: tuple[str, ...] = field(default_factory=tuple)
    actual_cost_usd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_max_spend_usd() -> float:
    raw = os.getenv("VIDEO_MAX_SPEND_USD", "1.00").strip()
    try:
        val = float(raw)
        return max(0.01, round(val, 4))
    except ValueError:
        return 1.00


def _load_pricing_overrides() -> dict[str, dict[str, float]]:
    raw = os.getenv("VIDEO_PRICING_OVERRIDES_JSON", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PricingError(f"Invalid VIDEO_PRICING_OVERRIDES_JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise PricingError("VIDEO_PRICING_OVERRIDES_JSON must be a JSON object")
    overrides: dict[str, dict[str, float]] = {}
    for model_id, res_map in parsed.items():
        if isinstance(res_map, dict):
            try:
                overrides[str(model_id)] = {str(k): float(v) for k, v in res_map.items()}
            except (TypeError, ValueError) as exc:
                raise PricingError(f"Invalid rate in VIDEO_PRICING_OVERRIDES_JSON for {model_id}: {exc}") from exc
    return overrides


def get_model_pricing(model: str) -> ModelPricingConfig:
    if model not in DEFAULT_MODEL_PRICING:
        raise PricingError(f"No pricing configuration found for model: {model}")
    base = DEFAULT_MODEL_PRICING[model]
    overrides = _load_pricing_overrides().get(model)
    if not overrides:
        return base
    merged_rates = dict(base.rates_per_second_usd)
    merged_rates.update(overrides)
    return ModelPricingConfig(
        provider=base.provider,
        model=base.model,
        rates_per_second_usd=merged_rates,
        default_resolution=base.default_resolution,
        duration_buffer_seconds=base.duration_buffer_seconds,
        notes=base.notes + ("Pricing rate overridden by VIDEO_PRICING_OVERRIDES_JSON.",),
    )


def estimate_cost(
    model: str,
    *,
    resolution: str | None = None,
    duration_seconds: float,
    scene_count: int = 1,
    max_spend_usd: float | None = None,
    verified_rate_per_second_usd: float | None = None,
    extra_usd: float = 0.0,
    extra_note: str | None = None,
) -> CostEstimate:
    """Estimate a job's cost. ``extra_usd`` adds companion renders billed with the job (e.g. the B-roll
    cutaways of a presenter reel) so approval and the spend cap cover everything the job orders."""
    if duration_seconds <= 0:
        raise PricingError("duration_seconds must be greater than 0")
    if scene_count < 1:
        raise PricingError("scene_count must be at least 1")

    cfg = get_model_pricing(model)
    res_key = (resolution or cfg.default_resolution).strip()
    # Match case-insensitively against configured resolution keys.
    matched_key = next(
        (k for k in cfg.rates_per_second_usd if k.lower() == res_key.lower()),
        None,
    )
    if matched_key is None:
        supported = ", ".join(cfg.rates_per_second_usd.keys())
        raise PricingError(
            f"Unsupported resolution '{res_key}' for {model}. Supported: {supported}"
        )

    if verified_rate_per_second_usd is not None:
        if verified_rate_per_second_usd < 0:
            raise PricingError("verified_rate_per_second_usd cannot be negative")
        rate = float(verified_rate_per_second_usd)
        billable_upper = float(duration_seconds)
        pricing_source = "verified_live"
        is_verified = True
        assumptions = ("Calculated using a verified live provider rate.",)
    else:
        rate = cfg.rates_per_second_usd[matched_key]
        billable_upper = round(float(duration_seconds) + cfg.duration_buffer_seconds, 2)
        pricing_source = "estimated_conservative_upper_bound"
        is_verified = False
        assumptions = cfg.notes

    extra = max(0.0, float(extra_usd or 0.0))
    if extra > 0:
        assumptions = (*assumptions, extra_note or f"Includes ${extra:.3f} of companion renders.")
    if cfg.provider == "fal" and os.getenv("VIDEO_TEST_MODE", "false").strip().lower() in ("1", "true", "yes", "on"):
        # Free test mode renders sample footage locally: nothing is sent to (or billed by) fal.ai.
        rate, extra = 0.0, 0.0
        assumptions = (*assumptions, "Test mode: sample footage rendered locally, no fal.ai charge.")
    total = round(rate * billable_upper * int(scene_count) + extra, 4)
    # A caller/client-supplied limit may only LOWER the server cap (VIDEO_MAX_SPEND_USD), never raise it.
    server_cap = float(default_max_spend_usd())
    limit = round(min(float(max_spend_usd), server_cap) if max_spend_usd is not None else server_cap, 4)
    return CostEstimate(
        provider=cfg.provider,
        model=cfg.model,
        resolution=matched_key,
        duration_seconds=float(duration_seconds),
        billable_duration_upper_bound_seconds=billable_upper,
        scene_count=int(scene_count),
        rate_per_second_usd=rate,
        estimated_total_usd=total,
        max_spend_limit_usd=limit,
        within_spend_limit=total <= limit,
        pricing_source=pricing_source,
        is_verified_live_price=is_verified,
        assumptions=assumptions,
    )


# ---------------------------------------------------------------------------------------------------
# Realistic multi-scene layout: the single source of truth for what a multi-scene job orders.
# The /estimate endpoint, job creation (approval + spend caps) and the worker all use it, so the price
# the user approves is exactly the footage the job requests.
# ---------------------------------------------------------------------------------------------------

MULTI_SCENE_MIN_SECONDS = 10
MULTI_SCENE_MAX_SECONDS = 60
MULTI_SCENE_CLIP_SECONDS = 5  # text-to-video models look best (and cut most dynamically) at 5 s
MULTI_SCENE_END_CARD_FROM_SECONDS = 20  # shorter videos are all footage, no branded end card


@dataclass(frozen=True)
class MultiSceneLayout:
    target_seconds: int
    scene_count: int
    clip_seconds: int  # length ordered (and billed) per scene
    scene_seconds: float  # length each scene is shown (clip trimmed when shorter)
    end_card_seconds: int  # locally rendered branded end card ($0)

    @property
    def footage_seconds(self) -> float:
        return round(self.scene_count * self.scene_seconds, 3)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["footage_seconds"] = self.footage_seconds
        return data


def multi_scene_layout(
    target_seconds: float | int | None, supported_durations: tuple[int, ...] | list[int] | None = None
) -> MultiSceneLayout:
    """How a realistic multi-scene video of ``target_seconds`` is built.

    * >= 20 s: N parallel 5 s footage scenes + a 5-9 s branded end card, N = (target - 5) // 5
      (20 s -> 3 scenes, 30 s -> 5, 45 s -> 8, 60 s -> 11).
    * 10-19 s: 2-3 scenes and no end card; each scene is ordered at the next whole second and trimmed.
    The produced video always runs exactly ``target_seconds`` (the end card may be extended locally,
    for free, only when the narration runs long).
    """
    supported = tuple(int(d) for d in (supported_durations or range(5, 16)))
    try:
        t = int(round(float(target_seconds if target_seconds is not None else 15)))
    except (TypeError, ValueError):
        t = 15
    t = max(MULTI_SCENE_MIN_SECONDS, min(MULTI_SCENE_MAX_SECONDS, t))
    base = MULTI_SCENE_CLIP_SECONDS if MULTI_SCENE_CLIP_SECONDS in supported else min(supported)
    if t < MULTI_SCENE_END_CARD_FROM_SECONDS:
        n = 2 if t < 15 else 3
        clip = -(-t // n)  # ceil
        if clip not in supported:
            # e.g. a model that only renders 5 s clips: more, shorter (trimmed) scenes.
            n = -(-t // base)
            clip = base
        return MultiSceneLayout(t, n, clip, round(t / n, 3), 0)
    n = (t - base) // base
    return MultiSceneLayout(t, n, base, float(base), t - n * base)


def scene_concurrency() -> int:
    """How many footage scenes are rendered at once (bounded so long videos don't flood the provider)."""
    try:
        return max(1, min(8, int(os.getenv("VIDEO_SCENE_CONCURRENCY", "4"))))
    except ValueError:
        return 4


def validate_spend_limit(estimate: CostEstimate, *, approved: bool) -> None:
    """Enforce explicit approval and maximum spend limit before any paid submission."""
    if not approved:
        raise SpendApprovalError(
            "Explicit user confirmation is required before submitting a paid video generation job."
        )
    if not estimate.within_spend_limit:
        raise SpendLimitExceededError(
            f"Estimated cost ${estimate.estimated_total_usd:.4f} exceeds max spend limit "
            f"${estimate.max_spend_limit_usd:.4f} for {estimate.model}."
        )
