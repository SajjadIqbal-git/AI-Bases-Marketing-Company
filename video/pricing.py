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
}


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
            overrides[str(model_id)] = {str(k): float(v) for k, v in res_map.items()}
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
) -> CostEstimate:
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

    total = round(rate * billable_upper * int(scene_count), 4)
    limit = round(float(max_spend_usd if max_spend_usd is not None else default_max_spend_usd()), 4)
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
