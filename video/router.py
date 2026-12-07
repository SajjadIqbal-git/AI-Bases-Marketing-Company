"""FastAPI router for persistent video generation jobs and temporary media access."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

import db
from video import jobs, storage
from video.pricing import PricingError, SpendApprovalError, SpendLimitExceededError
from video.providers.base import VideoValidationError
from video.providers.fal_provider import FalVideoProvider

router = APIRouter(prefix="/api/video", tags=["video"])


class CreateVideoJobPayload(BaseModel):
    provider: str = "fal"
    model: str
    generation_mode: str  # "text_to_video" | "image_to_video"
    prompt: str = Field(..., min_length=1, max_length=2000)
    duration: int | None = None
    resolution: str | None = None
    aspect_ratio: str = "16:9"
    source_draft_id: int | None = None
    end_image_url: str | None = None
    prompt_enhance: bool = False
    seed: int | None = None
    cost_approved: bool = False
    max_spend_usd: float | None = None
    idempotency_key: str | None = Field(default=None, max_length=128)


def _require_company_id(request: Request) -> int | JSONResponse:
    raw = request.session.get("company_id")
    if not raw:
        return JSONResponse(
            {"ok": False, "message": "Authentication required.", "login_url": "/login"},
            status_code=401,
        )
    company_id = int(raw)
    if db.get_company(company_id) is None:
        request.session.clear()
        return JSONResponse(
            {"ok": False, "message": "Authentication required.", "login_url": "/login"},
            status_code=401,
        )
    return company_id


def _serialize_job(job: dict[str, Any], assets: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    job_id = int(job["id"])
    asset_list = []
    for asset in assets or []:
        if asset.get("status") == storage.ASSET_READY:
            asset_list.append(
                {
                    "id": asset["id"],
                    "asset_type": asset["asset_type"],
                    "content_type": asset["content_type"],
                    "size_bytes": asset["size_bytes"],
                    "sha256": asset.get("sha256"),
                    "expires_at": asset.get("expires_at"),
                    "media_url": f"/api/video/jobs/{job_id}/media",
                }
            )
    return {
        "id": job_id,
        "provider": job["provider"],
        "model": job["model"],
        "generation_mode": job["generation_mode"],
        "prompt": job["prompt"],
        "settings": job.get("settings") or {},
        "estimated_cost_usd": job["estimated_cost_usd"],
        "actual_cost_usd": job.get("actual_cost_usd"),
        "cost_approved": bool(job.get("cost_approved")),
        "status": job["status"],
        "cancellation_pending": job["status"] == jobs.STATUS_CANCEL_REQUESTED,
        "attempt_count": job["attempt_count"],
        "max_attempts": job["max_attempts"],
        "error_code": job.get("error_code"),
        "error_message": job.get("error_message"),
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
        "expires_at": job.get("expires_at"),
        "completed_at": job.get("completed_at"),
        "assets": asset_list,
    }


@router.post("/jobs")
def create_job(request: Request, body: CreateVideoJobPayload):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    if body.provider != "fal":
        return JSONResponse({"ok": False, "message": "Unsupported video provider."}, status_code=400)
    if body.generation_mode not in ("text_to_video", "image_to_video"):
        return JSONResponse(
            {"ok": False, "message": "generation_mode must be text_to_video or image_to_video."},
            status_code=400,
        )

    provider = FalVideoProvider()
    try:
        caps = provider.get_capabilities(body.model)
    except VideoValidationError as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

    if caps.mode != body.generation_mode:
        return JSONResponse(
            {
                "ok": False,
                "message": f"Model '{body.model}' supports '{caps.mode}', not '{body.generation_mode}'.",
            },
            status_code=400,
        )

    duration = body.duration if body.duration is not None else caps.default_duration
    resolution = body.resolution or caps.default_resolution
    if duration not in caps.supported_durations:
        return JSONResponse(
            {"ok": False, "message": f"Unsupported duration {duration}s for {body.model}."},
            status_code=400,
        )

    if body.generation_mode == "text_to_video":
        if body.aspect_ratio not in caps.supported_aspect_ratios:
            return JSONResponse(
                {"ok": False, "message": f"Unsupported aspect_ratio '{body.aspect_ratio}'."},
                status_code=400,
            )
    else:
        if not body.source_draft_id:
            return JSONResponse(
                {"ok": False, "message": "source_draft_id is required for image_to_video."},
                status_code=400,
            )
        draft = db.get_draft(body.source_draft_id, company_id)
        if draft is None:
            return JSONResponse(
                {"ok": False, "message": "Source image draft not found."},
                status_code=404,
            )

    settings: dict[str, Any] = {
        "duration": duration,
        "resolution": resolution,
        "prompt_enhance": body.prompt_enhance,
    }
    if body.generation_mode == "text_to_video":
        settings["aspect_ratio"] = body.aspect_ratio
    else:
        settings["source_draft_id"] = body.source_draft_id
        if body.end_image_url:
            settings["end_image_url"] = body.end_image_url
    if body.seed is not None:
        settings["seed"] = body.seed

    try:
        job, estimate, created = jobs.create_video_job(
            company_id=company_id,
            provider=body.provider,
            model=body.model,
            generation_mode=body.generation_mode,
            prompt=body.prompt,
            settings=settings,
            duration_seconds=duration,
            resolution=resolution,
            cost_approved=body.cost_approved,
            max_spend_usd=body.max_spend_usd,
            idempotency_key=body.idempotency_key,
        )
    except (SpendApprovalError, SpendLimitExceededError, PricingError) as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

    return JSONResponse(
        {
            "ok": True,
            "created": created,
            "job": _serialize_job(job),
            "cost_estimate": estimate.to_dict(),
        },
        status_code=201 if created else 200,
    )


@router.get("/jobs/{job_id}")
def get_job_details(request: Request, job_id: int):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    job = jobs.get_job_for_company(job_id, company_id)
    if job is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)
    assets = jobs.list_job_assets(job_id, company_id)
    return {"ok": True, "job": _serialize_job(job, assets)}


@router.get("/jobs/{job_id}/status")
def get_job_status(request: Request, job_id: int):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    job = jobs.get_job_for_company(job_id, company_id)
    if job is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)
    return {
        "ok": True,
        "id": job["id"],
        "status": job["status"],
        "cancellation_pending": job["status"] == jobs.STATUS_CANCEL_REQUESTED,
        "attempt_count": job["attempt_count"],
        "error_code": job.get("error_code"),
        "error_message": job.get("error_message"),
        "expires_at": job.get("expires_at"),
        "updated_at": job["updated_at"],
    }


@router.post("/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: int):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    updated = jobs.request_cancel(job_id, company_id)
    if updated is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)
    return {"ok": True, "job": _serialize_job(updated)}


@router.get("/jobs/{job_id}/media")
def get_job_media(request: Request, job_id: int, download: int = 0):
    company_id = _require_company_id(request)
    if isinstance(company_id, JSONResponse):
        return company_id

    job = jobs.get_job_for_company(job_id, company_id)
    if job is None:
        return JSONResponse({"ok": False, "message": "Video job not found."}, status_code=404)
    if job["status"] == jobs.STATUS_EXPIRED:
        return JSONResponse({"ok": False, "message": "Video has expired."}, status_code=410)
    if job["status"] != jobs.STATUS_COMPLETED:
        return JSONResponse({"ok": False, "message": "Video is not ready yet."}, status_code=409)

    assets = [
        a
        for a in jobs.list_job_assets(job_id, company_id)
        if a["asset_type"] == "video" and a["status"] == storage.ASSET_READY
    ]
    if not assets:
        return JSONResponse({"ok": False, "message": "Video file is no longer available."}, status_code=404)

    asset = assets[0]
    path = storage.get_video_storage().resolve_existing(asset["storage_key"])
    if path is None:
        return JSONResponse({"ok": False, "message": "Video file is missing."}, status_code=404)

    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="postroom-video-{job_id}.mp4"'
    return FileResponse(path, media_type=asset["content_type"], headers=headers)
