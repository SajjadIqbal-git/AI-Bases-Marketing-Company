"""Dedicated persistent background worker for video generation jobs."""

from __future__ import annotations

import logging
import os
import signal
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from dotenv import load_dotenv

import db
import temp_storage
from video import jobs, storage
from video.animated.planner import plan_animated_scenes
from video.animated.renderer import AnimatedCancelledError, render_animated_video
from video.composer import ComposerMissingDependencyError
from video.providers.base import (
    ImageToVideoRequest,
    TextToVideoRequest,
    VideoProvider,
    VideoProviderError,
)
from video.providers.fal_provider import FalVideoProvider

logger = logging.getLogger("postroom.video.worker")


def worker_concurrency() -> int:
    raw = os.getenv("VIDEO_WORKER_CONCURRENCY", "1").strip()
    try:
        return max(1, min(4, int(raw)))
    except ValueError:
        return 1


def worker_poll_interval() -> float:
    raw = os.getenv("VIDEO_WORKER_POLL_SECONDS", "3.0").strip()
    try:
        return max(0.5, float(raw))
    except ValueError:
        return 3.0


def worker_job_timeout_seconds() -> float:
    raw = os.getenv("VIDEO_JOB_TIMEOUT_SECONDS", "900").strip()
    try:
        return max(30.0, float(raw))
    except ValueError:
        return 900.0


class VideoWorker:
    """Dedicated worker that claims queued jobs, runs provider lifecycle, and cleans up media."""

    def __init__(
        self,
        *,
        provider: VideoProvider | None = None,
        video_storage: storage.LocalTempVideoStorage | None = None,
        worker_id: str | None = None,
        poll_interval_seconds: float | None = None,
        job_timeout_seconds: float | None = None,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self.provider = provider or FalVideoProvider()
        self.storage = video_storage or storage.get_video_storage()
        self.worker_id = worker_id or f"{socket.gethostname()}-{os.getpid()}"
        self.poll_interval = (
            poll_interval_seconds if poll_interval_seconds is not None else worker_poll_interval()
        )
        self.job_timeout = (
            job_timeout_seconds if job_timeout_seconds is not None else worker_job_timeout_seconds()
        )
        self._sleep = sleep_fn

    def _load_source_image_bytes(self, job: dict[str, Any]) -> tuple[bytes, str]:
        settings = job.get("settings") or {}
        draft_id = settings.get("source_draft_id")
        if not draft_id:
            raise ValueError("Image-to-video job is missing source_draft_id.")
        draft = db.get_draft(int(draft_id), int(job["company_id"]))
        if draft is None:
            raise ValueError("Source draft was not found for this company.")
        key = (draft.get("image_key") or "").strip()
        if key:
            data = temp_storage.get_storage().get_bytes(key)
            if data:
                return data, "image/png"
        path_str = (draft.get("image_path") or "").strip()
        if path_str:
            from pathlib import Path

            p = Path(path_str)
            if p.is_file():
                return p.read_bytes(), "image/png"
        raise ValueError("Source draft image is missing or expired.")

    def _submit_job(self, job: dict[str, Any]) -> tuple[str, list[str]]:
        settings = job.get("settings") or {}
        mode = job["generation_mode"]
        model = job["model"]
        approved = bool(job.get("cost_approved"))
        duration = settings.get("duration")
        resolution = settings.get("resolution")
        prompt_enhance = bool(settings.get("prompt_enhance", False))
        seed = settings.get("seed")

        if mode == "text_to_video":
            sub = self.provider.submit_text_to_video(
                TextToVideoRequest(
                    model=model,
                    prompt=job["prompt"],
                    duration=int(duration) if duration is not None else None,
                    resolution=str(resolution) if resolution else None,
                    aspect_ratio=str(settings.get("aspect_ratio") or "16:9"),
                    seed=int(seed) if seed is not None else None,
                    prompt_enhance=prompt_enhance,
                    approved=approved,
                    max_spend_usd=float(job["estimated_cost_usd"]),
                )
            )
        elif mode == "image_to_video":
            img_bytes, ctype = self._load_source_image_bytes(job)
            sub = self.provider.submit_image_to_video(
                ImageToVideoRequest(
                    model=model,
                    prompt=job["prompt"],
                    image_bytes=img_bytes,
                    image_content_type=ctype,
                    end_image_url=settings.get("end_image_url"),
                    duration=int(duration) if duration is not None else None,
                    resolution=str(resolution) if resolution else None,
                    seed=int(seed) if seed is not None else None,
                    prompt_enhance=prompt_enhance,
                    approved=approved,
                    max_spend_usd=float(job["estimated_cost_usd"]),
                )
            )
        else:
            raise ValueError(f"Unsupported generation_mode: {mode}")

        return sub.request_id, list(sub.uploaded_input_urls)

    def _process_animated_job(self, job: dict[str, Any]) -> str:
        job_id = int(job["id"])
        company_id = int(job["company_id"])
        settings = job.get("settings") or {}
        if not jobs.mark_submitting(job_id):
            return str((jobs.get_job(job_id) or {}).get("status") or jobs.STATUS_FAILED)
        try:
            company = db.get_company(company_id)
            plan = plan_animated_scenes(
                company,
                prompt=job["prompt"],
                animation_style=str(settings.get("animation_style") or "brand_intro"),
                visual_theme=str(settings.get("visual_theme") or "executive_navy"),
                duration=int(settings.get("duration") or 5),
                aspect_ratio=str(settings.get("aspect_ratio") or "16:9"),
            )
            jobs.mark_downloading(job_id)
            storage_key, dest_path = self.storage.asset_path(job_id, "output.mp4")
            work_dir = self.storage.job_dir(job_id) / "anim_frames"

            def _is_cancelled() -> bool:
                cur = jobs.get_job(job_id)
                return bool(cur and cur["status"] in (jobs.STATUS_CANCEL_REQUESTED, jobs.STATUS_CANCELLED))

            render_res = render_animated_video(
                company=company,
                plan=plan,
                output_path=dest_path,
                work_dir=work_dir,
                cancel_check=_is_cancelled,
            )
            size_bytes, sha256 = storage.validate_video_file(render_res.output_path)
            jobs.create_video_asset(
                job_id=job_id,
                company_id=company_id,
                asset_type="video",
                storage_key=storage_key,
                content_type="video/mp4",
                size_bytes=size_bytes,
                sha256=sha256,
            )
            jobs.mark_completed(job_id, actual_cost_usd=0.0)
            return jobs.STATUS_COMPLETED
        except AnimatedCancelledError:
            jobs.mark_cancelled(job_id, "Animated rendering cancelled by user.")
            return jobs.STATUS_CANCELLED
        except ComposerMissingDependencyError as exc:
            return jobs.mark_failed_or_retry(
                job_id,
                error_code="missing_ffmpeg",
                error_message=str(exc),
                retryable=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Animated video job %s failed: %s", job_id, exc)
            return jobs.mark_failed_or_retry(
                job_id,
                error_code="animated_render_error",
                error_message=f"Animated rendering failed: {exc}",
                retryable=False,
            )

    def process_job(self, job: dict[str, Any]) -> str:
        """Execute a claimed job through submission, polling, download, validation, and cleanup."""
        if job.get("generation_mode") == "animated":
            return self._process_animated_job(job)
        job_id = int(job["id"])
        company_id = int(job["company_id"])
        model = str(job["model"])
        request_id = (job.get("provider_request_id") or "").strip()
        uploaded_urls: list[str] = list(job.get("uploaded_urls") or [])

        try:
            if not request_id:
                if not jobs.mark_submitting(job_id):
                    return str((jobs.get_job(job_id) or {}).get("status") or jobs.STATUS_FAILED)
                request_id, uploaded_urls = self._submit_job(job)
                jobs.save_provider_submission(
                    job_id,
                    provider_request_id=request_id,
                    uploaded_urls=uploaded_urls,
                )
            elif job.get("status") != jobs.STATUS_CANCEL_REQUESTED:
                # Resumed after restart with an existing provider_request_id: do not re-submit.
                jobs.save_provider_submission(
                    job_id,
                    provider_request_id=request_id,
                    uploaded_urls=uploaded_urls,
                )

            deadline = time.monotonic() + self.job_timeout
            cancel_sent = False
            while True:
                current = jobs.get_job(job_id)
                cancel_requested = bool(current and current["status"] == jobs.STATUS_CANCEL_REQUESTED)

                if cancel_requested and not cancel_sent:
                    try:
                        accepted = self.provider.cancel_job(model, request_id)
                        if accepted:
                            cancel_sent = True
                            jobs.record_cancel_attempt(
                                job_id,
                                error_code="cancel_pending",
                                error_message="Cancellation requested; awaiting provider terminal confirmation.",
                            )
                        else:
                            jobs.record_cancel_attempt(
                                job_id,
                                error_code="cancel_unconfirmed",
                                error_message="Provider did not confirm cancellation; checking provider status.",
                            )
                    except VideoProviderError as exc:
                        logger.warning(
                            "Provider cancel failed (%s) for job %s: %s", exc.code, job_id, exc
                        )
                        jobs.record_cancel_attempt(
                            job_id,
                            error_code=f"cancel_{exc.code}",
                            error_message="Cancellation unconfirmed due to provider error/timeout; checking provider status.",
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Provider cancel failed for job %s: %s", job_id, exc)
                        jobs.record_cancel_attempt(
                            job_id,
                            error_code="cancel_unconfirmed",
                            error_message="Cancellation unconfirmed due to unexpected error; checking provider status.",
                        )

                if time.monotonic() > deadline:
                    if cancel_requested:
                        jobs.record_cancel_attempt(
                            job_id,
                            error_code="cancel_unconfirmed",
                            error_message="Cancellation confirmation timed out; remote job status remains unconfirmed.",
                        )
                        return jobs.STATUS_CANCEL_REQUESTED
                    return jobs.mark_failed_or_retry(
                        job_id,
                        error_code="timeout",
                        error_message="Video generation timed out while waiting for provider.",
                        retryable=True,
                    )

                try:
                    st = self.provider.get_job_status(model, request_id)
                except VideoProviderError as exc:
                    if cancel_requested:
                        logger.warning(
                            "Status check during cancellation failed (%s) for job %s: %s",
                            exc.code,
                            job_id,
                            exc,
                        )
                        jobs.record_cancel_attempt(
                            job_id,
                            error_code="cancel_status_unconfirmed",
                            error_message="Cancellation requested, but provider status could not be retrieved.",
                        )
                        self._sleep(self.poll_interval)
                        continue
                    raise

                if st.state == "completed":
                    break
                if st.state == "cancelled":
                    jobs.mark_cancelled(job_id, "Cancelled and confirmed by provider.")
                    self._best_effort_provider_cleanup(uploaded_urls)
                    return jobs.STATUS_CANCELLED
                if st.state == "failed":
                    res_status = jobs.mark_failed_or_retry(
                        job_id,
                        error_code="provider_failed",
                        error_message=st.error_message or "Provider reported generation failure.",
                        retryable=False,
                    )
                    self._best_effort_provider_cleanup(uploaded_urls)
                    return res_status
                self._sleep(self.poll_interval)

            jobs.mark_downloading(job_id)
            result = self.provider.get_job_result(model, request_id)
            storage_key, dest_path = self.storage.asset_path(job_id, "output.mp4")
            dl = self.provider.download_result(result, dest_path)
            size_bytes, sha256 = storage.validate_video_file(dl.local_path)

            jobs.create_video_asset(
                job_id=job_id,
                company_id=company_id,
                asset_type="video",
                storage_key=storage_key,
                content_type=dl.content_type or "video/mp4",
                size_bytes=size_bytes,
                sha256=sha256,
            )
            jobs.mark_completed(job_id, actual_cost_usd=result.actual_cost_usd)

            cleanup_targets = list(uploaded_urls)
            if result.video_url:
                cleanup_targets.append(result.video_url)
            self._best_effort_provider_cleanup(cleanup_targets)
            return jobs.STATUS_COMPLETED

        except VideoProviderError as exc:
            logger.warning("Provider error on video job %s (%s): %s", job_id, exc.code, exc)
            return jobs.mark_failed_or_retry(
                job_id,
                error_code=exc.code,
                error_message=str(exc),
                retryable=exc.retryable,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error processing video job %s: %s", job_id, exc)
            return jobs.mark_failed_or_retry(
                job_id,
                error_code="worker_error",
                error_message=f"Video processing failed: {exc}",
                retryable=False,
            )

    def _best_effort_provider_cleanup(self, urls: list[str]) -> None:
        if not urls:
            return
        try:
            report = self.provider.cleanup_provider_media(urls)
            if not report.all_deleted:
                logger.warning(
                    "Partial provider CDN cleanup (deleted=%d, failed=%d)",
                    len(report.deleted_urls),
                    len(report.failed_urls),
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Provider CDN cleanup skipped/failed: %s", exc)

    def run_once(self) -> bool:
        """Claim and process a single queued job if available. Returns True if a job ran."""
        job = jobs.claim_next_job(self.worker_id)
        if job is None:
            return False
        self.process_job(job)
        return True

    def run_forever(self, stop_event: threading.Event | None = None) -> None:
        """Run dedicated worker loop with bounded concurrency (cleanup owned by main.py)."""
        stop = stop_event or threading.Event()
        db.init_db()
        rec = jobs.recover_interrupted_jobs()
        logger.info("Video worker started id=%s recovery=%s", self.worker_id, rec)

        concurrency = worker_concurrency()

        with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="video-worker") as pool:
            in_flight: list[Any] = []
            while not stop.is_set():
                in_flight = [f for f in in_flight if not f.done()]
                while len(in_flight) < concurrency and not stop.is_set():
                    claimed = jobs.claim_next_job(f"{self.worker_id}-{len(in_flight)}")
                    if claimed is None:
                        break
                    in_flight.append(pool.submit(self.process_job, claimed))

                stop.wait(timeout=self.poll_interval)


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    stop_event = threading.Event()

    def _handle_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    worker = VideoWorker()
    worker.run_forever(stop_event)


if __name__ == "__main__":
    main()
