"""Isolated Phase 3 tests for persistent video jobs, worker, temp storage, and API."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import db
import main
from video import jobs, storage
from video.pricing import estimate_cost
from video.providers.base import (
    CleanupReport,
    DownloadResult,
    ProviderJobResult,
    ProviderJobStatus,
    ProviderJobSubmission,
    VideoRateLimitError,
)
from video.providers.fal_provider import H3_T2V_MODEL
from video.worker import VideoWorker

FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64


class TestPhase3JobsAndStorage(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.orig_data_dir = db.DATA_DIR
        self.orig_db_path = db.DB_PATH
        self.orig_ready = set(db._ready)
        self.orig_temp_video = os.environ.get("TEMP_VIDEO_DIR")

        db.DATA_DIR = self.tmp_path / "data"
        db.DB_PATH = db.DATA_DIR / "phase3_test.db"
        db._ready.clear()
        os.environ["TEMP_VIDEO_DIR"] = str(self.tmp_path / "temp_videos")

        db.init_db()
        self.company_a = db.create_company(
            email="a@example.sa",
            password_hash="hash-a",
            company_name="Company A",
            what_they_do="Advisory",
            audience="CFOs",
            offer="Audit",
            proof="100 clients",
            voice="Clear",
            brand_colors="Navy, White",
            website="https://a.sa",
        )
        self.company_b = db.create_company(
            email="b@example.sa",
            password_hash="hash-b",
            company_name="Company B",
            what_they_do="Tax",
            audience="CEOs",
            offer="Tax",
            proof="50 clients",
            voice="Direct",
            brand_colors="Blue",
            website="https://b.sa",
        )
        self.vstorage = storage.LocalTempVideoStorage(self.tmp_path / "temp_videos")

    def tearDown(self) -> None:
        db.DATA_DIR = self.orig_data_dir
        db.DB_PATH = self.orig_db_path
        db._ready.clear()
        db._ready.update(self.orig_ready)
        if self.orig_temp_video is None:
            os.environ.pop("TEMP_VIDEO_DIR", None)
        else:
            os.environ["TEMP_VIDEO_DIR"] = self.orig_temp_video
        self._tmp.cleanup()

    def _make_mock_provider(self) -> MagicMock:
        provider = MagicMock()
        est = estimate_cost(H3_T2V_MODEL, resolution="480P", duration_seconds=5, max_spend_usd=1.0)
        provider.submit_text_to_video.return_value = ProviderJobSubmission(
            provider="fal",
            model=H3_T2V_MODEL,
            request_id="fal-req-123",
            status="queued",
            estimated_cost=est,
        )
        provider.get_job_status.return_value = ProviderJobStatus(
            provider="fal",
            model=H3_T2V_MODEL,
            request_id="fal-req-123",
            state="completed",
        )
        provider.get_job_result.return_value = ProviderJobResult(
            provider="fal",
            model=H3_T2V_MODEL,
            request_id="fal-req-123",
            video_url="https://fal.media/files/out.mp4",
            actual_cost_usd=0.125,
        )

        def _fake_dl(result, dest_path: Path):
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(FAKE_MP4)
            return DownloadResult(local_path=dest_path, size_bytes=len(FAKE_MP4), content_type="video/mp4")

        provider.download_result.side_effect = _fake_dl
        provider.cleanup_provider_media.return_value = CleanupReport(
            attempted_urls=("https://fal.media/files/out.mp4",),
            deleted_urls=("https://fal.media/files/out.mp4",),
        )
        return provider

    def test_migration_safety_preserves_existing_records(self) -> None:
        db.init_db()
        self.assertEqual(db.count_companies(), 2)
        self.assertEqual(db.get_company(self.company_a["id"])["company_name"], "Company A")

    def test_job_creation_and_idempotency(self) -> None:
        job1, est, created1 = jobs.create_video_job(
            company_id=self.company_a["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Riyadh financial district",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
            max_spend_usd=1.0,
            idempotency_key="idem-001",
        )
        self.assertTrue(created1)
        self.assertEqual(job1["status"], jobs.STATUS_QUEUED)
        self.assertEqual(job1["estimated_cost_usd"], est.estimated_total_usd)

        job2, _, created2 = jobs.create_video_job(
            company_id=self.company_a["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Riyadh financial district",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
            max_spend_usd=1.0,
            idempotency_key="idem-001",
        )
        self.assertFalse(created2)
        self.assertEqual(job1["id"], job2["id"])

    def test_atomic_job_claiming_concurrency(self) -> None:
        job, _, _ = jobs.create_video_job(
            company_id=self.company_a["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Atomic test",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        with ThreadPoolExecutor(max_workers=4) as pool:
            claims = list(pool.map(lambda i: jobs.claim_next_job(f"w-{i}"), range(4)))
        non_null = [c for c in claims if c is not None]
        self.assertEqual(len(non_null), 1)
        self.assertEqual(non_null[0]["id"], job["id"])
        self.assertEqual(non_null[0]["status"], jobs.STATUS_CLAIMED)

    def test_worker_processing_success(self) -> None:
        job, _, _ = jobs.create_video_job(
            company_id=self.company_a["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Worker success test",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        provider = self._make_mock_provider()
        worker = VideoWorker(provider=provider, video_storage=self.vstorage, sleep_fn=lambda _: None)
        ran = worker.run_once()
        self.assertTrue(ran)
        updated = jobs.get_job(job["id"])
        self.assertEqual(updated["status"], jobs.STATUS_COMPLETED)
        self.assertEqual(updated["provider_request_id"], "fal-req-123")
        self.assertEqual(updated["actual_cost_usd"], 0.125)
        assets = jobs.list_job_assets(job["id"], self.company_a["id"])
        self.assertEqual(len(assets), 1)
        self.assertIsNotNone(self.vstorage.resolve_existing(assets[0]["storage_key"]))

    def test_provider_retry_and_timeout_handling(self) -> None:
        job, _, _ = jobs.create_video_job(
            company_id=self.company_a["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Retry test",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
            max_attempts=2,
        )
        provider = self._make_mock_provider()
        provider.submit_text_to_video.side_effect = VideoRateLimitError("429 rate limit")
        worker = VideoWorker(provider=provider, video_storage=self.vstorage, sleep_fn=lambda _: None)
        worker.run_once()
        after_first = jobs.get_job(job["id"])
        self.assertEqual(after_first["status"], jobs.STATUS_QUEUED)
        self.assertEqual(after_first["attempt_count"], 1)
        self.assertIsNotNone(after_first["next_retry_at"])

        # Force next_retry_at to past and test timeout -> max_attempts reached -> FAILED
        with db.session() as conn:
            conn.execute("UPDATE video_jobs SET next_retry_at = '2020-01-01T00:00:00+00:00' WHERE id = ?", (job["id"],))
        provider.submit_text_to_video.side_effect = None
        provider.get_job_status.return_value = ProviderJobStatus(
            provider="fal", model=H3_T2V_MODEL, request_id="fal-req-123", state="generating"
        )
        timeout_worker = VideoWorker(
            provider=provider,
            video_storage=self.vstorage,
            job_timeout_seconds=-1.0,
            sleep_fn=lambda _: None,
        )
        timeout_worker.run_once()
        after_second = jobs.get_job(job["id"])
        self.assertEqual(after_second["status"], jobs.STATUS_FAILED)
        self.assertEqual(after_second["error_code"], "timeout")

    def test_restart_recovery_avoids_duplicate_submit(self) -> None:
        job1, _, _ = jobs.create_video_job(
            company_id=self.company_a["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Recover with request id",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        # Simulate crash while PROCESSING with provider_request_id already saved
        with db.session() as conn:
            conn.execute(
                """
                UPDATE video_jobs
                SET status = 'PROCESSING', provider_request_id = 'existing-req-999',
                    attempt_count = 1, updated_at = '2020-01-01T00:00:00+00:00'
                WHERE id = ?
                """,
                (job1["id"],),
            )
        rec = jobs.recover_interrupted_jobs(stale_after_seconds=60)
        self.assertEqual(rec["resumed_polling"], 1)

        provider = self._make_mock_provider()
        worker = VideoWorker(provider=provider, video_storage=self.vstorage, sleep_fn=lambda _: None)
        worker.run_once()
        provider.submit_text_to_video.assert_not_called()
        provider.get_job_status.assert_called_with(H3_T2V_MODEL, "existing-req-999")
        self.assertEqual(jobs.get_job(job1["id"])["status"], jobs.STATUS_COMPLETED)

    def test_cancellation_queued_and_active(self) -> None:
        q_job, _, _ = jobs.create_video_job(
            company_id=self.company_a["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Cancel queued",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        res = jobs.request_cancel(q_job["id"], self.company_a["id"])
        self.assertEqual(res["status"], jobs.STATUS_CANCELLED)

        a_job, _, _ = jobs.create_video_job(
            company_id=self.company_a["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Cancel active",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        claimed = jobs.claim_next_job("w-cancel")
        jobs.mark_submitting(a_job["id"])
        jobs.save_provider_submission(a_job["id"], provider_request_id="req-cancel-1")
        jobs.request_cancel(a_job["id"], self.company_a["id"])

        provider = self._make_mock_provider()
        provider.get_job_status.return_value = ProviderJobStatus(
            provider="fal",
            model=H3_T2V_MODEL,
            request_id="req-cancel-1",
            state="cancelled",
        )
        worker = VideoWorker(provider=provider, video_storage=self.vstorage, sleep_fn=lambda _: None)
        final_status = worker.process_job(jobs.get_job(a_job["id"]))
        self.assertEqual(final_status, jobs.STATUS_CANCELLED)
        provider.cancel_job.assert_called_once_with(H3_T2V_MODEL, "req-cancel-1")

    def test_download_integrity_failure(self) -> None:
        job, _, _ = jobs.create_video_job(
            company_id=self.company_a["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Corrupt download",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        provider = self._make_mock_provider()

        def _bad_dl(result, dest_path: Path):
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"not-a-valid-mp4")
            return DownloadResult(local_path=dest_path, size_bytes=15, content_type="video/mp4")

        provider.download_result.side_effect = _bad_dl
        worker = VideoWorker(provider=provider, video_storage=self.vstorage, sleep_fn=lambda _: None)
        worker.run_once()
        self.assertEqual(jobs.get_job(job["id"])["status"], jobs.STATUS_FAILED)
        self.assertEqual(jobs.list_job_assets(job["id"], self.company_a["id"]), [])

    def test_storage_expiration_active_protection_and_orphan_cleanup(self) -> None:
        # Completed expired job -> should be deleted & marked EXPIRED
        exp_job, _, _ = jobs.create_video_job(
            company_id=self.company_a["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Expired job",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        key1, path1 = self.vstorage.asset_path(exp_job["id"], "output.mp4")
        self.vstorage.put_bytes(key1, FAKE_MP4)
        jobs.create_video_asset(
            job_id=exp_job["id"],
            company_id=self.company_a["id"],
            asset_type="video",
            storage_key=key1,
            content_type="video/mp4",
            size_bytes=len(FAKE_MP4),
            sha256="abc",
            expires_at="2020-01-01T00:00:00+00:00",
        )
        jobs.mark_completed(exp_job["id"])
        with db.session() as conn:
            conn.execute(
                "UPDATE video_jobs SET expires_at = '2020-01-01T00:00:00+00:00' WHERE id = ?",
                (exp_job["id"],),
            )

        # Active PROCESSING job -> must NEVER be deleted even with old expires_at
        act_job, _, _ = jobs.create_video_job(
            company_id=self.company_a["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Active job",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        with db.session() as conn:
            conn.execute(
                "UPDATE video_jobs SET status = 'PROCESSING', expires_at = '2020-01-01T00:00:00+00:00' WHERE id = ?",
                (act_job["id"],),
            )
        key2, _ = self.vstorage.asset_path(act_job["id"], "partial.mp4")
        self.vstorage.put_bytes(key2, FAKE_MP4)
        jobs.create_video_asset(
            job_id=act_job["id"],
            company_id=self.company_a["id"],
            asset_type="video",
            storage_key=key2,
            content_type="video/mp4",
            size_bytes=len(FAKE_MP4),
            sha256="def",
            expires_at="2020-01-01T00:00:00+00:00",
        )

        # Orphan directory -> old mtime -> swept
        orphan_dir = self.vstorage.job_dir(99999)
        orphan_file = orphan_dir / "orphan.mp4"
        orphan_file.write_bytes(b"orphan")
        old_ts = 1577836800  # 2020-01-01
        os.utime(orphan_dir, (old_ts, old_ts))

        stats = storage.run_video_cleanup_once(self.vstorage)
        self.assertEqual(stats["deleted_assets"], 1)
        self.assertEqual(stats["expired_jobs_marked"], 1)
        self.assertEqual(stats["orphans_removed"], 1)
        self.assertIsNone(self.vstorage.resolve_existing(key1))
        self.assertIsNotNone(self.vstorage.resolve_existing(key2))
        self.assertFalse(orphan_dir.exists())

    def test_api_ownership_auth_and_media(self) -> None:
        with TestClient(main.app) as client:
            # Unauthenticated -> 401
            r_unauth = client.post(
                "/api/video/jobs",
                json={
                    "model": H3_T2V_MODEL,
                    "generation_mode": "text_to_video",
                    "prompt": "Unauth",
                    "cost_approved": True,
                },
            )
            self.assertEqual(r_unauth.status_code, 401)

            # Register / log in as Company C
            client.post(
                "/register",
                data={
                    "email": "c@example.sa",
                    "password": "Password123!",
                    "company_name": "Company C",
                    "what_they_do": "Advisory",
                    "audience": "CFOs",
                    "offer": "Audit",
                    "proof": "100 clients",
                    "voice": "Clear",
                    "brand_colors": "Navy",
                },
            )
            r_create = client.post(
                "/api/video/jobs",
                json={
                    "model": H3_T2V_MODEL,
                    "generation_mode": "text_to_video",
                    "prompt": "Riyadh skyline",
                    "duration": 5,
                    "resolution": "480P",
                    "aspect_ratio": "16:9",
                    "cost_approved": True,
                },
            )
            self.assertEqual(r_create.status_code, 201)
            job_id = r_create.json()["job"]["id"]

            # Process with mocked worker
            provider = self._make_mock_provider()
            VideoWorker(provider=provider, video_storage=self.vstorage, sleep_fn=lambda _: None).run_once()

            r_detail = client.get(f"/api/video/jobs/{job_id}")
            self.assertEqual(r_detail.status_code, 200)
            self.assertEqual(r_detail.json()["job"]["status"], "COMPLETED")
            r_media = client.get(f"/api/video/jobs/{job_id}/media")
            self.assertEqual(r_media.status_code, 200)
            self.assertEqual(r_media.content, FAKE_MP4)

            # Switch to Company B -> must receive 404 on Company C's job
            client.post("/logout")
            client.post(
                "/register",
                data={
                    "email": "d@example.sa",
                    "password": "Password123!",
                    "company_name": "Company D",
                    "what_they_do": "Audit",
                    "audience": "CEOs",
                    "offer": "Tax",
                    "proof": "50 clients",
                    "voice": "Direct",
                    "brand_colors": "White",
                },
            )
            self.assertEqual(client.get(f"/api/video/jobs/{job_id}").status_code, 404)
            self.assertEqual(client.get(f"/api/video/jobs/{job_id}/status").status_code, 404)
            self.assertEqual(client.post(f"/api/video/jobs/{job_id}/cancel").status_code, 404)
            self.assertEqual(client.get(f"/api/video/jobs/{job_id}/media").status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
