"""Phase 3 hardening tests: cleanup concurrency, cancellation edge cases, recovery, and two-process Windows compatibility."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import db
from video import jobs, storage
from video.providers.base import ProviderJobStatus, VideoProviderError, VideoTimeoutError
from video.providers.fal_provider import H3_T2V_MODEL
from video.worker import VideoWorker

FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 32


class TestPhase3Hardening(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.orig_data_dir = db.DATA_DIR
        self.orig_db_path = db.DB_PATH
        self.orig_ready = set(db._ready)
        self.orig_temp_video = os.environ.get("TEMP_VIDEO_DIR")

        db.DATA_DIR = self.tmp_path / "data"
        db.DB_PATH = db.DATA_DIR / "hardening.db"
        db._ready.clear()
        os.environ["TEMP_VIDEO_DIR"] = str(self.tmp_path / "temp_videos")

        db.init_db()
        self.company = db.create_company(
            email="hardening@example.sa",
            password_hash="h",
            company_name="Hardening Co",
            what_they_do="Audit",
            audience="CFOs",
            offer="Audit",
            proof="100",
            voice="Clear",
            brand_colors="Navy",
            website="https://h.sa",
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

    def test_cleanup_concurrency_is_serialized_and_safe(self) -> None:
        exp_job, _, _ = jobs.create_video_job(
            company_id=self.company["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Concurrent cleanup expired",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        key_exp, _ = self.vstorage.asset_path(exp_job["id"], "output.mp4")
        self.vstorage.put_bytes(key_exp, FAKE_MP4)
        jobs.create_video_asset(
            job_id=exp_job["id"],
            company_id=self.company["id"],
            asset_type="video",
            storage_key=key_exp,
            content_type="video/mp4",
            size_bytes=len(FAKE_MP4),
            sha256="abc",
            expires_at="2020-01-01T00:00:00+00:00",
        )
        jobs.mark_completed(exp_job["id"])
        with db.session() as conn:
            conn.execute("UPDATE video_jobs SET expires_at = '2020-01-01T00:00:00+00:00' WHERE id = ?", (exp_job["id"],))

        act_job, _, _ = jobs.create_video_job(
            company_id=self.company["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Active downloading job",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        with db.session() as conn:
            conn.execute("UPDATE video_jobs SET status = 'DOWNLOADING', expires_at = '2020-01-01T00:00:00+00:00' WHERE id = ?", (act_job["id"],))
        key_act, _ = self.vstorage.asset_path(act_job["id"], "output.mp4.tmp")
        self.vstorage.put_bytes(key_act, FAKE_MP4)

        with ThreadPoolExecutor(max_workers=4) as pool:
            stats_list = list(pool.map(lambda _: storage.run_video_cleanup_once(self.vstorage), range(4)))

        total_deleted = sum(s["deleted_assets"] for s in stats_list)
        self.assertEqual(total_deleted, 1)
        self.assertIsNone(self.vstorage.resolve_existing(key_exp))
        self.assertIsNotNone(self.vstorage.resolve_existing(key_act))

    def test_cancellation_timeout_and_completed_protection(self) -> None:
        # 1. Completed job cannot be cancelled
        done_job, _, _ = jobs.create_video_job(
            company_id=self.company["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Already done",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        jobs.mark_completed(done_job["id"])
        after_req = jobs.request_cancel(done_job["id"], self.company["id"])
        self.assertEqual(after_req["status"], jobs.STATUS_COMPLETED)
        self.assertFalse(jobs.mark_cancelled(done_job["id"]))
        self.assertEqual(jobs.get_job(done_job["id"])["status"], jobs.STATUS_COMPLETED)

        # 2. Provider cancel timeout during CANCEL_REQUESTED must NOT mark CANCELLED
        # and must NOT delete provider-side uploaded files.
        t_job, _, _ = jobs.create_video_job(
            company_id=self.company["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Cancel timeout",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        jobs.claim_next_job("w-1")
        jobs.mark_submitting(t_job["id"])
        jobs.save_provider_submission(
            t_job["id"],
            provider_request_id="req-timeout-1",
            uploaded_urls=["https://fal.media/input.png"],
        )
        # Repeated cancel requests stay idempotently CANCEL_REQUESTED
        r1 = jobs.request_cancel(t_job["id"], self.company["id"])
        r2 = jobs.request_cancel(t_job["id"], self.company["id"])
        self.assertEqual(r1["status"], jobs.STATUS_CANCEL_REQUESTED)
        self.assertEqual(r2["status"], jobs.STATUS_CANCEL_REQUESTED)

        provider = MagicMock()
        provider.cancel_job.side_effect = VideoTimeoutError("cancel timed out")
        provider.get_job_status.return_value = ProviderJobStatus(
            provider="fal", model=H3_T2V_MODEL, request_id="req-timeout-1", state="generating"
        )
        worker = VideoWorker(
            provider=provider,
            video_storage=self.vstorage,
            job_timeout_seconds=0.05,
            poll_interval_seconds=0.01,
            sleep_fn=lambda _: None,
        )
        final_status = worker.process_job(jobs.get_job(t_job["id"]))
        self.assertEqual(final_status, jobs.STATUS_CANCEL_REQUESTED)
        self.assertEqual(jobs.get_job(t_job["id"])["status"], jobs.STATUS_CANCEL_REQUESTED)
        provider.cleanup_provider_media.assert_not_called()

    def test_cancellation_error_pending_status_and_recovery(self) -> None:
        # A. Provider cancel error + status retrieval failure -> remains CANCEL_REQUESTED, no cleanup
        e_job, _, _ = jobs.create_video_job(
            company_id=self.company["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Cancel error",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        jobs.claim_next_job("w-err")
        jobs.mark_submitting(e_job["id"])
        jobs.save_provider_submission(
            e_job["id"],
            provider_request_id="req-err-1",
            uploaded_urls=["https://fal.media/in-err.png"],
        )
        jobs.request_cancel(e_job["id"], self.company["id"])

        provider = MagicMock()
        provider.cancel_job.side_effect = VideoProviderError("502 bad gateway", retryable=True)
        provider.get_job_status.side_effect = VideoProviderError("status unreachable", retryable=True)
        worker = VideoWorker(
            provider=provider,
            video_storage=self.vstorage,
            job_timeout_seconds=0.02,
            poll_interval_seconds=0.01,
            sleep_fn=lambda _: None,
        )
        st = worker.process_job(jobs.get_job(e_job["id"]))
        self.assertEqual(st, jobs.STATUS_CANCEL_REQUESTED)
        self.assertEqual(jobs.get_job(e_job["id"])["error_code"], "cancel_unconfirmed")
        provider.cleanup_provider_media.assert_not_called()

        # B. Cancel accepted, provider reports generating first then cancelled -> confirmed CANCELLED + cleanup
        p_job, _, _ = jobs.create_video_job(
            company_id=self.company["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Cancel then confirm",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        jobs.claim_next_job("w-ok")
        jobs.mark_submitting(p_job["id"])
        jobs.save_provider_submission(
            p_job["id"],
            provider_request_id="req-ok-1",
            uploaded_urls=["https://fal.media/in-ok.png"],
        )
        jobs.request_cancel(p_job["id"], self.company["id"])

        provider2 = MagicMock()
        provider2.cancel_job.return_value = True
        provider2.get_job_status.side_effect = [
            ProviderJobStatus(provider="fal", model=H3_T2V_MODEL, request_id="req-ok-1", state="generating"),
            ProviderJobStatus(provider="fal", model=H3_T2V_MODEL, request_id="req-ok-1", state="cancelled"),
        ]
        worker2 = VideoWorker(
            provider=provider2,
            video_storage=self.vstorage,
            job_timeout_seconds=5.0,
            poll_interval_seconds=0.0,
            sleep_fn=lambda _: None,
        )
        st2 = worker2.process_job(jobs.get_job(p_job["id"]))
        self.assertEqual(st2, jobs.STATUS_CANCELLED)
        provider2.cancel_job.assert_called_once_with(H3_T2V_MODEL, "req-ok-1")
        provider2.cleanup_provider_media.assert_called_once_with(["https://fal.media/in-ok.png"])

        # C. Recovery of stale CANCEL_REQUESTED job must NOT resubmit paid generation
        with db.session() as conn:
            conn.execute(
                "UPDATE video_jobs SET status = 'CANCEL_REQUESTED', worker_id = 'dead-w', updated_at = '2020-01-01T00:00:00+00:00' WHERE id = ?",
                (e_job["id"],),
            )
        rec = jobs.recover_interrupted_jobs(stale_after_seconds=60)
        self.assertEqual(rec["cancel_reconcile"], 1)
        provider3 = MagicMock()
        provider3.cancel_job.return_value = True
        provider3.get_job_status.return_value = ProviderJobStatus(
            provider="fal", model=H3_T2V_MODEL, request_id="req-err-1", state="cancelled"
        )
        ran = VideoWorker(provider=provider3, video_storage=self.vstorage, sleep_fn=lambda _: None).run_once()
        self.assertTrue(ran)
        provider3.submit_text_to_video.assert_not_called()
        self.assertEqual(jobs.get_job(e_job["id"])["status"], jobs.STATUS_CANCELLED)

    def test_uncertain_submission_recovery_does_not_resubmit(self) -> None:
        # Job A: crashed in CLAIMED before external submit -> safe to re-queue
        j_claimed, _, _ = jobs.create_video_job(
            company_id=self.company["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Crashed in claimed",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        # Job B: crashed in SUBMITTING with no provider_request_id -> uncertain, MUST NOT resubmit
        j_submitting, _, _ = jobs.create_video_job(
            company_id=self.company["id"],
            provider="fal",
            model=H3_T2V_MODEL,
            generation_mode="text_to_video",
            prompt="Crashed in submitting",
            settings={"duration": 5, "resolution": "480P", "aspect_ratio": "16:9"},
            duration_seconds=5,
            resolution="480P",
            cost_approved=True,
        )
        with db.session() as conn:
            conn.execute(
                "UPDATE video_jobs SET status = 'CLAIMED', updated_at = '2020-01-01T00:00:00+00:00' WHERE id = ?",
                (j_claimed["id"],),
            )
            conn.execute(
                "UPDATE video_jobs SET status = 'SUBMITTING', attempt_count = 1, updated_at = '2020-01-01T00:00:00+00:00' WHERE id = ?",
                (j_submitting["id"],),
            )

        rec = jobs.recover_interrupted_jobs(stale_after_seconds=60)
        self.assertEqual(rec["requeued"], 1)
        self.assertEqual(rec["manual_review"], 1)
        self.assertEqual(jobs.get_job(j_claimed["id"])["status"], jobs.STATUS_QUEUED)
        sub_after = jobs.get_job(j_submitting["id"])
        self.assertEqual(sub_after["status"], jobs.STATUS_FAILED)
        self.assertEqual(sub_after["error_code"], "submission_uncertain_manual_review")

    def test_windows_separate_worker_process_wal_and_shutdown(self) -> None:
        # Verify WAL & busy_timeout on local NTFS and that a separate Python worker process
        # shares the exact same DB_PATH and TEMP_VIDEO_DIR and exits cleanly.
        conn = db.connect()
        try:
            jm = conn.execute("PRAGMA journal_mode").fetchone()[0]
            bt = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(str(jm).lower(), "wal")
        self.assertEqual(int(bt), 30000)

        script = (
            "import threading, db, video.storage as s; "
            f"db.DATA_DIR = __import__('pathlib').Path(r'{db.DATA_DIR}'); "
            f"db.DB_PATH = __import__('pathlib').Path(r'{db.DB_PATH}'); "
            "db._ready.clear(); "
            "from video.worker import VideoWorker; "
            "stop = threading.Event(); "
            "t = threading.Thread(target=VideoWorker().run_forever, args=(stop,)); "
            "t.start(); "
            "stop.set(); "
            "t.join(timeout=5); "
            "assert not t.is_alive(); "
            "print(str(db.DB_PATH.resolve()), str(s.get_video_storage().base_dir.resolve()))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            env={**os.environ, "TEMP_VIDEO_DIR": str(self.vstorage.base_dir)},
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        out = proc.stdout.strip()
        self.assertIn(str(db.DB_PATH.resolve()), out)
        self.assertIn(str(self.vstorage.base_dir.resolve()), out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
