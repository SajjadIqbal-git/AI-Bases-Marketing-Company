"""Isolated Phase 2 unit tests for video pricing and fal.ai provider adapter (mocked)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from video.pricing import (
    PricingError,
    SpendApprovalError,
    SpendLimitExceededError,
    estimate_cost,
    validate_spend_limit,
)
from video.providers.base import (
    ImageToVideoRequest,
    TextToVideoRequest,
    VideoAuthError,
    VideoRateLimitError,
    VideoTimeoutError,
    VideoValidationError,
)
from video.providers.fal_provider import (
    H3_I2V_MODEL,
    H3_T2V_MODEL,
    HAILUO02_I2V_MODEL,
    FalVideoProvider,
)


class Queued:
    def __init__(self, position: int = 2) -> None:
        self.position = position


class InProgress:
    def __init__(self, logs: list[dict[str, str]] | None = None) -> None:
        self.logs = logs or [{"message": "rendering frame 10"}]


class Completed:
    def __init__(self) -> None:
        self.logs = [{"message": "done"}]


class TestPricing(unittest.TestCase):
    def test_estimated_pricing_all_models(self) -> None:
        # H3 Max Turbo includes +0.7s conservative duration buffer (5.7s * $0.025 = $0.1425)
        e1 = estimate_cost(H3_T2V_MODEL, resolution="480P", duration_seconds=5, max_spend_usd=1.0)
        self.assertEqual(e1.billable_duration_upper_bound_seconds, 5.7)
        self.assertEqual(e1.estimated_total_usd, 0.1425)
        self.assertFalse(e1.is_verified_live_price)
        self.assertEqual(e1.pricing_source, "estimated_conservative_upper_bound")
        self.assertTrue(e1.within_spend_limit)
        self.assertIsNone(e1.actual_cost_usd)

        # H3 I2V 10s + 0.7s buffer = 10.7s * $0.04 = $0.428
        e2 = estimate_cost(H3_I2V_MODEL, resolution="768P", duration_seconds=10, max_spend_usd=1.0)
        self.assertEqual(e2.estimated_total_usd, 0.428)

        # Hailuo 02 uses conservative upper-bound rate: 512P -> $0.022/s * 6s = $0.132
        e3 = estimate_cost(HAILUO02_I2V_MODEL, resolution="512p", duration_seconds=6, max_spend_usd=1.0)
        self.assertEqual(e3.rate_per_second_usd, 0.022)
        self.assertEqual(e3.estimated_total_usd, 0.132)

        # Hailuo 02 768P -> $0.058/s * 6s = $0.348
        e4 = estimate_cost(HAILUO02_I2V_MODEL, resolution="768p", duration_seconds=6, max_spend_usd=1.0)
        self.assertEqual(e4.rate_per_second_usd, 0.058)
        self.assertEqual(e4.estimated_total_usd, 0.348)

    def test_verified_live_pricing_distinction(self) -> None:
        est = estimate_cost(
            H3_T2V_MODEL,
            resolution="768P",
            duration_seconds=5,
            verified_rate_per_second_usd=0.05,
        )
        self.assertTrue(est.is_verified_live_price)
        self.assertEqual(est.pricing_source, "verified_live")
        self.assertEqual(est.estimated_total_usd, 0.25)

    def test_spend_limit_and_approval_enforcement(self) -> None:
        est_ok = estimate_cost(H3_T2V_MODEL, resolution="480P", duration_seconds=5, max_spend_usd=0.50)
        with self.assertRaises(SpendApprovalError):
            validate_spend_limit(est_ok, approved=False)
        validate_spend_limit(est_ok, approved=True)

        est_over = estimate_cost(H3_T2V_MODEL, resolution="1080P", duration_seconds=15, max_spend_usd=0.50)
        self.assertFalse(est_over.within_spend_limit)
        with self.assertRaises(SpendLimitExceededError):
            validate_spend_limit(est_over, approved=True)

    def test_invalid_pricing_inputs(self) -> None:
        with self.assertRaises(PricingError):
            estimate_cost("unknown/model", duration_seconds=5)
        with self.assertRaises(PricingError):
            estimate_cost(H3_T2V_MODEL, resolution="4K", duration_seconds=5)


class TestFalProvider(unittest.TestCase):
    def setUp(self) -> None:
        self.sdk = MagicMock()
        self.provider = FalVideoProvider(api_key="test-fal-key", client_module=self.sdk)

    def test_request_builders_per_endpoint(self) -> None:
        t2v = self.provider.build_h3_t2v_payload(
            TextToVideoRequest(
                model=H3_T2V_MODEL,
                prompt="Riyadh skyline at dawn",
                duration=8,
                resolution="768p",
                aspect_ratio="9:16",
                prompt_enhance=True,
                seed=42,
            )
        )
        self.assertEqual(t2v["resolution"], "768P")
        self.assertEqual(t2v["duration"], 8)
        self.assertEqual(t2v["aspect_ratio"], "9:16")
        self.assertEqual(t2v["prompt_expansion_mode"], "enabled")
        self.assertEqual(t2v["seed"], 42)

        h3_i2v = self.provider.build_h3_i2v_payload(
            ImageToVideoRequest(
                model=H3_I2V_MODEL,
                prompt="Subtle camera push-in",
                duration=6,
                resolution="480p",
                end_image_url="https://cdn.example/end.png",
            ),
            image_url="https://cdn.example/start.png",
        )
        self.assertNotIn("aspect_ratio", h3_i2v)
        self.assertEqual(h3_i2v["image_url"], "https://cdn.example/start.png")
        self.assertEqual(h3_i2v["end_image_url"], "https://cdn.example/end.png")

        hailuo = self.provider.build_hailuo02_i2v_payload(
            ImageToVideoRequest(
                model=HAILUO02_I2V_MODEL,
                prompt="Gentle executive motion",
                duration=10,
                resolution="512p",
                prompt_enhance=False,
                end_image_url="https://cdn.example/end.png",
            ),
            image_url="https://cdn.example/start.png",
        )
        self.assertEqual(hailuo["duration"], "10")
        self.assertEqual(hailuo["resolution"], "512P")
        self.assertFalse(hailuo["prompt_optimizer"])
        self.assertEqual(hailuo["end_image_url"], "https://cdn.example/end.png")
        self.assertNotIn("max_cost_usd", hailuo)

    def test_input_validation(self) -> None:
        with self.assertRaises(VideoValidationError):
            self.provider.build_h3_t2v_payload(TextToVideoRequest(model=H3_T2V_MODEL, prompt="   "))
        with self.assertRaises(VideoValidationError):
            self.provider.build_h3_t2v_payload(
                TextToVideoRequest(model=H3_T2V_MODEL, prompt="ok", duration=3)
            )
        with self.assertRaises(VideoValidationError):
            self.provider.build_h3_t2v_payload(
                TextToVideoRequest(model=H3_T2V_MODEL, prompt="ok", aspect_ratio="5:4")
            )
        with self.assertRaises(VideoValidationError):
            self.provider.submit_image_to_video(
                ImageToVideoRequest(model=HAILUO02_I2V_MODEL, prompt="ok", approved=True)
            )
        with self.assertRaises(VideoValidationError):
            self.provider.submit_image_to_video(
                ImageToVideoRequest(
                    model=HAILUO02_I2V_MODEL,
                    prompt="ok",
                    image_bytes=b"abc",
                    image_content_type="application/pdf",
                    approved=True,
                )
            )

    def test_queue_submission_and_lifecycle_header(self) -> None:
        self.sdk.submit.return_value = SimpleNamespace(request_id="req-t2v-1")
        sub = self.provider.submit_text_to_video(
            TextToVideoRequest(
                model=H3_T2V_MODEL,
                prompt="Modern Saudi boardroom",
                duration=5,
                resolution="480P",
                approved=True,
                max_spend_usd=0.50,
            )
        )
        self.assertEqual(sub.request_id, "req-t2v-1")
        self.assertEqual(sub.status, "queued")
        _, kwargs = self.sdk.submit.call_args
        hdrs = kwargs["headers"]
        pref = json.loads(hdrs["X-Fal-Object-Lifecycle-Preference"])
        self.assertGreaterEqual(pref["expiration_duration_seconds"], 300)

    def test_i2v_requires_approval_before_upload(self) -> None:
        with self.assertRaises(SpendApprovalError):
            self.provider.submit_image_to_video(
                ImageToVideoRequest(
                    model=HAILUO02_I2V_MODEL,
                    prompt="Pan across desk",
                    image_bytes=b"pngbytes",
                    approved=False,
                )
            )
        self.sdk.upload.assert_not_called()
        self.sdk.submit.assert_not_called()

        self.sdk.upload.return_value = "https://fal.media/files/start.png"
        self.sdk.submit.return_value = SimpleNamespace(request_id="req-i2v-1")
        sub = self.provider.submit_image_to_video(
            ImageToVideoRequest(
                model=HAILUO02_I2V_MODEL,
                prompt="Pan across desk",
                image_bytes=b"pngbytes",
                duration=6,
                resolution="512p",
                approved=True,
                max_spend_usd=0.50,
            )
        )
        self.assertEqual(sub.request_id, "req-i2v-1")
        self.assertEqual(sub.uploaded_input_urls, ("https://fal.media/files/start.png",))

    def test_status_result_and_cancel(self) -> None:
        self.sdk.status.return_value = Queued(position=3)
        st1 = self.provider.get_job_status(H3_T2V_MODEL, "req-1")
        self.assertEqual(st1.state, "queued")
        self.assertEqual(st1.queue_position, 3)

        self.sdk.status.return_value = InProgress()
        st2 = self.provider.get_job_status(H3_T2V_MODEL, "req-1")
        self.assertEqual(st2.state, "generating")

        self.sdk.status.return_value = Completed()
        st3 = self.provider.get_job_status(H3_T2V_MODEL, "req-1")
        self.assertEqual(st3.state, "completed")

        self.sdk.result.return_value = {
            "video": {
                "url": "https://fal.media/files/out.mp4",
                "content_type": "video/mp4",
                "width": 1280,
                "height": 720,
                "duration": 5.2,
                "file_size": 102400,
            }
        }
        res = self.provider.get_job_result(H3_T2V_MODEL, "req-1")
        self.assertEqual(res.video_url, "https://fal.media/files/out.mp4")
        self.assertEqual(res.width, 1280)

        self.assertTrue(self.provider.cancel_job(H3_T2V_MODEL, "req-1"))
        self.sdk.cancel.assert_called_once_with(H3_T2V_MODEL, "req-1")

    def test_errors_and_timeouts(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            no_key = FalVideoProvider(api_key="", client_module=self.sdk)
            with self.assertRaises(VideoAuthError):
                no_key.get_job_status(H3_T2V_MODEL, "req-1")

        self.sdk.status.side_effect = TimeoutError("socket timed out")
        with self.assertRaises(VideoTimeoutError):
            self.provider.get_job_status(H3_T2V_MODEL, "req-1")

        req = httpx.Request("GET", "https://queue.fal.run/test")
        resp_429 = httpx.Response(429, request=req, text="rate limited")
        self.sdk.status.side_effect = httpx.HTTPStatusError("429", request=req, response=resp_429)
        with self.assertRaises(VideoRateLimitError):
            self.provider.get_job_status(H3_T2V_MODEL, "req-1")

    def test_download_result_and_cdn_cleanup_reporting(self) -> None:
        self.sdk.result.return_value = {"video": {"url": "https://fal.media/files/out.mp4"}}
        res = self.provider.get_job_result(H3_T2V_MODEL, "req-1")

        class FakeStreamResp:
            def __init__(self) -> None:
                self.headers = {"content-type": "video/mp4"}

            def raise_for_status(self) -> None:
                return None

            def iter_bytes(self, chunk_size: int = 65536):
                yield b"fake-mp4-data"

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "clip.mp4"
            with patch("video.providers.fal_provider.httpx.stream", return_value=FakeStreamResp()):
                dl = self.provider.download_result(res, dest)
            self.assertTrue(dl.local_path.is_file())
            self.assertEqual(dl.size_bytes, 13)

        # Partial deletion failure must not claim full deletion
        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.post.side_effect = [
            MagicMock(status_code=200, text="ok"),
            MagicMock(status_code=500, text="server error"),
            MagicMock(status_code=500, text="server error"),
            MagicMock(status_code=500, text="server error"),
        ]
        with patch("video.providers.fal_provider.httpx.Client", return_value=fake_client):
            report = self.provider.cleanup_provider_media(
                ["https://fal.media/a.png", "https://fal.media/b.mp4"],
                max_retries=2,
            )
        self.assertEqual(report.deleted_urls, ("https://fal.media/a.png",))
        self.assertIn("https://fal.media/b.mp4", report.failed_urls)
        self.assertFalse(report.all_deleted)


if __name__ == "__main__":
    unittest.main(verbosity=2)
