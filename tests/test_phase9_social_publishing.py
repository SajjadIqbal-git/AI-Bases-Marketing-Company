"""Isolated Phase 9 tests for multi-platform social video publishing."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import db
import main
from video import jobs, storage
from video.composer import ProbeResult
from video.providers.fal_provider import H3_T2V_MODEL
from video.social.base import SocialAuthError, SocialPublishRequest, SocialPublishingError
from video.social.compatibility import validate_video_for_platform
from video.social.crypto import decrypt_token, encrypt_token
from video.social.publishers import (
    FacebookPageVideoPublisher,
    InstagramReelsPublisher,
    LinkedInVideoPublisher,
    SnapchatManualPublisher,
    TikTokVideoPublisher,
    TwitterXVideoPublisher,
)
from video.social.service import (
    list_company_platforms,
    publish_video_to_platforms,
    save_social_connection,
)

FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 128


class TestPhase9SocialPublishing(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.orig_data_dir = db.DATA_DIR
        self.orig_db_path = db.DB_PATH
        self.orig_ready = set(db._ready)
        self.orig_temp_video = os.environ.get("TEMP_VIDEO_DIR")

        db.DATA_DIR = self.tmp_path / "data"
        db.DB_PATH = db.DATA_DIR / "phase9_test.db"
        db._ready.clear()
        os.environ["TEMP_VIDEO_DIR"] = str(self.tmp_path / "temp_videos")
        db.init_db()

        self.video_file = self.tmp_path / "composed.mp4"
        self.video_file.write_bytes(FAKE_MP4)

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

    def test_token_encryption_and_tamper_detection(self) -> None:
        enc = encrypt_token("super-secret-oauth-token")
        self.assertTrue(enc.startswith("v2:"))
        self.assertNotIn("super-secret-oauth-token", enc)
        self.assertEqual(decrypt_token(enc), "super-secret-oauth-token")
        with self.assertRaises(ValueError):
            decrypt_token(enc[:-4] + "AAAA")

    def test_video_compatibility_validation(self) -> None:
        probe_ok = ProbeResult(
            duration_seconds=10.0,
            width=1080,
            height=1920,
            fps=25.0,
            video_codec="h264",
            audio_codec="aac",
            has_audio=True,
            size_bytes=5 * 1024 * 1024,
        )
        self.assertTrue(validate_video_for_platform("tiktok", probe_ok).compatible)
        self.assertFalse(validate_video_for_platform("instagram_reels", probe_ok, has_public_url=False).compatible)
        self.assertTrue(validate_video_for_platform("instagram_reels", probe_ok, has_public_url=True).compatible)

        too_long = ProbeResult(
            duration_seconds=200.0,
            width=1280,
            height=720,
            fps=25.0,
            video_codec="h264",
            audio_codec="aac",
            has_audio=True,
            size_bytes=5 * 1024 * 1024,
        )
        self.assertFalse(validate_video_for_platform("twitter_x", too_long).compatible)

    def test_platform_publishers_mocked(self) -> None:
        # 1. LinkedIn Organization
        li_client = MagicMock()
        li_client.__enter__.return_value = li_client
        li_client.post.side_effect = [
            MagicMock(
                status_code=200,
                json=lambda: {
                    "value": {
                        "video": "urn:li:video:v1",
                        "uploadToken": "utok",
                        "uploadInstructions": [{"uploadUrl": "https://up.li/1", "firstByte": 0, "lastByte": len(FAKE_MP4) - 1}],
                    }
                },
            ),
            MagicMock(status_code=200, json=lambda: {}),
            MagicMock(status_code=201, headers={"x-restli-id": "urn:li:share:org1"}, json=lambda: {}),
        ]
        li_client.put.return_value = MagicMock(status_code=200, headers={"ETag": '"etag1"'})
        li_client.get.return_value = MagicMock(status_code=200, json=lambda: {"status": "AVAILABLE"})
        with patch("video.social.publishers.httpx.Client", return_value=li_client):
            res_li = LinkedInVideoPublisher("linkedin_organization", sleep_fn=lambda _: None).publish_video(
                SocialPublishRequest(
                    platform="linkedin_organization",
                    account_id="5515715",
                    access_token="tok",
                    video_path=self.video_file,
                    caption="Hello LinkedIn Org",
                )
            )
        self.assertEqual(res_li.status, "PUBLISHED")
        self.assertEqual(res_li.platform_post_id, "urn:li:share:org1")

        # 2. Facebook Page
        fb_client = MagicMock()
        fb_client.__enter__.return_value = fb_client
        fb_client.post.side_effect = [
            MagicMock(status_code=200, json=lambda: {"video_id": "fb-vid-1", "upload_url": "https://rupload.facebook.com/1"}),
            MagicMock(status_code=200, json=lambda: {"success": True}),
            MagicMock(status_code=200, json=lambda: {"success": True}),
        ]
        with patch("video.social.publishers.httpx.Client", return_value=fb_client):
            res_fb = FacebookPageVideoPublisher().publish_video(
                SocialPublishRequest("facebook_page", "page1", "tok", self.video_file, "FB Reel")
            )
        self.assertEqual(res_fb.platform_post_id, "fb-vid-1")

        # 3. Instagram Reels
        ig_client = MagicMock()
        ig_client.__enter__.return_value = ig_client
        ig_client.post.side_effect = [
            MagicMock(status_code=200, json=lambda: {"id": "cont-1"}),
            MagicMock(status_code=200, json=lambda: {"id": "ig-media-1"}),
        ]
        ig_client.get.return_value = MagicMock(status_code=200, json=lambda: {"status_code": "FINISHED"})
        with patch("video.social.publishers.httpx.Client", return_value=ig_client):
            res_ig = InstagramReelsPublisher(sleep_fn=lambda _: None).publish_video(
                SocialPublishRequest(
                    "instagram_reels",
                    "ig1",
                    "tok",
                    self.video_file,
                    "IG Reel",
                    public_video_url="https://cdn.example.com/v.mp4",
                )
            )
        self.assertEqual(res_ig.platform_post_id, "ig-media-1")

        # 4. TikTok
        tt_client = MagicMock()
        tt_client.__enter__.return_value = tt_client
        tt_client.post.side_effect = [
            MagicMock(status_code=200, json=lambda: {"data": {"privacy_level_options": ["SELF_ONLY"]}}),
            MagicMock(status_code=200, json=lambda: {"data": {"publish_id": "tt-1", "upload_url": "https://up.tt/1"}}),
            MagicMock(status_code=200, json=lambda: {"data": {"status": "PUBLISH_COMPLETE"}}),
        ]
        tt_client.put.return_value = MagicMock(status_code=201)
        with patch("video.social.publishers.httpx.Client", return_value=tt_client):
            res_tt = TikTokVideoPublisher(sleep_fn=lambda _: None).publish_video(
                SocialPublishRequest("tiktok", "tt-user", "tok", self.video_file, "TikTok clip")
            )
        self.assertEqual(res_tt.platform_post_id, "tt-1")
        self.assertTrue(len(res_tt.warnings) > 0)

        # 5. X (Twitter)
        x_client = MagicMock()
        x_client.__enter__.return_value = x_client
        x_client.post.side_effect = [
            MagicMock(status_code=200, json=lambda: {"media_id_string": "m-1"}),
            MagicMock(status_code=204, json=lambda: {}),
            MagicMock(status_code=200, json=lambda: {"processing_info": {"state": "pending", "check_after_secs": 1}}),
            MagicMock(status_code=201, json=lambda: {"data": {"id": "tw-999"}}),
        ]
        x_client.get.return_value = MagicMock(status_code=200, json=lambda: {"processing_info": {"state": "succeeded"}})
        with patch("video.social.publishers.httpx.Client", return_value=x_client):
            res_x = TwitterXVideoPublisher(sleep_fn=lambda _: None).publish_video(
                SocialPublishRequest("twitter_x", "x-user", "tok", self.video_file, "X video")
            )
        self.assertEqual(res_x.platform_post_id, "tw-999")

        # 6. Snapchat manual fallback
        res_snap = SnapchatManualPublisher().publish_video(
            SocialPublishRequest("snapchat", "manual", "manual", self.video_file, "Snap")
        )
        self.assertEqual(res_snap.status, "MANUAL_REQUIRED")

    def test_auth_errors_and_rate_limits(self) -> None:
        bad_client = MagicMock()
        bad_client.__enter__.return_value = bad_client
        bad_client.post.return_value = MagicMock(status_code=401, text="invalid token")
        with patch("video.social.publishers.httpx.Client", return_value=bad_client):
            with self.assertRaises(SocialAuthError):
                FacebookPageVideoPublisher().publish_video(
                    SocialPublishRequest("facebook_page", "p1", "bad-tok", self.video_file, "Hi")
                )

        rl_client = MagicMock()
        rl_client.__enter__.return_value = rl_client
        rl_client.post.return_value = MagicMock(status_code=429, text="rate limit")
        with patch("video.social.publishers.httpx.Client", return_value=rl_client):
            with self.assertRaises(SocialPublishingError) as ctx:
                FacebookPageVideoPublisher().publish_video(
                    SocialPublishRequest("facebook_page", "p1", "tok", self.video_file, "Hi")
                )
            self.assertTrue(ctx.exception.retryable)

    def test_multi_platform_duplicate_prevention_ownership_and_asset_protection(self) -> None:
        with TestClient(main.app) as client:
            client.post(
                "/register",
                data={
                    "email": "p9@blueledger.sa",
                    "password": "Password123!",
                    "company_name": "BlueLedger Advisory & CPAs",
                    "what_they_do": "Audit",
                    "audience": "Saudi CFOs",
                    "offer": "Audit",
                    "proof": "100+",
                    "voice": "Clear",
                    "brand_colors": "Navy",
                },
            )
            company = db.get_company_by_email("p9@blueledger.sa")
            save_social_connection(
                company_id=company["id"],
                platform="facebook_page",
                account_id="page-1",
                account_name="BlueLedger Page",
                access_token="secret-fb-token",
            )
            # Platforms API never leaks tokens
            plats = client.get("/api/video/social/platforms")
            self.assertEqual(plats.status_code, 200)
            self.assertNotIn("secret-fb-token", plats.text)

            job_resp = client.post(
                "/api/video/jobs",
                json={
                    "model": H3_T2V_MODEL,
                    "generation_mode": "text_to_video",
                    "prompt": "Riyadh KAFD modern corporate office",
                    "duration": 5,
                    "resolution": "480P",
                    "cost_approved": True,
                },
            )
            job_id = job_resp.json()["job"]["id"]
            vstorage = storage.get_video_storage()
            vkey, _ = vstorage.asset_path(job_id, "composed.mp4")
            vstorage.put_bytes(vkey, FAKE_MP4)
            jobs.create_video_asset(
                job_id=job_id,
                company_id=company["id"],
                asset_type="composed_video",
                storage_key=vkey,
                content_type="video/mp4",
                size_bytes=len(FAKE_MP4),
                sha256="abc",
            )
            jobs.mark_completed(job_id)

            fake_pub = MagicMock()
            fake_pub.publish_video.return_value = SimpleNamespace(
                platform="facebook_page",
                status="PUBLISHED",
                platform_post_id="fb-99",
                platform_post_url="https://www.facebook.com/reel/fb-99",
                warnings=(),
                manual_instructions="",
            )

            with patch("video.social.service.get_publisher", side_effect=lambda p: fake_pub if p == "facebook_page" else SnapchatManualPublisher()):
                res1 = publish_video_to_platforms(
                    company_id=company["id"],
                    job_id=job_id,
                    platforms=["facebook_page", "tiktok", "snapchat"],
                    caption="Riyadh financial briefing",
                    idempotency_key="pub-key-1",
                )
            by_p = {r["platform"]: r for r in res1}
            self.assertEqual(by_p["facebook_page"]["status"], "PUBLISHED")
            self.assertEqual(by_p["tiktok"]["status"], "FAILED")  # not connected
            self.assertEqual(by_p["snapchat"]["status"], "MANUAL_REQUIRED")

            # Duplicate prevention on same platform
            res2 = publish_video_to_platforms(
                company_id=company["id"],
                job_id=job_id,
                platforms=["facebook_page"],
                caption="Riyadh financial briefing",
                idempotency_key="pub-key-1",
            )
            self.assertTrue(res2[0].get("duplicate_prevented"))
            fake_pub.publish_video.assert_called_once()

            # Ownership check: second company gets 404
            client.post("/logout")
            client.post(
                "/register",
                data={
                    "email": "other9@example.sa",
                    "password": "Password123!",
                    "company_name": "Other 9",
                    "what_they_do": "Audit",
                    "audience": "CFOs",
                    "offer": "Audit",
                    "proof": "10",
                    "voice": "Clear",
                    "brand_colors": "Blue",
                },
            )
            self.assertEqual(
                client.post(
                    f"/api/video/jobs/{job_id}/publish",
                    json={"platforms": ["facebook_page"], "caption": "Steal", "confirmed": True},
                ).status_code,
                404,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
