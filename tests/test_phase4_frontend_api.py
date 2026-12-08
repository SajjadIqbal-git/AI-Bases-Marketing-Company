"""Isolated Phase 4 tests for Video Studio frontend, capabilities, cost estimation, and prompt suggestion."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import db
import generate
import main
from video.providers.fal_provider import H3_T2V_MODEL, HAILUO02_I2V_MODEL


class TestPhase4VideoStudio(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.orig_data_dir = db.DATA_DIR
        self.orig_db_path = db.DB_PATH
        self.orig_ready = set(db._ready)
        self.orig_temp_video = os.environ.get("TEMP_VIDEO_DIR")
        self.orig_fal_key = os.environ.get("FAL_KEY")

        db.DATA_DIR = self.tmp_path / "data"
        db.DB_PATH = db.DATA_DIR / "phase4_test.db"
        db._ready.clear()
        os.environ["TEMP_VIDEO_DIR"] = str(self.tmp_path / "temp_videos")
        os.environ["FAL_KEY"] = "secret-fal-key-must-never-leak"

    def tearDown(self) -> None:
        db.DATA_DIR = self.orig_data_dir
        db.DB_PATH = self.orig_db_path
        db._ready.clear()
        db._ready.update(self.orig_ready)
        if self.orig_temp_video is None:
            os.environ.pop("TEMP_VIDEO_DIR", None)
        else:
            os.environ["TEMP_VIDEO_DIR"] = self.orig_temp_video
        if self.orig_fal_key is None:
            os.environ.pop("FAL_KEY", None)
        else:
            os.environ["FAL_KEY"] = self.orig_fal_key
        self._tmp.cleanup()

    def _register_blueledger(self, client: TestClient) -> None:
        resp = client.post(
            "/register",
            data={
                "email": "cfo@blueledger.sa",
                "password": "Password123!",
                "company_name": "BlueLedger Advisory & CPAs",
                "what_they_do": "Saudi accounting, auditing, and ZATCA tax advisory",
                "audience": "Saudi CFOs and finance leaders",
                "offer": "SOCPA audit and ZATCA advisory",
                "proof": "100+ Saudi corporate clients",
                "voice": "Authoritative, clear, executive",
                "brand_colors": "Navy Blue, Royal Blue, White",
                "website": "https://blueledger.sa",
            },
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 303)

    def test_video_studio_page_auth_nav_and_secret_safety(self) -> None:
        with TestClient(main.app) as client:
            unauth = client.get("/video-studio", follow_redirects=False)
            self.assertEqual(unauth.status_code, 303)
            self.assertEqual(unauth.headers["location"], "/login")

            self._register_blueledger(client)
            studio = client.get("/studio")
            self.assertEqual(studio.status_code, 200)
            self.assertIn('href="/video-studio"', studio.text)

            page = client.get("/video-studio")
            self.assertEqual(page.status_code, 200)
            self.assertIn("Realistic AI Video", page.text)
            self.assertIn("Animated Video", page.text)
            self.assertNotIn("secret-fal-key-must-never-leak", page.text)

    def test_capabilities_and_cost_estimation(self) -> None:
        with TestClient(main.app) as client:
            self._register_blueledger(client)
            caps = client.get("/api/video/capabilities")
            self.assertEqual(caps.status_code, 200)
            body = caps.json()
            self.assertTrue(body["modes"]["realistic"]["available"])
            self.assertTrue(body["modes"]["animated"]["available"])
            models = {m["model"]: m for m in body["modes"]["realistic"]["models"]}
            self.assertEqual(models[H3_T2V_MODEL]["supported_aspect_ratios"], ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"])
            self.assertIn(5, models[H3_T2V_MODEL]["supported_durations"])
            self.assertIn(10, models[H3_T2V_MODEL]["supported_durations"])
            self.assertIn(15, models[H3_T2V_MODEL]["supported_durations"])
            self.assertTrue(models[HAILUO02_I2V_MODEL]["inherits_image_aspect_ratio"])

            est = client.post(
                "/api/video/estimate",
                json={"model": H3_T2V_MODEL, "duration": 10, "resolution": "768P"},
            )
            self.assertEqual(est.status_code, 200)
            self.assertEqual(est.json()["estimate"]["estimated_total_usd"], 0.428)

            bad_est = client.post(
                "/api/video/estimate",
                json={"model": HAILUO02_I2V_MODEL, "duration": 15, "resolution": "768P"},
            )
            self.assertEqual(bad_est.status_code, 400)

    def test_saudi_prompt_suggestion_and_ai_draft(self) -> None:
        with TestClient(main.app) as client:
            self._register_blueledger(client)
            det = client.post(
                "/api/video/prompt-suggest",
                json={
                    "brief": "Saudi female CFO and male auditor reviewing ZATCA compliance in boardroom",
                    "generation_mode": "text_to_video",
                    "aspect_ratio": "16:9",
                    "duration": 10,
                    "use_ai": False,
                },
            )
            self.assertEqual(det.status_code, 200)
            d_json = det.json()
            self.assertTrue(d_json["saudi_context_applied"])
            self.assertIn("Riyadh", d_json["prompt"])
            self.assertIn("abaya", d_json["prompt"].lower())
            self.assertIn("thobe", d_json["prompt"].lower())

            fake_chat = SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kw: SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content="Slow dolly through a sunlit Riyadh executive boardroom."
                                    )
                                )
                            ]
                        )
                    )
                )
            )
            with patch.object(generate, "chat_client", return_value=fake_chat):
                ai = client.post(
                    "/api/video/prompt-suggest",
                    json={"brief": "Q4 audit showcase", "use_ai": True},
                )
            self.assertEqual(ai.status_code, 200)
            self.assertIn("Slow dolly through a sunlit Riyadh executive boardroom.", ai.json()["prompt"])

    def test_job_list_preferences_and_animated_mode_guard(self) -> None:
        with TestClient(main.app) as client:
            self._register_blueledger(client)
            anim = client.post(
                "/api/video/jobs",
                json={
                    "video_mode": "animated",
                    "model": "animated/motion-graphics-v1",
                    "generation_mode": "animated",
                    "prompt": "Riyadh KAFD executive advisory showcase",
                    "duration": 5,
                    "aspect_ratio": "16:9",
                    "animation_style": "brand_intro",
                    "visual_theme": "executive_navy",
                    "cost_approved": True,
                },
            )
            self.assertEqual(anim.status_code, 201)
            self.assertEqual(anim.json()["job"]["generation_mode"], "animated")

            create = client.post(
                "/api/video/jobs",
                json={
                    "video_mode": "realistic",
                    "model": H3_T2V_MODEL,
                    "generation_mode": "text_to_video",
                    "prompt": "Riyadh corporate tower at sunrise",
                    "duration": 5,
                    "resolution": "480P",
                    "aspect_ratio": "9:16",
                    "voiceover_language": "ar",
                    "subtitle_language": "en",
                    "background_music": "corporate",
                    "cost_approved": True,
                },
            )
            self.assertEqual(create.status_code, 201)
            job = create.json()["job"]
            self.assertEqual(job["settings"]["voiceover_language"], "ar")
            self.assertEqual(job["settings"]["subtitle_language"], "en")
            self.assertEqual(job["settings"]["aspect_ratio"], "9:16")

            lst = client.get("/api/video/jobs")
            self.assertEqual(lst.status_code, 200)
            self.assertEqual(len(lst.json()["jobs"]), 2)
            self.assertEqual(lst.json()["jobs"][0]["id"], job["id"])

            imgs = client.get("/api/video/source-images")
            self.assertEqual(imgs.status_code, 200)
            self.assertEqual(imgs.json()["images"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
