"""Isolated Phase 6 tests for the Saudi Cultural Validation Service."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import db
import main
from video.cultural import (
    validate_video_content,
    validate_video_scene,
    validate_video_script,
)
from video.prompt_helper import build_video_prompt
from video.providers.fal_provider import H3_T2V_MODEL

BLUELEDGER = {
    "company_name": "BlueLedger Advisory & CPAs",
    "what_they_do": "Saudi accounting, auditing, and ZATCA advisory",
    "audience": "Saudi CFOs",
    "offer": "SOCPA audit",
    "proof": "100+ Saudi clients",
    "voice": "Authoritative, executive",
    "brand_colors": "Navy Blue, Royal Blue, White",
    "website": "https://blueledger.sa",
}


class TestPhase6CulturalValidation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.orig_data_dir = db.DATA_DIR
        self.orig_db_path = db.DB_PATH
        self.orig_ready = set(db._ready)
        self.orig_temp_video = os.environ.get("TEMP_VIDEO_DIR")

        db.DATA_DIR = self.tmp_path / "data"
        db.DB_PATH = db.DATA_DIR / "phase6_test.db"
        db._ready.clear()
        os.environ["TEMP_VIDEO_DIR"] = str(self.tmp_path / "temp_videos")
        db.init_db()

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

    def test_scene_validation_rules_and_non_destructive_suggestions(self) -> None:
        bad_landmark = validate_video_scene(
            BLUELEDGER,
            scene_prompt="Executive walking near Wall Street in New York.",
        )
        self.assertFalse(bad_landmark.passed)
        self.assertEqual(bad_landmark.issues[0].code, "foreign_landmark")

        bad_attire = validate_video_scene(
            BLUELEDGER,
            scene_prompt="Saudi female CFO in a western suit with uncovered hair at a cocktail bar.",
        )
        self.assertFalse(bad_attire.passed)
        codes = {i.code for i in bad_attire.issues}
        self.assertIn("alcohol_or_bar", codes)
        self.assertIn("western_suit_saudi_female", codes)

        # Missing attire details -> warning + suggested revision, never mutating input
        original = "A Saudi female CFO and male auditor in a boardroom."
        warn_rep = validate_video_scene(BLUELEDGER, scene_prompt=original)
        self.assertTrue(warn_rep.passed)
        self.assertTrue(warn_rep.requires_human_approval)
        self.assertIsNotNone(warn_rep.suggested_revised_text)
        self.assertIn("abaya", warn_rep.suggested_revised_text.lower())

        # Integrated prompt builder passes scene validation cleanly
        built = build_video_prompt(
            BLUELEDGER,
            brief="Saudi female CFO and male auditor reviewing audit in Riyadh boardroom",
        )
        self.assertTrue(built["cultural_validation"]["passed"])

    def test_script_validation_separate_from_scene(self) -> None:
        rep_abs = validate_video_script(
            BLUELEDGER,
            script_en="We offer 100% guaranteed zero risk audit results.",
        )
        self.assertTrue(rep_abs.passed)
        self.assertTrue(rep_abs.requires_human_approval)
        self.assertEqual(rep_abs.issues[0].code, "unverified_marketing_claim")

        rep_placeholder = validate_video_script(BLUELEDGER, script_en="Welcome to [insert name].")
        self.assertFalse(rep_placeholder.passed)
        self.assertEqual(rep_placeholder.issues[0].code, "placeholder_text")

        rep_msa = validate_video_script(
            BLUELEDGER,
            script_ar="نقدم خدمات التدقيق المالي في الرياض.",
            dialect="msa",
        )
        self.assertTrue(rep_msa.passed)
        self.assertFalse(rep_msa.requires_human_approval)
        self.assertEqual(rep_msa.issues[0].code, "arabic_msa_verified")

        rep_saudi = validate_video_script(
            BLUELEDGER,
            script_ar="حياكم الله في الرياض.",
            dialect="saudi",
        )
        self.assertTrue(rep_saudi.requires_human_approval)
        self.assertEqual(rep_saudi.issues[0].code, "arabic_saudi_dialect_review")

        combined = validate_video_content(
            BLUELEDGER,
            scene_prompt="Riyadh KAFD modern corporate office exterior at dawn.",
            script_en="Trusted financial advisory in Saudi Arabia.",
        )
        self.assertTrue(combined["passed"])
        self.assertEqual(combined["scene_report"]["scope"], "scene")
        self.assertEqual(combined["script_report"]["scope"], "script")

    def test_api_correction_revalidation_and_submission_guard(self) -> None:
        with TestClient(main.app) as client:
            client.post(
                "/register",
                data={
                    "email": "p6@blueledger.sa",
                    "password": "Password123!",
                    "company_name": "BlueLedger Advisory & CPAs",
                    "what_they_do": "Audit and ZATCA advisory",
                    "audience": "Saudi CFOs",
                    "offer": "Audit",
                    "proof": "100+ clients",
                    "voice": "Executive",
                    "brand_colors": "Navy, White",
                },
            )

            # 1. Pre-check rejects foreign landmark before paid submission
            pre = client.post(
                "/api/video/validate-cultural",
                json={
                    "scene_prompt": "Executive team in London near Big Ben.",
                    "script_en": "Trusted advisory.",
                },
            )
            self.assertEqual(pre.status_code, 200)
            self.assertFalse(pre.json()["passed"])

            # 2. Job creation blocks cultural error before queueing/spending
            blocked = client.post(
                "/api/video/jobs",
                json={
                    "model": H3_T2V_MODEL,
                    "generation_mode": "text_to_video",
                    "prompt": "Executive team in London near Big Ben.",
                    "duration": 5,
                    "resolution": "480P",
                    "cost_approved": True,
                },
            )
            self.assertEqual(blocked.status_code, 400)
            self.assertIn("cultural_validation", blocked.json())

            # 3. Corrected prompt passes and creates job
            ok_job = client.post(
                "/api/video/jobs",
                json={
                    "model": H3_T2V_MODEL,
                    "generation_mode": "text_to_video",
                    "prompt": "Modern Riyadh KAFD financial district corporate glass tower at sunrise.",
                    "duration": 5,
                    "resolution": "480P",
                    "cost_approved": True,
                },
            )
            self.assertEqual(ok_job.status_code, 201)
            job_id = ok_job.json()["job"]["id"]

            # 4. Revalidate without apply_corrections does not mutate stored prompt
            reval1 = client.post(
                f"/api/video/jobs/{job_id}/validate-cultural",
                json={"scene_prompt": "Riyadh KAFD boardroom.", "apply_corrections": False},
            )
            self.assertEqual(reval1.status_code, 200)
            self.assertFalse(reval1.json()["applied_to_queued_job"])

            # 5. Revalidate with apply_corrections=True updates QUEUED prompt safely
            reval2 = client.post(
                f"/api/video/jobs/{job_id}/validate-cultural",
                json={"scene_prompt": "Riyadh KAFD executive boardroom.", "apply_corrections": True},
            )
            self.assertEqual(reval2.status_code, 200)
            self.assertTrue(reval2.json()["applied_to_queued_job"])
            self.assertEqual(
                client.get(f"/api/video/jobs/{job_id}").json()["job"]["prompt"],
                "Riyadh KAFD executive boardroom.",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
