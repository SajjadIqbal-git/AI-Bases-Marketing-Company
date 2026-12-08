"""Isolated Phase 8 tests for the modular Animated Video Generation Engine."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import db
import main
from video import jobs, storage
from video.animated.branding import resolve_animated_brand
from video.animated.planner import plan_animated_scenes
from video.animated.renderer import (
    AnimatedCancelledError,
    AnimatedRenderError,
    build_animated_ffmpeg_command,
    render_animated_video,
    render_scene_image,
)
from video.animated.typography import PDF, RLE, RLM, prepare_display_text
from video.composer import ComposerMissingDependencyError
from video.worker import VideoWorker

FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64

BLUELEDGER = {
    "company_name": "BlueLedger Advisory & CPAs",
    "what_they_do": "Saudi accounting, auditing, and ZATCA advisory",
    "audience": "Saudi CFOs",
    "offer": "SOCPA audit & ZATCA advisory",
    "proof": "100+ Saudi corporate clients",
    "voice": "Authoritative, executive",
    "brand_colors": "Navy Blue (#123B73), Royal Blue (#1769AA), Sky Blue (#49A5E8)",
    "website": "https://blueledger.sa",
}


class TestPhase8AnimatedVideo(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.orig_data_dir = db.DATA_DIR
        self.orig_db_path = db.DB_PATH
        self.orig_ready = set(db._ready)
        self.orig_temp_video = os.environ.get("TEMP_VIDEO_DIR")

        db.DATA_DIR = self.tmp_path / "data"
        db.DB_PATH = db.DATA_DIR / "phase8_test.db"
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

    def test_brand_colors_logo_and_arabic_rtl_slide_rendering(self) -> None:
        assets = resolve_animated_brand(BLUELEDGER, theme="executive_navy")
        self.assertEqual(assets.bg_top, (18, 59, 115))
        self.assertIsNotNone(assets.logo_path)

        ar_text, is_rtl = prepare_display_text("استشارات مالية موثوقة في الرياض.")
        self.assertTrue(is_rtl)
        self.assertTrue(ar_text.startswith(f"{RLE}{RLM}"))
        self.assertTrue(ar_text.endswith(PDF))

        plan = plan_animated_scenes(
            BLUELEDGER,
            prompt="استشارات مالية موثوقة في الرياض.",
            animation_style="brand_intro",
            visual_theme="executive_navy",
            duration=5,
            aspect_ratio="9:16",
        )
        self.assertEqual(len(plan.scenes), 2)
        slide_path = self.tmp_path / "slide_ar.png"
        render_scene_image(plan.scenes[0], assets, width=720, height=1280, dest_path=slide_path)
        self.assertTrue(slide_path.is_file())
        with Image.open(slide_path) as img:
            self.assertEqual(img.size, (720, 1280))

    def test_planner_cultural_validation_and_aspect_ratios(self) -> None:
        with self.assertRaises(ValueError):
            plan_animated_scenes(
                BLUELEDGER,
                prompt="Wall Street New York stock exchange",
                duration=5,
                aspect_ratio="16:9",
            )
        for aspect in ("16:9", "9:16", "1:1"):
            plan = plan_animated_scenes(
                BLUELEDGER,
                prompt="Riyadh KAFD executive audit showcase",
                animation_style="explainer",
                visual_theme="saudi_sand",
                duration=10,
                aspect_ratio=aspect,
            )
            self.assertEqual(len(plan.scenes), 3)
            self.assertEqual(plan.aspect_ratio, aspect)

    def test_render_animated_video_mocked_ffmpeg_cancel_and_cleanup(self) -> None:
        plan = plan_animated_scenes(
            BLUELEDGER,
            prompt="Riyadh KAFD executive audit showcase",
            duration=5,
            aspect_ratio="1:1",
        )
        work_dir = self.tmp_path / "anim_work"
        out_path = self.tmp_path / "output.mp4"

        def _make_popen(succeed: bool = True, wait_polls: int = 0):
            class FakeProc:
                def __init__(self, cmd, **kw) -> None:
                    self.polls = 0
                    self.returncode = 0 if succeed else 1
                    if succeed:
                        Path(cmd[-1]).write_bytes(FAKE_MP4)

                def poll(self):
                    self.polls += 1
                    return None if self.polls <= wait_polls else self.returncode

                def terminate(self):
                    self.returncode = -15

                def kill(self):
                    pass

                def wait(self, timeout=None):
                    return self.returncode

                def communicate(self):
                    return b"", b"ffmpeg err" if not succeed else b""

            return FakeProc

        fake_probe = SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {
                    "streams": [
                        {
                            "codec_type": "video",
                            "codec_name": "h264",
                            "width": 1080,
                            "height": 1080,
                            "avg_frame_rate": "25/1",
                            "duration": "5.0",
                        }
                    ],
                    "format": {"duration": "5.0"},
                }
            ),
            stderr="",
        )

        # 1. Success + slide cleanup
        with patch("video.animated.renderer.check_ffmpeg_available", return_value=("ffmpeg", "ffprobe")), \
             patch("video.composer.check_ffmpeg_available", return_value=("ffmpeg", "ffprobe")), \
             patch("video.composer.subprocess.run", return_value=fake_probe), \
             patch("video.animated.renderer.subprocess.Popen", side_effect=_make_popen(succeed=True)):
            res = render_animated_video(company=BLUELEDGER, plan=plan, output_path=out_path, work_dir=work_dir)
        self.assertTrue(res.output_path.is_file())
        self.assertEqual(res.probe.width, 1080)
        self.assertEqual(list(work_dir.glob("scene_*.png")), [])

        # 2. Failure -> AnimatedRenderError + tmp cleaned up
        fail_out = self.tmp_path / "fail.mp4"
        with patch("video.animated.renderer.check_ffmpeg_available", return_value=("ffmpeg", "ffprobe")), \
             patch("video.animated.renderer.subprocess.Popen", side_effect=_make_popen(succeed=False)):
            with self.assertRaises(AnimatedRenderError):
                render_animated_video(company=BLUELEDGER, plan=plan, output_path=fail_out, work_dir=work_dir)
        self.assertFalse(fail_out.exists())

        # 3. Cancellation -> AnimatedCancelledError + tmp cleaned up
        cancel_out = self.tmp_path / "cancel.mp4"
        checks = iter([False, True])
        with patch("video.animated.renderer.check_ffmpeg_available", return_value=("ffmpeg", "ffprobe")), \
             patch("video.animated.renderer.subprocess.Popen", side_effect=_make_popen(succeed=True, wait_polls=5)):
            with self.assertRaises(AnimatedCancelledError):
                render_animated_video(
                    company=BLUELEDGER,
                    plan=plan,
                    output_path=cancel_out,
                    work_dir=work_dir,
                    cancel_check=lambda: next(checks, True),
                )
        self.assertFalse(cancel_out.exists())

    def test_worker_animated_missing_ffmpeg_and_end_to_end_api(self) -> None:
        with TestClient(main.app) as client:
            client.post(
                "/register",
                data={
                    "email": "p8@blueledger.sa",
                    "password": "Password123!",
                    "company_name": BLUELEDGER["company_name"],
                    "what_they_do": BLUELEDGER["what_they_do"],
                    "audience": BLUELEDGER["audience"],
                    "offer": BLUELEDGER["offer"],
                    "proof": BLUELEDGER["proof"],
                    "voice": BLUELEDGER["voice"],
                    "brand_colors": BLUELEDGER["brand_colors"],
                },
            )
            create = client.post(
                "/api/video/jobs",
                json={
                    "video_mode": "animated",
                    "model": "animated/motion-graphics-v1",
                    "generation_mode": "animated",
                    "prompt": "Riyadh KAFD executive advisory intro",
                    "duration": 5,
                    "aspect_ratio": "16:9",
                    "animation_style": "brand_intro",
                    "visual_theme": "executive_navy",
                    "cost_approved": True,
                },
            )
            self.assertEqual(create.status_code, 201)
            job_id = create.json()["job"]["id"]

            # Missing FFmpeg marks job FAILED with missing_ffmpeg
            with patch("video.worker.render_animated_video", side_effect=ComposerMissingDependencyError("FFmpeg missing")):
                VideoWorker(video_storage=storage.get_video_storage(), sleep_fn=lambda _: None).run_once()
            self.assertEqual(jobs.get_job(job_id)["error_code"], "missing_ffmpeg")

            # Re-queue and succeed with mocked render_animated_video
            create2 = client.post(
                "/api/video/jobs",
                json={
                    "video_mode": "animated",
                    "model": "animated/motion-graphics-v1",
                    "generation_mode": "animated",
                    "prompt": "Riyadh KAFD executive advisory promo",
                    "duration": 10,
                    "aspect_ratio": "9:16",
                    "animation_style": "promo",
                    "visual_theme": "saudi_sand",
                    "cost_approved": True,
                },
            )
            job2_id = create2.json()["job"]["id"]

            def _fake_render(*, company, plan, output_path: Path, work_dir: Path, cancel_check=None):
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_bytes(FAKE_MP4)
                return SimpleNamespace(output_path=output_path, scene_count=len(plan.scenes))

            with patch("video.worker.render_animated_video", side_effect=_fake_render):
                VideoWorker(video_storage=storage.get_video_storage(), sleep_fn=lambda _: None).run_once()

            media = client.get(f"/api/video/jobs/{job2_id}/media")
            self.assertEqual(media.status_code, 200)
            self.assertEqual(media.content, FAKE_MP4)

            # Ownership check: second company gets 404
            client.post("/logout")
            client.post(
                "/register",
                data={
                    "email": "other@example.sa",
                    "password": "Password123!",
                    "company_name": "Other Co",
                    "what_they_do": "Audit",
                    "audience": "CFOs",
                    "offer": "Audit",
                    "proof": "10",
                    "voice": "Clear",
                    "brand_colors": "Blue",
                },
            )
            self.assertEqual(client.get(f"/api/video/jobs/{job2_id}/media").status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
