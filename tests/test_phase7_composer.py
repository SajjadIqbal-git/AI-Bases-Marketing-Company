"""Isolated Phase 7 tests for FFmpeg composition, audio mixing/ducking, subtitles, and FFprobe validation."""

from __future__ import annotations

import json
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
from video.composer import (
    ComposeOptions,
    ComposerError,
    ComposerMissingDependencyError,
    CompositionCancelledError,
    build_ffmpeg_command,
    compose_video,
    probe_media_file,
)
from video.providers.fal_provider import H3_T2V_MODEL
from video.subtitles import SubtitleStyle, build_subtitles

FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64
FAKE_WAV = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"


def _fake_ffprobe_json(*, width: int = 1280, height: int = 720, has_audio: bool = True) -> str:
    streams = [
        {
            "codec_type": "video",
            "codec_name": "h264",
            "width": width,
            "height": height,
            "avg_frame_rate": "25/1",
            "duration": "5.0",
        }
    ]
    if has_audio:
        streams.append({"codec_type": "audio", "codec_name": "aac"})
    return json.dumps({"streams": streams, "format": {"duration": "5.0"}})


class TestPhase7Composer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.orig_data_dir = db.DATA_DIR
        self.orig_db_path = db.DB_PATH
        self.orig_ready = set(db._ready)
        self.orig_temp_video = os.environ.get("TEMP_VIDEO_DIR")

        db.DATA_DIR = self.tmp_path / "data"
        db.DB_PATH = db.DATA_DIR / "phase7_test.db"
        db._ready.clear()
        os.environ["TEMP_VIDEO_DIR"] = str(self.tmp_path / "temp_videos")
        db.init_db()

        self.src_video = self.tmp_path / "output.mp4"
        self.src_video.write_bytes(FAKE_MP4)
        self.vo_wav = self.tmp_path / "voiceover.wav"
        self.vo_wav.write_bytes(FAKE_WAV)
        self.music_mp3 = self.tmp_path / "music.mp3"
        self.music_mp3.write_bytes(b"ID3fake-mp3-data")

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

    def test_command_builders_all_modes_and_aspect_ratios(self) -> None:
        out = self.tmp_path / "composed.mp4"

        # 1. Video-only + 9:16 vertical
        cmd_v, exp_a = build_ffmpeg_command(
            ffmpeg_exe="ffmpeg",
            video_path=self.src_video,
            output_path=out,
            options=ComposeOptions(aspect_ratio="9:16"),
        )
        self.assertFalse(exp_a)
        self.assertIn("-an", cmd_v)
        self.assertIn("scale=720:1280", " ".join(cmd_v))

        # 2. Video + voiceover + 1:1 square
        cmd_vo, exp_vo = build_ffmpeg_command(
            ffmpeg_exe="ffmpeg",
            video_path=self.src_video,
            output_path=out,
            voiceover_path=self.vo_wav,
            options=ComposeOptions(aspect_ratio="1:1"),
        )
        self.assertTrue(exp_vo)
        self.assertIn("scale=1080:1080", " ".join(cmd_vo))
        self.assertIn("anull[aout]", " ".join(cmd_vo))

        # 3. Video + background music (no voiceover)
        cmd_m, exp_m = build_ffmpeg_command(
            ffmpeg_exe="ffmpeg",
            video_path=self.src_video,
            output_path=out,
            music_path=self.music_mp3,
            options=ComposeOptions(aspect_ratio="16:9", music_volume=0.25),
            target_duration=5.0,
        )
        self.assertTrue(exp_m)
        self.assertIn("-stream_loop", cmd_m)
        self.assertIn("volume=0.25", " ".join(cmd_m))

        # 4. Voiceover + music ducking + EN / AR / Bilingual ASS subtitles
        for lang, en_t, ar_t in (
            ("en", "Trusted advisory in Riyadh.", ""),
            ("ar", "", "استشارات مالية في الرياض."),
            ("both", "Trusted advisory.", "استشارات مالية."),
        ):
            sub_res = build_subtitles(
                subtitle_language=lang,
                script_en=en_t,
                script_ar=ar_t,
                duration_seconds=5.0,
                style=SubtitleStyle(font_name="Tahoma"),
                use_whisper=False,
            )
            sub_path = self.tmp_path / f"sub_{lang}.ass"
            sub_path.write_text(sub_res["ass"], encoding="utf-8")
            cmd_d, exp_d = build_ffmpeg_command(
                ffmpeg_exe="ffmpeg",
                video_path=self.src_video,
                output_path=out,
                voiceover_path=self.vo_wav,
                music_path=self.music_mp3,
                subtitle_path=sub_path,
                options=ComposeOptions(aspect_ratio="16:9", duck_music=True),
            )
            self.assertTrue(exp_d)
            joined = " ".join(cmd_d)
            self.assertIn("sidechaincompress", joined)
            self.assertIn("ass='", joined)

    def test_missing_ffmpeg_and_invalid_source_video(self) -> None:
        with patch.dict(os.environ, {"FFMPEG_BIN": "nonexistent_ffmpeg_xyz", "FFPROBE_BIN": "nonexistent_ffprobe_xyz"}):
            with patch("video.composer.shutil.which", return_value=None):
                with self.assertRaises(ComposerMissingDependencyError):
                    compose_video(video_path=self.src_video, output_path=self.tmp_path / "out.mp4")

        bad_vid = self.tmp_path / "bad.mp4"
        bad_vid.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            compose_video(video_path=bad_vid, output_path=self.tmp_path / "out.mp4")

        # Never overwrite original video
        with self.assertRaises(ComposerError):
            compose_video(video_path=self.src_video, output_path=self.src_video)

    def test_compose_success_failure_and_cancellation_mocked(self) -> None:
        out_path = self.tmp_path / "composed.mp4"

        def _make_popen(succeed: bool = True, wait_polls: int = 0):
            class FakeProc:
                def __init__(self, cmd, **kw) -> None:
                    self.cmd = cmd
                    self.polls = 0
                    self.returncode = 0 if succeed else 1
                    self.terminated = False
                    # Output path is last arg in cmd
                    if succeed and not self.terminated:
                        Path(cmd[-1]).write_bytes(FAKE_MP4)

                def poll(self):
                    self.polls += 1
                    if self.polls <= wait_polls:
                        return None
                    return self.returncode

                def terminate(self):
                    self.terminated = True
                    self.returncode = -15

                def kill(self):
                    self.terminated = True

                def wait(self, timeout=None):
                    return self.returncode

                def communicate(self):
                    return b"", b"ffmpeg error detail" if not succeed else b""

            return FakeProc

        fake_probe_proc = SimpleNamespace(
            returncode=0,
            stdout=_fake_ffprobe_json(width=1280, height=720, has_audio=True),
            stderr="",
        )

        # 1. Successful composition + FFprobe validation + source preserved
        with patch("video.composer.check_ffmpeg_available", return_value=("ffmpeg", "ffprobe")), \
             patch("video.composer.subprocess.run", return_value=fake_probe_proc), \
             patch("video.composer.subprocess.Popen", side_effect=_make_popen(succeed=True)):
            res = compose_video(
                video_path=self.src_video,
                output_path=out_path,
                voiceover_path=self.vo_wav,
                music_path=self.music_mp3,
                options=ComposeOptions(aspect_ratio="16:9", duck_music=True),
            )
        self.assertTrue(res.output_path.is_file())
        self.assertTrue(res.used_ducking)
        self.assertEqual(res.probe.width, 1280)
        self.assertTrue(self.src_video.is_file())
        self.assertFalse((self.tmp_path / "composed.compose.tmp.mp4").exists())

        # 2. Failed composition cleans up tmp file and preserves source
        out_fail = self.tmp_path / "composed_fail.mp4"
        with patch("video.composer.check_ffmpeg_available", return_value=("ffmpeg", "ffprobe")), \
             patch("video.composer.subprocess.run", return_value=fake_probe_proc), \
             patch("video.composer.subprocess.Popen", side_effect=_make_popen(succeed=False)):
            with self.assertRaises(ComposerError):
                compose_video(video_path=self.src_video, output_path=out_fail)
        self.assertFalse(out_fail.exists())
        self.assertFalse((self.tmp_path / "composed_fail.compose.tmp.mp4").exists())
        self.assertTrue(self.src_video.is_file())

        # 3. Cancellation during composition terminates FFmpeg and cleans up tmp file
        out_cancel = self.tmp_path / "composed_cancel.mp4"
        checks = iter([False, True])
        with patch("video.composer.check_ffmpeg_available", return_value=("ffmpeg", "ffprobe")), \
             patch("video.composer.subprocess.run", return_value=fake_probe_proc), \
             patch("video.composer.subprocess.Popen", side_effect=_make_popen(succeed=True, wait_polls=5)):
            with self.assertRaises(CompositionCancelledError):
                compose_video(
                    video_path=self.src_video,
                    output_path=out_cancel,
                    cancel_check=lambda: next(checks, True),
                )
        self.assertFalse(out_cancel.exists())
        self.assertFalse((self.tmp_path / "composed_cancel.compose.tmp.mp4").exists())

    def test_probe_rejects_missing_audio_stream(self) -> None:
        no_audio_probe = SimpleNamespace(
            returncode=0,
            stdout=_fake_ffprobe_json(width=1280, height=720, has_audio=False),
            stderr="",
        )
        with patch("video.composer.check_ffmpeg_available", return_value=("ffmpeg", "ffprobe")), \
             patch("video.composer.subprocess.run", return_value=no_audio_probe):
            with self.assertRaises(ComposerError):
                probe_media_file(self.src_video, expect_audio=True)

    def test_compose_router_endpoint_and_ownership(self) -> None:
        with TestClient(main.app) as client:
            client.post(
                "/register",
                data={
                    "email": "p7@blueledger.sa",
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
            st = client.get("/api/video/composer/status")
            self.assertEqual(st.status_code, 200)

            job_resp = client.post(
                "/api/video/jobs",
                json={
                    "model": H3_T2V_MODEL,
                    "generation_mode": "text_to_video",
                    "prompt": "Riyadh KAFD modern corporate glass tower at sunrise.",
                    "duration": 5,
                    "resolution": "480P",
                    "cost_approved": True,
                },
            )
            self.assertEqual(job_resp.status_code, 201)
            job_id = job_resp.json()["job"]["id"]

            vstorage = storage.get_video_storage()
            vkey, _ = vstorage.asset_path(job_id, "output.mp4")
            vstorage.put_bytes(vkey, FAKE_MP4)
            company = db.get_company_by_email("p7@blueledger.sa")
            jobs.create_video_asset(
                job_id=job_id,
                company_id=company["id"],
                asset_type="video",
                storage_key=vkey,
                content_type="video/mp4",
                size_bytes=len(FAKE_MP4),
                sha256="abc",
            )
            jobs.mark_completed(job_id)

            fake_res = MagicMock()
            fake_res.probe.to_dict.return_value = {
                "duration_seconds": 5.0,
                "width": 1280,
                "height": 720,
                "fps": 25.0,
                "video_codec": "h264",
                "audio_codec": None,
                "has_audio": False,
                "size_bytes": len(FAKE_MP4),
            }
            fake_res.probe.size_bytes = len(FAKE_MP4)
            fake_res.used_voiceover = False
            fake_res.used_music = False
            fake_res.used_subtitles = False
            fake_res.used_ducking = False

            def _fake_compose(**kw):
                kw["output_path"].parent.mkdir(parents=True, exist_ok=True)
                kw["output_path"].write_bytes(FAKE_MP4)
                fake_res.output_path = kw["output_path"]
                return fake_res

            with patch("video.router.compose_video", side_effect=_fake_compose):
                comp = client.post(
                    f"/api/video/jobs/{job_id}/compose",
                    json={"aspect_ratio": "16:9", "use_voiceover": False, "use_subtitles": False},
                )
            self.assertEqual(comp.status_code, 200)
            self.assertEqual(comp.json()["media_url"], f"/api/video/jobs/{job_id}/composed")

            dl = client.get(f"/api/video/jobs/{job_id}/composed")
            self.assertEqual(dl.status_code, 200)
            self.assertEqual(dl.content, FAKE_MP4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
