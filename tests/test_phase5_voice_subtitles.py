"""Isolated Phase 5 tests for Piper voiceover, independent EN/AR subtitles, and API endpoints."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import db
import main
from video import jobs, storage
from video.providers.fal_provider import H3_T2V_MODEL
from video.subtitles import (
    PDF,
    RLE,
    RLM,
    SubtitleStyle,
    build_subtitles,
    format_arabic_rtl,
)
from video.voiceover import (
    PiperVoiceoverProvider,
    VoiceoverError,
    adapt_arabic_script_for_saudi,
    resolve_voice,
    validate_wav_bytes,
)


def make_wav_bytes(duration_sec: float = 2.0, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    frames = b"\x00\x00" * int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(frames)
    return buf.getvalue()


class TestPhase5VoiceoverAndSubtitles(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.orig_data_dir = db.DATA_DIR
        self.orig_db_path = db.DB_PATH
        self.orig_ready = set(db._ready)
        self.orig_temp_video = os.environ.get("TEMP_VIDEO_DIR")

        db.DATA_DIR = self.tmp_path / "data"
        db.DB_PATH = db.DATA_DIR / "phase5_test.db"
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

    def test_voice_resolution_and_saudi_dialect_honesty(self) -> None:
        v_en = resolve_voice(language="en", gender="female", tone="professional")
        self.assertEqual(v_en.provider, "piper")
        self.assertEqual(v_en.language, "en")

        v_ar = resolve_voice(language="ar", gender="male", tone="professional")
        self.assertEqual(v_ar.language, "ar")
        self.assertFalse(v_ar.is_saudi_dialect)
        self.assertIn("MSA", v_ar.dialect_label)

        msa_meta = adapt_arabic_script_for_saudi("مرحبا بكم في الرياض.", dialect="msa")
        self.assertFalse(msa_meta["requires_human_review"])
        saudi_meta = adapt_arabic_script_for_saudi("حياكم الله في الرياض.", dialect="saudi")
        self.assertTrue(saudi_meta["requires_human_review"])

        with self.assertRaises(VoiceoverError):
            resolve_voice(language="none")

    def test_wav_validation_and_missing_piper_model_error(self) -> None:
        wav_bytes = make_wav_bytes(2.5, 16000)
        dur, rate = validate_wav_bytes(wav_bytes)
        self.assertEqual(dur, 2.5)
        self.assertEqual(rate, 16000)

        with self.assertRaises(VoiceoverError):
            validate_wav_bytes(b"not-a-wav")

        piper = PiperVoiceoverProvider(model_dir=self.tmp_path / "empty_voices")
        v_en = resolve_voice(language="en")
        with self.assertRaises(VoiceoverError):
            piper.synthesize("Hello Riyadh.", v_en, self.tmp_path / "out.wav")

    def test_independent_subtitle_combinations_and_arabic_rtl(self) -> None:
        rtl = format_arabic_rtl("التدقيق المالي في الرياض، المملكة العربية السعودية.")
        self.assertTrue(rtl.startswith(f"{RLE}{RLM}"))
        self.assertTrue(rtl.endswith(PDF))

        # 1. English audio + Arabic subtitles
        res_en_ar = build_subtitles(
            subtitle_language="ar",
            script_en="Trusted ZATCA advisory in Riyadh.",
            script_ar="استشارات الزكاة والضريبة الموثوقة في الرياض.",
            audio_language="en",
            duration_seconds=5.0,
            use_whisper=False,
        )
        self.assertEqual(res_en_ar["subtitle_language"], "ar")
        self.assertIn(RLE, res_en_ar["srt"])

        # 2. Arabic audio + English subtitles
        res_ar_en = build_subtitles(
            subtitle_language="en",
            script_en="Trusted ZATCA advisory in Riyadh.",
            script_ar="استشارات الزكاة والضريبة الموثوقة في الرياض.",
            audio_language="ar",
            duration_seconds=5.0,
            use_whisper=False,
        )
        self.assertIn("Trusted ZATCA advisory in Riyadh.", res_ar_en["srt"])

        # 3. Both EN + AR stacked with custom ASS style
        res_both = build_subtitles(
            subtitle_language="both",
            script_en="First point. Second point.",
            script_ar="النقطة الأولى. النقطة الثانية.",
            audio_language="none",
            duration_seconds=6.0,
            style=SubtitleStyle(font_name="Tahoma", font_size=24, position="top", background_opacity=0.8),
            use_whisper=False,
        )
        self.assertEqual(len(res_both["segments"]), 2)
        self.assertIn("Tahoma,24", res_both["ass"])
        self.assertIn(",8,36,36,42", res_both["ass"])

    def test_faster_whisper_alignment_mocked(self) -> None:
        wav_path = self.tmp_path / "vo.wav"
        wav_path.write_bytes(make_wav_bytes(3.0))

        fake_seg = MagicMock(start=0.0, end=2.8, text="Welcome to BlueLedger Advisory.")
        fake_model = MagicMock()
        fake_model.transcribe.return_value = ([fake_seg], MagicMock())
        fake_fw = MagicMock()
        fake_fw.WhisperModel.return_value = fake_model

        with patch.dict(sys.modules, {"faster_whisper": fake_fw}):
            res = build_subtitles(
                subtitle_language="en",
                script_en="Welcome to BlueLedger Advisory.",
                audio_path=wav_path,
                audio_language="en",
                duration_seconds=3.0,
                use_whisper=True,
            )
        self.assertEqual(res["alignment_method"], "faster_whisper")
        self.assertEqual(res["segments"][0]["end_seconds"], 2.8)

    def test_phase5_api_and_phase4_ui_hardening(self) -> None:
        with TestClient(main.app) as client:
            client.post(
                "/register",
                data={
                    "email": "p5@blueledger.sa",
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

            # Verify Phase 4 frontend hardening: polling cleanup + coming soon + Phase 7 labels
            page = client.get("/video-studio")
            self.assertEqual(page.status_code, 200)
            self.assertIn("beforeunload", page.text)
            self.assertIn("pagehide", page.text)
            self.assertIn("visibilitychange", page.text)
            self.assertIn("Animated Video (Motion Graphics)", page.text)
            self.assertIn("Phase 7", page.text)

            voices = client.get("/api/video/voices")
            self.assertEqual(voices.status_code, 200)
            self.assertGreaterEqual(len(voices.json()["voices"]), 5)

            job_resp = client.post(
                "/api/video/jobs",
                json={
                    "model": H3_T2V_MODEL,
                    "generation_mode": "text_to_video",
                    "prompt": "Riyadh corporate tower",
                    "duration": 5,
                    "resolution": "480P",
                    "voiceover_language": "en",
                    "subtitle_language": "ar",
                    "cost_approved": True,
                },
            )
            self.assertEqual(job_resp.status_code, 201)
            job_id = job_resp.json()["job"]["id"]

            fake_tts = MagicMock()

            def _fake_synth(text, voice, dest_path: Path):
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                dest_path.write_bytes(make_wav_bytes(2.0))
                return 2.0, 16000

            fake_tts.synthesize.side_effect = _fake_synth
            with patch("video.router.get_voiceover_provider", return_value=fake_tts):
                vo_resp = client.post(
                    f"/api/video/jobs/{job_id}/voiceover",
                    json={"script": "Trusted financial advisory in Riyadh.", "language": "en"},
                )
            self.assertEqual(vo_resp.status_code, 200)
            self.assertEqual(vo_resp.json()["duration_seconds"], 2.0)

            audio_resp = client.get(f"/api/video/jobs/{job_id}/audio")
            self.assertEqual(audio_resp.status_code, 200)
            self.assertTrue(audio_resp.content.startswith(b"RIFF"))

            sub_resp = client.post(
                f"/api/video/jobs/{job_id}/subtitles",
                json={
                    "subtitle_language": "ar",
                    "script_ar": "استشارات مالية موثوقة في الرياض.",
                    "use_whisper": False,
                },
            )
            self.assertEqual(sub_resp.status_code, 200)
            self.assertIn(RLE, sub_resp.json()["srt"])
            self.assertIn("Dialogue:", sub_resp.json()["ass"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
