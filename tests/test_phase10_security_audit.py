"""Phase 10 security audit, AES-256-GCM migration, SSRF/CSRF, and health checks."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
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
from video import jobs, storage
from video.providers.fal_provider import H3_T2V_MODEL
from video.social.crypto import decrypt_token, encrypt_token, needs_reencryption
from video.social.service import _get_platform_credentials

FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64


def _make_legacy_v1_token(plaintext: str, secret: str) -> str:
    raw = plaintext.encode("utf-8")
    nonce = secrets.token_bytes(16)
    enc_key = hashlib.sha256(secret.encode("utf-8") + b":enc:" + nonce).digest()
    mac_key = hashlib.sha256(secret.encode("utf-8") + b":mac:" + nonce).digest()
    out = bytearray()
    counter = 0
    while len(out) < len(raw):
        out.extend(hashlib.sha256(enc_key + nonce + counter.to_bytes(4, "big")).digest())
        counter += 1
    ct = bytes(a ^ b for a, b in zip(raw, out[: len(raw)]))
    tag = hmac.new(mac_key, nonce + ct, hashlib.sha256).digest()
    return "v1:" + base64.urlsafe_b64encode(nonce + tag + ct).decode("ascii")


class TestPhase10SecurityAudit(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.orig_data_dir = db.DATA_DIR
        self.orig_db_path = db.DB_PATH
        self.orig_ready = set(db._ready)
        self.orig_temp_video = os.environ.get("TEMP_VIDEO_DIR")
        self.orig_tok_key = os.environ.get("TOKEN_ENCRYPTION_KEY")
        self.orig_sess = os.environ.get("SESSION_SECRET")

        db.DATA_DIR = self.tmp_path / "data"
        db.DB_PATH = db.DATA_DIR / "phase10_test.db"
        db._ready.clear()
        os.environ["TEMP_VIDEO_DIR"] = str(self.tmp_path / "temp_videos")
        os.environ["TOKEN_ENCRYPTION_KEY"] = "dedicated-32-byte-token-encryption-key-material"
        os.environ["SESSION_SECRET"] = "test-session-secret-separate"
        db.init_db()

    def tearDown(self) -> None:
        db.DATA_DIR = self.orig_data_dir
        db.DB_PATH = self.orig_db_path
        db._ready.clear()
        db._ready.update(self.orig_ready)
        for key, orig in (
            ("TEMP_VIDEO_DIR", self.orig_temp_video),
            ("TOKEN_ENCRYPTION_KEY", self.orig_tok_key),
            ("SESSION_SECRET", self.orig_sess),
        ):
            if orig is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = orig
        self._tmp.cleanup()

    def test_aes256_gcm_uniqueness_and_legacy_v1_migration(self) -> None:
        c1 = encrypt_token("my-secret-token")
        c2 = encrypt_token("my-secret-token")
        self.assertTrue(c1.startswith("v2:") and c2.startswith("v2:"))
        self.assertNotEqual(c1, c2)  # unique 96-bit random nonces
        self.assertEqual(decrypt_token(c1), "my-secret-token")
        self.assertFalse(needs_reencryption(c1))

        # Legacy v1 token transparently upgrades to v2 on read
        comp = db.create_company(
            email="sec@blueledger.sa",
            password_hash="h",
            company_name="Security Co",
            what_they_do="Audit",
            audience="CFOs",
            offer="Audit",
            proof="10",
            voice="Clear",
            brand_colors="Navy",
            website="https://sec.sa",
        )
        v1_enc = _make_legacy_v1_token("legacy-oauth-secret", os.environ["SESSION_SECRET"])
        self.assertTrue(needs_reencryption(v1_enc))
        with db.session() as conn:
            conn.execute(
                """
                INSERT INTO social_connections (
                    company_id, platform, account_id, account_name, access_token_enc,
                    created_at, updated_at
                ) VALUES (?, 'facebook_page', 'pg-1', 'Page', ?, '2026-01-01', '2026-01-01')
                """,
                (comp["id"], v1_enc),
            )
        acct_id, plain = _get_platform_credentials(comp["id"], "facebook_page")
        self.assertEqual(acct_id, "pg-1")
        self.assertEqual(plain, "legacy-oauth-secret")
        with db.session() as conn:
            row = conn.execute(
                "SELECT access_token_enc FROM social_connections WHERE company_id = ?",
                (comp["id"],),
            ).fetchone()
        self.assertTrue(str(row["access_token_enc"]).startswith("v2:"))

    def test_ssrf_csrf_and_health_checks(self) -> None:
        with TestClient(main.app) as client:
            h = client.get("/health")
            self.assertEqual(h.status_code, 200)
            hb = h.json()
            self.assertEqual(hb["status"], "ok")
            self.assertTrue(hb["video_cleanup_task_running"])
            self.assertIn("ffmpeg_available", hb)

            client.post(
                "/register",
                data={
                    "email": "p10@blueledger.sa",
                    "password": "Password123!",
                    "company_name": "BlueLedger Advisory & CPAs",
                    "what_they_do": "Audit",
                    "audience": "CFOs",
                    "offer": "Audit",
                    "proof": "100+",
                    "voice": "Clear",
                    "brand_colors": "Navy",
                },
            )

            # Cross-origin POST rejected (CSRF guard)
            csrf = client.post(
                "/api/video/jobs",
                headers={"Origin": "https://evil-attacker.example"},
                json={
                    "model": H3_T2V_MODEL,
                    "generation_mode": "text_to_video",
                    "prompt": "Riyadh KAFD tower",
                    "duration": 5,
                    "resolution": "480P",
                    "cost_approved": True,
                },
            )
            self.assertEqual(csrf.status_code, 403)

            # Create valid completed job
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
            comp = db.get_company_by_email("p10@blueledger.sa")
            vstorage = storage.get_video_storage()
            vkey, _ = vstorage.asset_path(job_id, "output.mp4")
            vstorage.put_bytes(vkey, FAKE_MP4)
            jobs.create_video_asset(
                job_id=job_id,
                company_id=comp["id"],
                asset_type="video",
                storage_key=vkey,
                content_type="video/mp4",
                size_bytes=len(FAKE_MP4),
                sha256="abc",
            )
            jobs.mark_completed(job_id)

            # SSRF URLs rejected on publish-check
            for bad_url in (
                "http://example.com/v.mp4",
                "https://127.0.0.1/v.mp4",
                "https://localhost/v.mp4",
                "https://169.254.169.254/latest/meta-data/",
                "https://192.168.1.50/v.mp4",
            ):
                r = client.post(
                    f"/api/video/jobs/{job_id}/publish-check",
                    json={"platforms": ["instagram_reels"], "public_video_url": bad_url},
                )
                self.assertEqual(r.status_code, 400, f"Expected 400 for {bad_url}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
