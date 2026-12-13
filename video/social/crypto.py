"""Authenticated server-side OAuth token encryption using AES-256-GCM."""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os
import secrets

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

logger = logging.getLogger("postroom.video.social.crypto")

_V2_AAD = b"postroom.social_token.v2"


def _key_material() -> str:
    dedicated = os.getenv("TOKEN_ENCRYPTION_KEY", "").strip()
    if dedicated:
        return dedicated
    session_secret = os.getenv("SESSION_SECRET", "").strip()
    if session_secret:
        return session_secret
    if os.getenv("APP_ENV", "").strip().lower() == "production":
        # The dev fallback is a constant string in this repo: anyone could decrypt stored tokens with it.
        raise RuntimeError("Set TOKEN_ENCRYPTION_KEY (or SESSION_SECRET) before storing OAuth tokens in production.")
    logger.warning(
        "TOKEN_ENCRYPTION_KEY and SESSION_SECRET are unset; using ephemeral dev fallback key."
    )
    return "postroom-dev-local-token-key"


def _derive_aes256_key() -> bytes:
    ikm = _key_material().encode("utf-8")
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=b"postroom-oauth-token-salt-v2",
        info=b"aes-256-gcm-token-encryption",
    )
    return hkdf.derive(ikm)


def encrypt_token(plaintext: str) -> str:
    """Encrypt an OAuth token with AES-256-GCM and a unique 96-bit random nonce."""
    raw = (plaintext or "").encode("utf-8")
    nonce = secrets.token_bytes(12)
    aesgcm = AESGCM(_derive_aes256_key())
    ct_and_tag = aesgcm.encrypt(nonce, raw, _V2_AAD)
    return "v2:" + base64.urlsafe_b64encode(nonce + ct_and_tag).decode("ascii")


def needs_reencryption(token_enc: str) -> bool:
    return bool(token_enc and token_enc.startswith("v1:"))


def _decrypt_v1_legacy(token_enc: str) -> str:
    """Backward-compatible reader for legacy v1 HMAC+CTR tokens during migration."""
    secret = os.getenv("SESSION_SECRET", "").strip() or "postroom-dev-local-token-key"
    blob = base64.urlsafe_b64decode(token_enc[3:].encode("ascii"))
    if len(blob) < 48:
        raise ValueError("Truncated legacy encrypted token.")
    nonce, tag, ciphertext = blob[:16], blob[16:48], blob[48:]
    enc_key = hashlib.sha256(secret.encode("utf-8") + b":enc:" + nonce).digest()
    mac_key = hashlib.sha256(secret.encode("utf-8") + b":mac:" + nonce).digest()
    expected = hmac.new(mac_key, nonce + ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise ValueError("Legacy token integrity verification failed.")
    out = bytearray()
    counter = 0
    while len(out) < len(ciphertext):
        out.extend(hashlib.sha256(enc_key + nonce + counter.to_bytes(4, "big")).digest())
        counter += 1
    return bytes(a ^ b for a, b in zip(ciphertext, out[: len(ciphertext)])).decode("utf-8")


def decrypt_token(token_enc: str) -> str:
    """Decrypt an AES-256-GCM (v2) or legacy (v1) encrypted OAuth token."""
    if not token_enc:
        raise ValueError("Empty encrypted token.")
    if token_enc.startswith("v2:"):
        blob = base64.urlsafe_b64decode(token_enc[3:].encode("ascii"))
        if len(blob) < 28:  # 12-byte nonce + 16-byte GCM tag
            raise ValueError("Truncated v2 encrypted token.")
        nonce, ct_and_tag = blob[:12], blob[12:]
        aesgcm = AESGCM(_derive_aes256_key())
        try:
            raw = aesgcm.decrypt(nonce, ct_and_tag, _V2_AAD)
        except InvalidTag as exc:
            raise ValueError("Token authentication tag verification failed.") from exc
        return raw.decode("utf-8")
    if token_enc.startswith("v1:"):
        return _decrypt_v1_legacy(token_enc)
    raise ValueError("Unsupported encrypted token format.")
