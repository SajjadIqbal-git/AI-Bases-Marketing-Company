"""Server-side authenticated token encryption using HMAC-SHA256 + CTR stream."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets


def _derive_keys(secret: str, salt: bytes) -> tuple[bytes, bytes]:
    enc_key = hashlib.sha256(secret.encode("utf-8") + b":enc:" + salt).digest()
    mac_key = hashlib.sha256(secret.encode("utf-8") + b":mac:" + salt).digest()
    return enc_key, mac_key


def _app_secret() -> str:
    return os.getenv("SESSION_SECRET", "").strip() or "postroom-dev-local-token-key"


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(enc_key + nonce + counter.to_bytes(4, "big")).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def encrypt_token(plaintext: str) -> str:
    """Encrypt an OAuth token for server-side SQLite storage."""
    raw = (plaintext or "").encode("utf-8")
    nonce = secrets.token_bytes(16)
    enc_key, mac_key = _derive_keys(_app_secret(), nonce)
    stream = _keystream(enc_key, nonce, len(raw))
    ciphertext = bytes(a ^ b for a, b in zip(raw, stream))
    tag = hmac.new(mac_key, nonce + ciphertext, hashlib.sha256).digest()
    blob = nonce + tag + ciphertext
    return "v1:" + base64.urlsafe_b64encode(blob).decode("ascii")


def decrypt_token(token_enc: str) -> str:
    """Decrypt a stored OAuth token; raises ValueError if tampered or invalid."""
    if not token_enc or not token_enc.startswith("v1:"):
        raise ValueError("Invalid encrypted token format.")
    blob = base64.urlsafe_b64decode(token_enc[3:].encode("ascii"))
    if len(blob) < 48:
        raise ValueError("Truncated encrypted token.")
    nonce, tag, ciphertext = blob[:16], blob[16:48], blob[48:]
    enc_key, mac_key = _derive_keys(_app_secret(), nonce)
    expected = hmac.new(mac_key, nonce + ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise ValueError("Token integrity verification failed.")
    stream = _keystream(enc_key, nonce, len(ciphertext))
    return bytes(a ^ b for a, b in zip(ciphertext, stream)).decode("utf-8")
