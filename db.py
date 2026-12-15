from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DATA_DIR = Path(__file__).resolve().parent / ".data"
DB_PATH = DATA_DIR / "app.db"
_ready: set[str] = set()

SCHEMA = """
CREATE TABLE IF NOT EXISTS companies (
    id INTEGER PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    company_name TEXT NOT NULL,
    what_they_do TEXT NOT NULL,
    audience TEXT NOT NULL,
    offer TEXT NOT NULL,
    proof TEXT NOT NULL,
    voice TEXT NOT NULL,
    brand_colors TEXT NOT NULL,
    website TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS linkedin_connections (
    company_id INTEGER PRIMARY KEY,
    access_token TEXT NOT NULL,
    member_sub TEXT,
    display_name TEXT,
    email TEXT,
    FOREIGN KEY (company_id) REFERENCES companies(id)
);

CREATE TABLE IF NOT EXISTS oauth_states (
    state TEXT PRIMARY KEY,
    company_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (company_id) REFERENCES companies(id)
);

CREATE TABLE IF NOT EXISTS password_reset_tokens (
    token TEXT PRIMARY KEY,
    company_id INTEGER NOT NULL,
    expires_at TEXT NOT NULL,
    used INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (company_id) REFERENCES companies(id)
);

CREATE TABLE IF NOT EXISTS drafts (
    id INTEGER PRIMARY KEY,
    company_id INTEGER NOT NULL,
    angle TEXT,
    provider TEXT,
    model TEXT,
    captions_json TEXT,
    caption TEXT,
    alt_text TEXT,
    image_path TEXT,
    linkedin_post_id TEXT,
    approved INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (company_id) REFERENCES companies(id)
);

CREATE INDEX IF NOT EXISTS idx_drafts_company ON drafts(company_id, id DESC);

CREATE TABLE IF NOT EXISTS video_jobs (
    id INTEGER PRIMARY KEY,
    company_id INTEGER NOT NULL,
    idempotency_key TEXT,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    generation_mode TEXT NOT NULL,
    prompt TEXT NOT NULL,
    settings_json TEXT NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    actual_cost_usd REAL,
    cost_approved INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    worker_id TEXT,
    claimed_at TEXT,
    provider_request_id TEXT,
    uploaded_urls_json TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    next_retry_at TEXT,
    error_code TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT,
    completed_at TEXT,
    FOREIGN KEY (company_id) REFERENCES companies(id)
);

CREATE INDEX IF NOT EXISTS idx_video_jobs_company ON video_jobs(company_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_video_jobs_status ON video_jobs(status, next_retry_at, id ASC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_video_jobs_idempotency
    ON video_jobs(company_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;

CREATE TABLE IF NOT EXISTS video_assets (
    id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL,
    company_id INTEGER NOT NULL,
    asset_type TEXT NOT NULL,
    storage_key TEXT NOT NULL,
    content_type TEXT NOT NULL,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    sha256 TEXT,
    status TEXT NOT NULL,
    expires_at TEXT,
    delete_attempts INTEGER NOT NULL DEFAULT 0,
    deleted_at TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES video_jobs(id),
    FOREIGN KEY (company_id) REFERENCES companies(id)
);

CREATE INDEX IF NOT EXISTS idx_video_assets_job ON video_assets(job_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_video_assets_status_exp ON video_assets(status, expires_at);

CREATE TABLE IF NOT EXISTS social_connections (
    id INTEGER PRIMARY KEY,
    company_id INTEGER NOT NULL,
    platform TEXT NOT NULL,
    account_id TEXT NOT NULL,
    account_name TEXT,
    access_token_enc TEXT NOT NULL,
    refresh_token_enc TEXT,
    scopes TEXT,
    expires_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (company_id) REFERENCES companies(id),
    UNIQUE(company_id, platform, account_id)
);

CREATE INDEX IF NOT EXISTS idx_social_conn_company ON social_connections(company_id, platform);

CREATE TABLE IF NOT EXISTS video_publications (
    id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL,
    company_id INTEGER NOT NULL,
    platform TEXT NOT NULL,
    idempotency_key TEXT,
    caption TEXT,
    status TEXT NOT NULL,
    platform_post_id TEXT,
    platform_post_url TEXT,
    warnings_json TEXT,
    error_message TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    published_at TEXT,
    FOREIGN KEY (job_id) REFERENCES video_jobs(id),
    FOREIGN KEY (company_id) REFERENCES companies(id)
);

CREATE INDEX IF NOT EXISTS idx_video_pub_job ON video_publications(job_id, platform, id DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_video_pub_idempotency
    ON video_publications(company_id, job_id, platform, idempotency_key)
    WHERE idempotency_key IS NOT NULL;

-- Developer-app credentials for each social platform (one row per app: linkedin, meta, tiktok, x).
-- Entered by a workspace admin on the Platform setup page; the secret is AES-256-GCM encrypted.
CREATE TABLE IF NOT EXISTS platform_apps (
    app TEXT PRIMARY KEY,
    client_id TEXT NOT NULL,
    client_secret_enc TEXT NOT NULL,
    secret_last4 TEXT,
    redirect_uri TEXT,
    extra_json TEXT,
    updated_by INTEGER,
    updated_at TEXT NOT NULL
);

-- OAuth results that need a choice from the user (which Facebook Page / LinkedIn Page to connect).
-- payload_enc holds the candidate accounts *with their tokens*, encrypted; it expires after 30 minutes.
CREATE TABLE IF NOT EXISTS oauth_pending (
    company_id INTEGER NOT NULL,
    app TEXT NOT NULL,
    payload_enc TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (company_id, app),
    FOREIGN KEY (company_id) REFERENCES companies(id)
);
"""

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA foreign_keys = ON")
    key = str(DB_PATH.resolve())
    if key not in _ready:
        # journal_mode is persistent in the database file, so set it once per
        # process. Re-issuing it on every connect needs an exclusive lock and
        # raised "database is locked" under concurrent worker/web traffic.
        journal_mode = os.getenv("SQLITE_JOURNAL_MODE", "WAL").strip().upper()
        if journal_mode in ("WAL", "DELETE", "TRUNCATE", "PERSIST") and str(DB_PATH) != ":memory:":
            try:
                conn.execute(f"PRAGMA journal_mode = {journal_mode}")
            except sqlite3.OperationalError:
                pass  # another connection holds a lock; the mode is already set or will be next start
        conn.executescript(SCHEMA)
        _migrate(conn)
        _ready.add(key)
    return conn


@contextmanager
def session() -> Iterator[sqlite3.Connection]:
    conn = connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with session():
        return None


def _migrate(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(drafts)")}
    migrations = {
        "approved": "ALTER TABLE drafts ADD COLUMN approved INTEGER NOT NULL DEFAULT 0",
        "image_prompt": "ALTER TABLE drafts ADD COLUMN image_prompt TEXT",
        "image_format": "ALTER TABLE drafts ADD COLUMN image_format TEXT",
        "visual_style": "ALTER TABLE drafts ADD COLUMN visual_style TEXT",
        "quality_report_json": "ALTER TABLE drafts ADD COLUMN quality_report_json TEXT",
        "image_key": "ALTER TABLE drafts ADD COLUMN image_key TEXT",
        "image_storage": "ALTER TABLE drafts ADD COLUMN image_storage TEXT",
        "image_status": "ALTER TABLE drafts ADD COLUMN image_status TEXT",
        "image_expires_at": "ALTER TABLE drafts ADD COLUMN image_expires_at TEXT",
        "image_delete_attempts": "ALTER TABLE drafts ADD COLUMN image_delete_attempts INTEGER NOT NULL DEFAULT 0",
        "image_deleted_at": "ALTER TABLE drafts ADD COLUMN image_deleted_at TEXT",
    }
    for col, sql in migrations.items():
        if col not in columns:
            conn.execute(sql)
    _migrate_social(conn)
    _migrate_tenant_foundation(conn)


def _add_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> set[str]:
    """Add missing columns; returns the names that were added."""
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    added: set[str] = set()
    for col, decl in columns.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
            added.add(col)
    return added


def _migrate_social(conn: sqlite3.Connection) -> None:
    # Admin concept: one admin manages the platform apps. On an existing database the oldest company
    # (lowest id) becomes the admin; on a new database the first company to register does (create_company).
    if "is_admin" in _add_columns(conn, "companies", {"is_admin": "INTEGER NOT NULL DEFAULT 0"}):
        conn.execute("UPDATE companies SET is_admin = 1 WHERE id = (SELECT MIN(id) FROM companies)")
    # OAuth state now remembers which platform it belongs to, the PKCE verifier (encrypted), and where
    # to send the user afterwards.
    _add_columns(
        conn,
        "oauth_states",
        {"platform": "TEXT NOT NULL DEFAULT 'linkedin'", "code_verifier_enc": "TEXT", "return_to": "TEXT"},
    )
    # Connection health: 'connected' or 'needs_reconnect' (token refresh failed / token expired).
    _add_columns(
        conn,
        "social_connections",
        {"status": "TEXT NOT NULL DEFAULT 'connected'", "status_message": "TEXT", "refresh_expires_at": "TEXT"},
    )
    _add_columns(
        conn,
        "linkedin_connections",
        {
            "refresh_token": "TEXT",
            "expires_at": "TEXT",
            "refresh_expires_at": "TEXT",
            "scopes": "TEXT",
            "status": "TEXT NOT NULL DEFAULT 'connected'",
            "status_message": "TEXT",
        },
    )


def _company_from_row(row: sqlite3.Row | None, *, include_secret: bool = False) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    if not include_secret:
        data.pop("password_hash", None)
    return data


def create_company(
    *,
    email: str,
    password_hash: str,
    company_name: str,
    what_they_do: str,
    audience: str,
    offer: str,
    proof: str,
    voice: str,
    brand_colors: str,
    website: str,
) -> dict[str, Any]:
    with session() as conn:
        cur = conn.execute(
            """
            INSERT INTO companies (
                email, password_hash, company_name, what_they_do, audience,
                offer, proof, voice, brand_colors, website, created_at, is_admin
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (
                email,
                password_hash,
                company_name,
                what_they_do,
                audience,
                offer,
                proof,
                voice,
                brand_colors,
                website,
                _now(),
            ),
        )
        company_id = int(cur.lastrowid)
    company = get_company(company_id)
    if company is None:
        raise RuntimeError("Company was not saved")
    return company


def get_company(company_id: int) -> dict[str, Any] | None:
    with session() as conn:
        row = conn.execute("SELECT * FROM companies WHERE id = ?", (company_id,)).fetchone()
    return _company_from_row(row)


def get_company_by_email(email: str) -> dict[str, Any] | None:
    with session() as conn:
        row = conn.execute("SELECT * FROM companies WHERE email = ?", (email,)).fetchone()
    return _company_from_row(row, include_secret=True)


def count_companies() -> int:
    with session() as conn:
        row = conn.execute("SELECT COUNT(*) AS total FROM companies").fetchone()
    return int(row["total"]) if row else 0


def update_company(
    company_id: int,
    *,
    company_name: str,
    what_they_do: str,
    audience: str,
    offer: str,
    proof: str,
    voice: str,
    brand_colors: str,
    website: str,
) -> None:
    with session() as conn:
        conn.execute(
            """
            UPDATE companies
            SET company_name = ?, what_they_do = ?, audience = ?, offer = ?,
                proof = ?, voice = ?, brand_colors = ?, website = ?
            WHERE id = ?
            """,
            (
                company_name,
                what_they_do,
                audience,
                offer,
                proof,
                voice,
                brand_colors,
                website,
                company_id,
            ),
        )


def is_admin(company_id: int | None) -> bool:
    if not company_id:
        return False
    with session() as conn:
        row = conn.execute("SELECT is_admin FROM companies WHERE id = ?", (int(company_id),)).fetchone()
    return bool(row and row["is_admin"])


def update_company_password(company_id: int, password_hash: str) -> None:
    with session() as conn:
        conn.execute(
            "UPDATE companies SET password_hash = ? WHERE id = ?",
            (password_hash, company_id),
        )


def create_password_reset_token(token: str, company_id: int, expires_at: str) -> None:
    with session() as conn:
        conn.execute(
            "INSERT INTO password_reset_tokens (token, company_id, expires_at, used, created_at) VALUES (?, ?, ?, 0, ?)",
            (token, company_id, expires_at, _now()),
        )


def get_password_reset_token(token: str) -> dict[str, Any] | None:
    with session() as conn:
        row = conn.execute(
            "SELECT * FROM password_reset_tokens WHERE token = ?",
            (token,),
        ).fetchone()
    return dict(row) if row else None


def mark_password_reset_used(token: str) -> None:
    with session() as conn:
        conn.execute(
            "UPDATE password_reset_tokens SET used = 1 WHERE token = ?",
            (token,),
        )


def save_oauth_state(
    state: str,
    company_id: int,
    *,
    platform: str = "linkedin",
    code_verifier: str | None = None,
    return_to: str | None = None,
) -> None:
    with session() as conn:
        conn.execute(
            """
            INSERT INTO oauth_states (state, company_id, created_at, platform, code_verifier_enc, return_to)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                state,
                company_id,
                _now(),
                platform,
                _encrypt_secret(code_verifier) if code_verifier else None,
                return_to,
            ),
        )


OAUTH_STATE_TTL_SECONDS = 600


def pop_oauth_state(state: str, *, max_age_seconds: int = OAUTH_STATE_TTL_SECONDS) -> int | None:
    """Atomically consume an OAuth state. Expired states (default 10 minutes) are rejected and purged."""
    record = pop_oauth_state_record(state, max_age_seconds=max_age_seconds)
    return int(record["company_id"]) if record else None


def pop_oauth_state_record(state: str, *, max_age_seconds: int = OAUTH_STATE_TTL_SECONDS) -> dict[str, Any] | None:
    """Consume an OAuth state; returns company_id, platform, code_verifier (decrypted) and return_to,
    or None when the state is unknown, already used, or older than max_age_seconds."""
    from datetime import datetime, timezone

    with session() as conn:
        row = conn.execute(
            "SELECT company_id, created_at, platform, code_verifier_enc, return_to FROM oauth_states WHERE state = ?",
            (state,),
        ).fetchone()
        cur = conn.execute("DELETE FROM oauth_states WHERE state = ?", (state,))
        # Opportunistic purge so the table cannot grow without bound.
        try:
            conn.execute(
                "DELETE FROM oauth_states WHERE created_at < datetime('now', ?)",
                (f"-{int(max_age_seconds)} seconds",),
            )
        except Exception:  # noqa: BLE001
            pass
    if row is None or cur.rowcount != 1:
        return None
    try:
        created = datetime.fromisoformat(str(row["created_at"]).replace("Z", "+00:00"))
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        if (datetime.now(timezone.utc) - created).total_seconds() > max_age_seconds:
            return None
    except (TypeError, ValueError):
        return None
    verifier_enc = str(row["code_verifier_enc"] or "")
    return {
        "company_id": int(row["company_id"]),
        "platform": str(row["platform"] or "linkedin"),
        "code_verifier": _decrypt_secret(verifier_enc) if verifier_enc else "",
        "return_to": str(row["return_to"] or ""),
    }


PUBLISH_UNCONFIRMED = "PUBLISH_UNCONFIRMED"


def claim_draft_for_publish(draft_id: int, company_id: int) -> bool:
    """Atomically mark a draft PUBLISHING. Returns False if it is already published or in flight,
    which prevents double posts from double-clicks, resubmits, or concurrent requests.
    Expired/deleted images can't be claimed (the cleanup task may be deleting them right now)."""
    with session() as conn:
        cur = conn.execute(
            """
            UPDATE drafts SET image_status = 'PUBLISHING'
            WHERE id = ? AND company_id = ?
              AND COALESCE(linkedin_post_id, '') = ''
              AND COALESCE(image_status, '') NOT IN ('PUBLISHING', 'EXPIRED', 'DELETED', 'PUBLISH_UNCONFIRMED')
            """,
            (draft_id, company_id),
        )
    return cur.rowcount == 1


def recover_stuck_publishing() -> int:
    """A crash/restart during a LinkedIn publish leaves the draft PUBLISHING forever. We don't know if the
    post went out, so flag it PUBLISH_UNCONFIRMED: the user is asked to check LinkedIn before re-posting."""
    with session() as conn:
        cur = conn.execute(
            "UPDATE drafts SET image_status = ? WHERE image_status = 'PUBLISHING' AND COALESCE(linkedin_post_id, '') = ''",
            (PUBLISH_UNCONFIRMED,),
        )
    return int(cur.rowcount or 0)


def acknowledge_unconfirmed_publish(draft_id: int, company_id: int) -> bool:
    """User has seen the 'check LinkedIn first' warning: allow exactly one more publish attempt."""
    with session() as conn:
        cur = conn.execute(
            "UPDATE drafts SET image_status = 'UPLOADED' WHERE id = ? AND company_id = ? AND image_status = ?",
            (draft_id, company_id, PUBLISH_UNCONFIRMED),
        )
    return cur.rowcount == 1


def _encrypt_secret(value: str) -> str:
    from video.social.crypto import encrypt_token

    return encrypt_token(value)


def _decrypt_secret(value: str) -> str:
    """Decrypt a stored token. Legacy plaintext rows (pre-encryption) are returned as-is."""
    if not value:
        return ""
    if not (value.startswith("v2:") or value.startswith("v1:")):
        return value
    from video.social.crypto import decrypt_token

    try:
        return decrypt_token(value)
    except ValueError:
        # Key rotated / SESSION_SECRET changed: treat as disconnected so the UI asks to reconnect.
        return ""


def save_linkedin(
    company_id: int,
    *,
    access_token: str,
    member_sub: str | None,
    display_name: str | None,
    email: str | None,
    refresh_token: str | None = None,
    expires_at: str | None = None,
    refresh_expires_at: str | None = None,
    scopes: str | None = None,
) -> None:
    with session() as conn:
        conn.execute(
            """
            INSERT INTO linkedin_connections (
                company_id, access_token, member_sub, display_name, email,
                refresh_token, expires_at, refresh_expires_at, scopes, status, status_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'connected', NULL)
            ON CONFLICT(company_id) DO UPDATE SET
                access_token = excluded.access_token,
                member_sub = excluded.member_sub,
                display_name = excluded.display_name,
                email = excluded.email,
                refresh_token = excluded.refresh_token,
                expires_at = excluded.expires_at,
                refresh_expires_at = excluded.refresh_expires_at,
                scopes = excluded.scopes,
                status = 'connected',
                status_message = NULL
            """,
            # Encrypted at rest (AES-256-GCM): a leaked app.db/backup no longer exposes live LinkedIn tokens.
            (
                company_id,
                _encrypt_secret(access_token),
                member_sub,
                display_name,
                email,
                _encrypt_secret(refresh_token) if refresh_token else None,
                expires_at,
                refresh_expires_at,
                scopes,
            ),
        )


def update_linkedin_tokens(
    company_id: int,
    *,
    access_token: str,
    refresh_token: str | None,
    expires_at: str | None,
    refresh_expires_at: str | None = None,
) -> None:
    """Store a refreshed LinkedIn token pair (keeps the old refresh token if none was returned)."""
    with session() as conn:
        conn.execute(
            """
            UPDATE linkedin_connections
            SET access_token = ?, refresh_token = COALESCE(?, refresh_token), expires_at = ?,
                refresh_expires_at = COALESCE(?, refresh_expires_at), status = 'connected', status_message = NULL
            WHERE company_id = ?
            """,
            (
                _encrypt_secret(access_token),
                _encrypt_secret(refresh_token) if refresh_token else None,
                expires_at,
                refresh_expires_at,
                company_id,
            ),
        )


def mark_linkedin_needs_reconnect(company_id: int, message: str) -> None:
    with session() as conn:
        conn.execute(
            "UPDATE linkedin_connections SET status = 'needs_reconnect', status_message = ? WHERE company_id = ?",
            (message[:500], company_id),
        )


def get_linkedin(company_id: int) -> dict[str, Any] | None:
    with session() as conn:
        row = conn.execute(
            "SELECT * FROM linkedin_connections WHERE company_id = ?",
            (company_id,),
        ).fetchone()
    if not row:
        return None
    data = dict(row)
    stored = str(data.get("access_token") or "")
    data["access_token"] = _decrypt_secret(stored)
    data["refresh_token"] = _decrypt_secret(str(data.get("refresh_token") or ""))
    if stored and data["access_token"] and not stored.startswith("v2:"):
        # One-time migration of legacy plaintext / v1 rows to v2 ciphertext.
        try:
            with session() as conn:
                conn.execute(
                    "UPDATE linkedin_connections SET access_token = ? WHERE company_id = ? AND access_token = ?",
                    (_encrypt_secret(data["access_token"]), company_id, stored),
                )
        except sqlite3.Error:
            pass
    return data


def clear_linkedin(company_id: int) -> None:
    with session() as conn:
        conn.execute("DELETE FROM linkedin_connections WHERE company_id = ?", (company_id,))


def latest_draft(company_id: int) -> dict[str, Any] | None:
    with session() as conn:
        row = conn.execute(
            """
            SELECT * FROM drafts
            WHERE company_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (company_id,),
        ).fetchone()
    return _draft_from_row(row)


def list_drafts(company_id: int, limit: int = 25) -> list[dict[str, Any]]:
    with session() as conn:
        rows = conn.execute(
            """
            SELECT * FROM drafts
            WHERE company_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (company_id, max(1, min(100, int(limit)))),
        ).fetchall()
    return [d for r in rows if (d := _draft_from_row(r)) is not None]


def get_draft(draft_id: int, company_id: int) -> dict[str, Any] | None:
    with session() as conn:
        row = conn.execute(
            "SELECT * FROM drafts WHERE id = ? AND company_id = ?",
            (draft_id, company_id),
        ).fetchone()
    return _draft_from_row(row)


def delete_draft(draft_id: int, company_id: int) -> bool:
    """Permanently delete a draft owned by the given company."""
    with session() as conn:
        cur = conn.execute(
            "DELETE FROM drafts WHERE id = ? AND company_id = ?",
            (draft_id, company_id),
        )
    return cur.rowcount == 1


def create_draft(
    *,
    company_id: int,
    angle: str,
    provider: str,
    model: str,
    captions: list[str],
    caption: str,
    alt_text: str,
    image_prompt: str = "",
    image_format: str = "square",
    visual_style: str = "corporate_photography",
) -> dict[str, Any]:
    with session() as conn:
        cur = conn.execute(
            """
            INSERT INTO drafts (
                company_id, angle, provider, model, captions_json, caption,
                alt_text, image_path, linkedin_post_id, created_at,
                image_prompt, image_format, visual_style
            ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?)
            """,
            (
                company_id,
                angle,
                provider,
                model,
                json.dumps(captions),
                caption,
                alt_text,
                _now(),
                image_prompt,
                image_format,
                visual_style,
            ),
        )
        draft_id = int(cur.lastrowid)
    draft = get_draft(draft_id, company_id)
    if draft is None:
        raise RuntimeError("Draft was not saved")
    return draft


def update_draft(
    draft_id: int,
    company_id: int,
    *,
    caption: str | None = None,
    alt_text: str | None = None,
    image_path: str | None = None,
    linkedin_post_id: str | None = None,
    approved: int | None = None,
    image_prompt: str | None = None,
    image_format: str | None = None,
    visual_style: str | None = None,
    quality_report_json: str | None = None,
    image_key: str | None = None,
    image_storage: str | None = None,
    image_status: str | None = None,
    image_expires_at: str | None = None,
) -> None:
    fields: list[str] = []
    values: list[Any] = []
    if caption is not None:
        fields.append("caption = ?")
        values.append(caption)
    if alt_text is not None:
        fields.append("alt_text = ?")
        values.append(alt_text)
    if image_path is not None:
        fields.append("image_path = ?")
        values.append(image_path)
    if linkedin_post_id is not None:
        fields.append("linkedin_post_id = ?")
        values.append(linkedin_post_id)
    if approved is not None:
        fields.append("approved = ?")
        values.append(1 if approved else 0)
    if image_prompt is not None:
        fields.append("image_prompt = ?")
        values.append(image_prompt)
    if image_format is not None:
        fields.append("image_format = ?")
        values.append(image_format)
    if visual_style is not None:
        fields.append("visual_style = ?")
        values.append(visual_style)
    if quality_report_json is not None:
        fields.append("quality_report_json = ?")
        values.append(quality_report_json)
    if image_key is not None:
        fields.append("image_key = ?")
        values.append(image_key)
    if image_storage is not None:
        fields.append("image_storage = ?")
        values.append(image_storage)
    if image_status is not None:
        fields.append("image_status = ?")
        values.append(image_status)
    if image_expires_at is not None:
        fields.append("image_expires_at = ?")
        values.append(image_expires_at)
    if not fields:
        return
    values.extend([draft_id, company_id])
    with session() as conn:
        conn.execute(
            f"UPDATE drafts SET {', '.join(fields)} WHERE id = ? AND company_id = ?",
            values,
        )


def list_expired_image_drafts(now_iso: str, *, max_retries: int = 5) -> list[dict[str, Any]]:
    with session() as conn:
        rows = conn.execute(
            """
            SELECT id, company_id, image_key, image_path, image_status, image_expires_at, image_delete_attempts
            FROM drafts
            WHERE image_expires_at IS NOT NULL
              AND image_expires_at <= ?
              AND COALESCE(image_status, '') NOT IN ('PUBLISHING', 'DELETED')
              AND COALESCE(image_delete_attempts, 0) < ?
              AND (COALESCE(image_key, '') != '' OR COALESCE(image_path, '') != '')
            """,
            (now_iso, max_retries),
        ).fetchall()
    return [dict(row) for row in rows]


def list_active_image_keys() -> set[str]:
    with session() as conn:
        rows = conn.execute(
            """
            SELECT image_key FROM drafts
            WHERE image_key IS NOT NULL
              AND image_key != ''
              AND COALESCE(image_status, '') != 'DELETED'
            """
        ).fetchall()
    return {str(row["image_key"]) for row in rows}


def claim_image_for_expiry(draft_id: int, company_id: int, image_key: str, image_path: str, now_iso: str) -> bool:
    """Atomically move an expired image to EXPIRED, only if it is still expired, not being published,
    and still the same file (the user may have regenerated it since the cleanup query ran)."""
    with session() as conn:
        cur = conn.execute(
            """
            UPDATE drafts SET image_status = 'EXPIRED'
            WHERE id = ? AND company_id = ?
              AND image_expires_at IS NOT NULL AND image_expires_at <= ?
              AND COALESCE(image_status, '') NOT IN ('PUBLISHING', 'DELETED')
              AND COALESCE(image_key, '') = ? AND COALESCE(image_path, '') = ?
            """,
            (draft_id, company_id, now_iso, image_key or "", image_path or ""),
        )
    return cur.rowcount == 1


def mark_image_deleted(draft_id: int, company_id: int) -> None:
    with session() as conn:
        conn.execute(
            """
            UPDATE drafts
            SET image_status = 'DELETED',
                image_path = NULL,
                image_key = NULL,
                image_deleted_at = ?
            WHERE id = ? AND company_id = ? AND image_status = 'EXPIRED'
            """,
            (_now(), draft_id, company_id),
        )


def record_image_delete_failure(draft_id: int, company_id: int) -> None:
    with session() as conn:
        conn.execute(
            """
            UPDATE drafts
            SET image_delete_attempts = COALESCE(image_delete_attempts, 0) + 1
            WHERE id = ? AND company_id = ?
            """,
            (draft_id, company_id),
        )


def _draft_from_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    raw = data.get("captions_json") or "[]"
    try:
        data["captions"] = json.loads(raw)
    except json.JSONDecodeError:
        data["captions"] = []
    raw_report = data.get("quality_report_json") or ""
    try:
        data["quality_report"] = json.loads(raw_report) if raw_report else None
    except json.JSONDecodeError:
        data["quality_report"] = None
    return data


# ------------------------------------------------------------------------------------------
# Multi-tenant creative foundation (additive migration + tenant-isolated CRUD helpers)
# ------------------------------------------------------------------------------------------

TENANT_FOUNDATION_SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY,
    company_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    objective TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (company_id) REFERENCES companies(id),
    UNIQUE (company_id, id)
);
CREATE INDEX IF NOT EXISTS idx_projects_company ON projects(company_id, status, id DESC);

CREATE TABLE IF NOT EXISTS company_brand_assets (
    id INTEGER PRIMARY KEY,
    company_id INTEGER NOT NULL,
    asset_type TEXT NOT NULL,
    label TEXT,
    storage_key TEXT NOT NULL,
    content_type TEXT,
    sha256 TEXT,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (company_id) REFERENCES companies(id)
);
CREATE INDEX IF NOT EXISTS idx_brand_assets_company ON company_brand_assets(company_id, asset_type, is_active);

CREATE TABLE IF NOT EXISTS characters (
    id INTEGER PRIMARY KEY,
    company_id INTEGER NOT NULL,
    project_id INTEGER,
    name TEXT NOT NULL,
    role TEXT,
    gender TEXT,
    cultural_context TEXT,
    personality TEXT,
    voice_config_json TEXT,
    restrictions_json TEXT,
    active_version_id INTEGER,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (company_id) REFERENCES companies(id),
    FOREIGN KEY (company_id, project_id) REFERENCES projects(company_id, id),
    UNIQUE (company_id, id)
);
CREATE INDEX IF NOT EXISTS idx_characters_company ON characters(company_id, project_id, status);

CREATE TABLE IF NOT EXISTS character_versions (
    id INTEGER PRIMARY KEY,
    company_id INTEGER NOT NULL,
    character_id INTEGER NOT NULL,
    version_number INTEGER NOT NULL,
    appearance_description TEXT NOT NULL,
    clothing_json TEXT,
    accessories_json TEXT,
    dialogue_style TEXT,
    approved INTEGER NOT NULL DEFAULT 0,
    approved_at TEXT,
    change_note TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (company_id) REFERENCES companies(id),
    FOREIGN KEY (company_id, character_id) REFERENCES characters(company_id, id),
    UNIQUE (company_id, character_id, version_number),
    UNIQUE (company_id, id)
);
CREATE INDEX IF NOT EXISTS idx_char_versions_char ON character_versions(company_id, character_id, version_number DESC);

CREATE TABLE IF NOT EXISTS character_assets (
    id INTEGER PRIMARY KEY,
    company_id INTEGER NOT NULL,
    character_id INTEGER NOT NULL,
    version_id INTEGER,
    view_type TEXT NOT NULL,
    storage_key TEXT NOT NULL,
    content_type TEXT,
    sha256 TEXT,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    FOREIGN KEY (company_id) REFERENCES companies(id),
    FOREIGN KEY (company_id, character_id) REFERENCES characters(company_id, id),
    FOREIGN KEY (company_id, version_id) REFERENCES character_versions(company_id, id)
);
CREATE INDEX IF NOT EXISTS idx_char_assets_char ON character_assets(company_id, character_id, view_type);

CREATE TABLE IF NOT EXISTS creative_memory (
    id INTEGER PRIMARY KEY,
    company_id INTEGER NOT NULL,
    project_id INTEGER,
    memory_type TEXT NOT NULL,
    memory_key TEXT NOT NULL,
    value_json TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'user',
    source_job_id INTEGER,
    is_approved INTEGER NOT NULL DEFAULT 0,
    is_locked INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (company_id) REFERENCES companies(id),
    FOREIGN KEY (company_id, project_id) REFERENCES projects(company_id, id),
    FOREIGN KEY (source_job_id) REFERENCES video_jobs(id)
);
CREATE INDEX IF NOT EXISTS idx_creative_memory_lookup
    ON creative_memory(company_id, project_id, memory_type, is_locked);
"""


def _migrate_tenant_foundation(conn: sqlite3.Connection) -> None:
    """Safely and idempotently apply additive multi-tenant tables, columns, and BlueLedger seed."""
    conn.executescript(TENANT_FOUNDATION_SCHEMA)
    # Check existing columns before adding nullable project_id to legacy tables.
    _add_columns(conn, "drafts", {"project_id": "INTEGER NULL"})
    _add_columns(conn, "video_jobs", {"project_id": "INTEGER NULL"})
    conn.execute("CREATE INDEX IF NOT EXISTS idx_drafts_project ON drafts(company_id, project_id, id DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_video_jobs_project ON video_jobs(company_id, project_id, id DESC)")

    # Seed the existing BlueLedger logo ONLY for its existing company record (never other tenants).
    logo_rel = "assets/brands/blueledger-logo.png"
    logo_file = Path(__file__).resolve().parent / logo_rel
    if logo_file.is_file():
        row = conn.execute(
            "SELECT id FROM companies WHERE LOWER(company_name) LIKE '%blueledger%' ORDER BY id ASC LIMIT 1"
        ).fetchone()
        if row:
            bl_company_id = int(row["id"])
            existing = conn.execute(
                "SELECT id FROM company_brand_assets WHERE company_id = ? AND asset_type = 'logo' AND is_active = 1 LIMIT 1",
                (bl_company_id,),
            ).fetchone()
            if not existing:
                now = _now()
                conn.execute(
                    """
                    INSERT INTO company_brand_assets (
                        company_id, asset_type, label, storage_key, content_type, is_active, created_at, updated_at
                    ) VALUES (?, 'logo', 'Official BlueLedger Logo', ?, 'image/png', 1, ?, ?)
                    """,
                    (bl_company_id, logo_rel, now, now),
                )


def _assert_project_owned(conn: sqlite3.Connection, company_id: int, project_id: int | None) -> None:
    if project_id is None:
        return
    row = conn.execute(
        "SELECT id FROM projects WHERE id = ? AND company_id = ?",
        (int(project_id), int(company_id)),
    ).fetchone()
    if not row:
        raise ValueError(f"Project {project_id} does not belong to company {company_id}.")


def _assert_character_owned(conn: sqlite3.Connection, company_id: int, character_id: int) -> None:
    row = conn.execute(
        "SELECT id FROM characters WHERE id = ? AND company_id = ?",
        (int(character_id), int(company_id)),
    ).fetchone()
    if not row:
        raise ValueError(f"Character {character_id} does not belong to company {company_id}.")


def _assert_version_owned(conn: sqlite3.Connection, company_id: int, character_id: int, version_id: int | None) -> None:
    if version_id is None:
        return
    row = conn.execute(
        "SELECT id FROM character_versions WHERE id = ? AND character_id = ? AND company_id = ?",
        (int(version_id), int(character_id), int(company_id)),
    ).fetchone()
    if not row:
        raise ValueError(
            f"Character version {version_id} does not belong to character {character_id} and company {company_id}."
        )


def _assert_job_owned(conn: sqlite3.Connection, company_id: int, job_id: int | None) -> None:
    if job_id is None:
        return
    row = conn.execute(
        "SELECT id FROM video_jobs WHERE id = ? AND company_id = ?",
        (int(job_id), int(company_id)),
    ).fetchone()
    if not row:
        raise ValueError(f"Video job {job_id} does not belong to company {company_id}.")


# -- Projects
def create_project(company_id: int, *, name: str, objective: str = "", status: str = "active") -> dict[str, Any]:
    now = _now()
    with session() as conn:
        cur = conn.execute(
            "INSERT INTO projects (company_id, name, objective, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (int(company_id), name.strip(), objective.strip(), status, now, now),
        )
        row = conn.execute("SELECT * FROM projects WHERE id = ? AND company_id = ?", (cur.lastrowid, int(company_id))).fetchone()
    return dict(row)


def get_project(project_id: int, company_id: int) -> dict[str, Any] | None:
    with session() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ? AND company_id = ?", (int(project_id), int(company_id))).fetchone()
    return dict(row) if row else None


def list_projects(company_id: int, *, status: str | None = None) -> list[dict[str, Any]]:
    with session() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM projects WHERE company_id = ? AND status = ? ORDER BY id DESC",
                (int(company_id), status),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM projects WHERE company_id = ? ORDER BY id DESC", (int(company_id),)).fetchall()
    return [dict(r) for r in rows]


def update_project(project_id: int, company_id: int, **fields: Any) -> bool:
    allowed = {"name", "objective", "status"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return False
    updates["updated_at"] = _now()
    cols = ", ".join(f"{k} = ?" for k in updates)
    vals = list(updates.values()) + [int(project_id), int(company_id)]
    with session() as conn:
        cur = conn.execute(f"UPDATE projects SET {cols} WHERE id = ? AND company_id = ?", vals)
    return cur.rowcount > 0


def delete_project(project_id: int, company_id: int) -> bool:
    with session() as conn:
        cur = conn.execute("DELETE FROM projects WHERE id = ? AND company_id = ?", (int(project_id), int(company_id)))
    return cur.rowcount > 0


# -- Company Brand Assets
def add_brand_asset(
    company_id: int,
    *,
    asset_type: str,
    storage_key: str,
    label: str = "",
    content_type: str = "",
    sha256: str | None = None,
    is_active: bool = True,
) -> dict[str, Any]:
    now = _now()
    with session() as conn:
        cur = conn.execute(
            """
            INSERT INTO company_brand_assets (
                company_id, asset_type, label, storage_key, content_type, sha256, is_active, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (int(company_id), asset_type, label, storage_key, content_type, sha256, int(is_active), now, now),
        )
        row = conn.execute(
            "SELECT * FROM company_brand_assets WHERE id = ? AND company_id = ?",
            (cur.lastrowid, int(company_id)),
        ).fetchone()
    return dict(row)


def get_active_brand_asset(company_id: int, asset_type: str = "logo") -> dict[str, Any] | None:
    with session() as conn:
        row = conn.execute(
            """
            SELECT * FROM company_brand_assets
            WHERE company_id = ? AND asset_type = ? AND is_active = 1
            ORDER BY id DESC LIMIT 1
            """,
            (int(company_id), asset_type),
        ).fetchone()
    return dict(row) if row else None


def list_brand_assets(company_id: int, *, asset_type: str | None = None) -> list[dict[str, Any]]:
    with session() as conn:
        if asset_type:
            rows = conn.execute(
                "SELECT * FROM company_brand_assets WHERE company_id = ? AND asset_type = ? ORDER BY id DESC",
                (int(company_id), asset_type),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM company_brand_assets WHERE company_id = ? ORDER BY id DESC",
                (int(company_id),),
            ).fetchall()
    return [dict(r) for r in rows]


def delete_brand_asset(asset_id: int, company_id: int) -> bool:
    with session() as conn:
        cur = conn.execute(
            "DELETE FROM company_brand_assets WHERE id = ? AND company_id = ?",
            (int(asset_id), int(company_id)),
        )
    return cur.rowcount > 0


# -- Characters, Versions & Assets
def create_character(
    company_id: int,
    *,
    name: str,
    project_id: int | None = None,
    role: str = "",
    gender: str = "unspecified",
    cultural_context: str = "neutral",
    personality: str = "",
    voice_config: dict[str, Any] | None = None,
    restrictions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    now = _now()
    with session() as conn:
        _assert_project_owned(conn, company_id, project_id)
        cur = conn.execute(
            """
            INSERT INTO characters (
                company_id, project_id, name, role, gender, cultural_context, personality,
                voice_config_json, restrictions_json, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
            """,
            (
                int(company_id),
                project_id,
                name.strip(),
                role,
                gender,
                cultural_context,
                personality,
                json.dumps(voice_config or {}),
                json.dumps(restrictions or {}),
                now,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM characters WHERE id = ? AND company_id = ?", (cur.lastrowid, int(company_id))).fetchone()
    return dict(row)


def get_character(character_id: int, company_id: int) -> dict[str, Any] | None:
    with session() as conn:
        row = conn.execute("SELECT * FROM characters WHERE id = ? AND company_id = ?", (int(character_id), int(company_id))).fetchone()
    return dict(row) if row else None


def list_characters(company_id: int, *, project_id: int | None = None) -> list[dict[str, Any]]:
    with session() as conn:
        if project_id is not None:
            _assert_project_owned(conn, company_id, project_id)
            rows = conn.execute(
                "SELECT * FROM characters WHERE company_id = ? AND (project_id = ? OR project_id IS NULL) ORDER BY id DESC",
                (int(company_id), int(project_id)),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM characters WHERE company_id = ? ORDER BY id DESC", (int(company_id),)).fetchall()
    return [dict(r) for r in rows]


def update_character(character_id: int, company_id: int, **fields: Any) -> bool:
    allowed = {"name", "role", "gender", "cultural_context", "personality", "status", "project_id", "active_version_id"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if "voice_config" in fields:
        updates["voice_config_json"] = json.dumps(fields["voice_config"] or {})
    if "restrictions" in fields:
        updates["restrictions_json"] = json.dumps(fields["restrictions"] or {})
    if not updates:
        return False
    updates["updated_at"] = _now()
    with session() as conn:
        _assert_character_owned(conn, company_id, character_id)
        if "project_id" in updates:
            _assert_project_owned(conn, company_id, updates["project_id"])
        if "active_version_id" in updates:
            _assert_version_owned(conn, company_id, character_id, updates["active_version_id"])
        cols = ", ".join(f"{k} = ?" for k in updates)
        vals = list(updates.values()) + [int(character_id), int(company_id)]
        cur = conn.execute(f"UPDATE characters SET {cols} WHERE id = ? AND company_id = ?", vals)
    return cur.rowcount > 0


def delete_character(character_id: int, company_id: int) -> bool:
    with session() as conn:
        cur = conn.execute("DELETE FROM characters WHERE id = ? AND company_id = ?", (int(character_id), int(company_id)))
    return cur.rowcount > 0


def create_character_version(
    company_id: int,
    character_id: int,
    *,
    appearance_description: str,
    clothing: dict[str, Any] | None = None,
    accessories: dict[str, Any] | None = None,
    dialogue_style: str = "",
    change_note: str = "",
    approve: bool = False,
) -> dict[str, Any]:
    now = _now()
    with session() as conn:
        _assert_character_owned(conn, company_id, character_id)
        max_v = conn.execute(
            "SELECT COALESCE(MAX(version_number), 0) FROM character_versions WHERE company_id = ? AND character_id = ?",
            (int(company_id), int(character_id)),
        ).fetchone()[0]
        next_v = int(max_v) + 1
        cur = conn.execute(
            """
            INSERT INTO character_versions (
                company_id, character_id, version_number, appearance_description, clothing_json,
                accessories_json, dialogue_style, approved, approved_at, change_note, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(company_id),
                int(character_id),
                next_v,
                appearance_description.strip(),
                json.dumps(clothing or {}),
                json.dumps(accessories or {}),
                dialogue_style,
                int(approve),
                now if approve else None,
                change_note,
                now,
            ),
        )
        ver_id = int(cur.lastrowid)
        if approve:
            conn.execute(
                "UPDATE characters SET active_version_id = ?, updated_at = ? WHERE id = ? AND company_id = ?",
                (ver_id, now, int(character_id), int(company_id)),
            )
        row = conn.execute(
            "SELECT * FROM character_versions WHERE id = ? AND company_id = ?",
            (ver_id, int(company_id)),
        ).fetchone()
    return dict(row)


def approve_character_version(company_id: int, character_id: int, version_id: int) -> bool:
    """Approve a version and set characters.active_version_id only if same company AND character."""
    now = _now()
    with session() as conn:
        _assert_character_owned(conn, company_id, character_id)
        _assert_version_owned(conn, company_id, character_id, version_id)
        conn.execute(
            "UPDATE character_versions SET approved = 1, approved_at = ? WHERE id = ? AND character_id = ? AND company_id = ?",
            (now, int(version_id), int(character_id), int(company_id)),
        )
        cur = conn.execute(
            "UPDATE characters SET active_version_id = ?, updated_at = ? WHERE id = ? AND company_id = ?",
            (int(version_id), now, int(character_id), int(company_id)),
        )
    return cur.rowcount > 0


def list_character_versions(company_id: int, character_id: int) -> list[dict[str, Any]]:
    with session() as conn:
        _assert_character_owned(conn, company_id, character_id)
        rows = conn.execute(
            "SELECT * FROM character_versions WHERE company_id = ? AND character_id = ? ORDER BY version_number DESC",
            (int(company_id), int(character_id)),
        ).fetchall()
    return [dict(r) for r in rows]


def add_character_asset(
    company_id: int,
    character_id: int,
    *,
    view_type: str,
    storage_key: str,
    version_id: int | None = None,
    content_type: str = "",
    sha256: str | None = None,
) -> dict[str, Any]:
    now = _now()
    with session() as conn:
        _assert_character_owned(conn, company_id, character_id)
        _assert_version_owned(conn, company_id, character_id, version_id)
        cur = conn.execute(
            """
            INSERT INTO character_assets (
                company_id, character_id, version_id, view_type, storage_key, content_type, sha256, is_active, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (int(company_id), int(character_id), version_id, view_type, storage_key, content_type, sha256, now),
        )
        row = conn.execute(
            "SELECT * FROM character_assets WHERE id = ? AND company_id = ?",
            (cur.lastrowid, int(company_id)),
        ).fetchone()
    return dict(row)


def list_character_assets(company_id: int, character_id: int) -> list[dict[str, Any]]:
    with session() as conn:
        _assert_character_owned(conn, company_id, character_id)
        rows = conn.execute(
            "SELECT * FROM character_assets WHERE company_id = ? AND character_id = ? AND is_active = 1 ORDER BY id DESC",
            (int(company_id), int(character_id)),
        ).fetchall()
    return [dict(r) for r in rows]


def delete_character_asset(asset_id: int, company_id: int) -> bool:
    with session() as conn:
        cur = conn.execute(
            "DELETE FROM character_assets WHERE id = ? AND company_id = ?",
            (int(asset_id), int(company_id)),
        )
    return cur.rowcount > 0


# -- Creative Memory (Generation > Project > Brand)
def upsert_creative_memory(
    company_id: int,
    *,
    memory_type: str,
    memory_key: str,
    value: Any,
    project_id: int | None = None,
    source: str = "user",
    source_job_id: int | None = None,
    is_approved: bool = False,
    is_locked: bool = False,
) -> dict[str, Any]:
    now = _now()
    val_json = json.dumps(value)
    with session() as conn:
        _assert_project_owned(conn, company_id, project_id)
        _assert_job_owned(conn, company_id, source_job_id)
        if project_id is None:
            existing = conn.execute(
                """
                SELECT id FROM creative_memory
                WHERE company_id = ? AND project_id IS NULL AND memory_type = ? AND memory_key = ?
                """,
                (int(company_id), memory_type, memory_key),
            ).fetchone()
        else:
            existing = conn.execute(
                """
                SELECT id FROM creative_memory
                WHERE company_id = ? AND project_id = ? AND memory_type = ? AND memory_key = ?
                """,
                (int(company_id), int(project_id), memory_type, memory_key),
            ).fetchone()
        if existing:
            mem_id = int(existing["id"])
            conn.execute(
                """
                UPDATE creative_memory
                SET value_json = ?, source = ?, source_job_id = ?, is_approved = ?, is_locked = ?, updated_at = ?
                WHERE id = ? AND company_id = ?
                """,
                (val_json, source, source_job_id, int(is_approved), int(is_locked), now, mem_id, int(company_id)),
            )
        else:
            cur = conn.execute(
                """
                INSERT INTO creative_memory (
                    company_id, project_id, memory_type, memory_key, value_json,
                    source, source_job_id, is_approved, is_locked, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(company_id),
                    project_id,
                    memory_type,
                    memory_key,
                    val_json,
                    source,
                    source_job_id,
                    int(is_approved),
                    int(is_locked),
                    now,
                    now,
                ),
            )
            mem_id = int(cur.lastrowid)
        row = conn.execute("SELECT * FROM creative_memory WHERE id = ? AND company_id = ?", (mem_id, int(company_id))).fetchone()
    return dict(row)


def list_creative_memory(company_id: int, *, project_id: int | None = None, memory_type: str | None = None) -> list[dict[str, Any]]:
    with session() as conn:
        clauses = ["company_id = ?"]
        params: list[Any] = [int(company_id)]
        if project_id is not None:
            _assert_project_owned(conn, company_id, project_id)
            clauses.append("project_id = ?")
            params.append(int(project_id))
        else:
            clauses.append("project_id IS NULL")
        if memory_type:
            clauses.append("memory_type = ?")
            params.append(memory_type)
        rows = conn.execute(
            f"SELECT * FROM creative_memory WHERE {' AND '.join(clauses)} ORDER BY id DESC",
            params,
        ).fetchall()
    return [dict(r) for r in rows]


def delete_creative_memory(memory_id: int, company_id: int) -> bool:
    with session() as conn:
        cur = conn.execute("DELETE FROM creative_memory WHERE id = ? AND company_id = ?", (int(memory_id), int(company_id)))
    return cur.rowcount > 0


def resolve_effective_memory(
    company_id: int,
    *,
    project_id: int | None = None,
    generation_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge creative memory with strict precedence: Generation > Project > Brand."""
    merged: dict[str, Any] = {}
    for row in list_creative_memory(company_id, project_id=None):
        merged[row["memory_key"]] = json.loads(row["value_json"])
    if project_id is not None:
        for row in list_creative_memory(company_id, project_id=project_id):
            merged[row["memory_key"]] = json.loads(row["value_json"])
    for key, val in (generation_overrides or {}).items():
        merged[key] = val
    return merged
