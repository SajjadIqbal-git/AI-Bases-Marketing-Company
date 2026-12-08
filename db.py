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
"""

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA foreign_keys = ON")
    journal_mode = os.getenv("SQLITE_JOURNAL_MODE", "WAL").strip().upper()
    if journal_mode in ("WAL", "DELETE", "TRUNCATE", "PERSIST") and str(DB_PATH) != ":memory:":
        conn.execute(f"PRAGMA journal_mode = {journal_mode}")
    key = str(DB_PATH.resolve())
    if key not in _ready:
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
                offer, proof, voice, brand_colors, website, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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


def save_oauth_state(state: str, company_id: int) -> None:
    with session() as conn:
        conn.execute(
            "INSERT INTO oauth_states (state, company_id, created_at) VALUES (?, ?, ?)",
            (state, company_id, _now()),
        )


def pop_oauth_state(state: str) -> int | None:
    with session() as conn:
        row = conn.execute(
            "SELECT company_id FROM oauth_states WHERE state = ?",
            (state,),
        ).fetchone()
        conn.execute("DELETE FROM oauth_states WHERE state = ?", (state,))
    if row is None:
        return None
    return int(row["company_id"])


def save_linkedin(
    company_id: int,
    *,
    access_token: str,
    member_sub: str | None,
    display_name: str | None,
    email: str | None,
) -> None:
    with session() as conn:
        conn.execute(
            """
            INSERT INTO linkedin_connections (
                company_id, access_token, member_sub, display_name, email
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(company_id) DO UPDATE SET
                access_token = excluded.access_token,
                member_sub = excluded.member_sub,
                display_name = excluded.display_name,
                email = excluded.email
            """,
            (company_id, access_token, member_sub, display_name, email),
        )


def get_linkedin(company_id: int) -> dict[str, Any] | None:
    with session() as conn:
        row = conn.execute(
            "SELECT * FROM linkedin_connections WHERE company_id = ?",
            (company_id,),
        ).fetchone()
    return dict(row) if row else None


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


def get_draft(draft_id: int, company_id: int) -> dict[str, Any] | None:
    with session() as conn:
        row = conn.execute(
            "SELECT * FROM drafts WHERE id = ? AND company_id = ?",
            (draft_id, company_id),
        ).fetchone()
    return _draft_from_row(row)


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


def mark_image_deleted(draft_id: int, company_id: int) -> None:
    with session() as conn:
        conn.execute(
            """
            UPDATE drafts
            SET image_status = 'DELETED',
                image_path = NULL,
                image_key = NULL,
                image_deleted_at = ?
            WHERE id = ? AND company_id = ?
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
