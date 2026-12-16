"""In-code version control and database schema version registry for Postroom.

Single source of truth: ``versions/manifest.json``.

Usage:
    from versions import CURRENT_VERSION, CURRENT_SCHEMA_VERSION, list_versions, get_db_version_status
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

VERSIONS_DIR = Path(__file__).resolve().parent
REPO_ROOT = VERSIONS_DIR.parent
MANIFEST_PATH = VERSIONS_DIR / "manifest.json"
DEFAULT_DB_PATH = REPO_ROOT / ".data" / "app.db"


def load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


_MANIFEST = load_manifest()
CURRENT_VERSION: str = str(_MANIFEST.get("current_released_version", "0.0.0"))
PENDING_VERSION: str = str(_MANIFEST.get("pending_version", ""))
CURRENT_SCHEMA_VERSION: int = int(_MANIFEST.get("latest_schema_version", 0))


def list_versions() -> list[dict[str, Any]]:
    return list(load_manifest().get("versions", []))


def get_version(version: str) -> dict[str, Any] | None:
    target = (version or "").strip().lstrip("vV")
    for entry in list_versions():
        if str(entry.get("version", "")).lstrip("vV") == target:
            return entry
    return None


def get_db_version_status(db_path: Path | str | None = None) -> dict[str, Any]:
    """Read-only inspection of the SQLite database against ``versions/manifest.json``."""
    target = Path(db_path) if db_path else DEFAULT_DB_PATH
    if not target.is_file():
        return {
            "exists": False,
            "db_path": str(target),
            "user_version": None,
            "expected_schema_version": CURRENT_SCHEMA_VERSION,
            "detected_app_version": None,
            "tables": [],
            "missing_tables": [],
            "up_to_date": False,
        }

    uri = f"file:{target.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        tables = sorted(
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        )
        user_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()

    table_set = set(tables)
    expected_tables: set[str] = set()
    detected_version = "0.0.0"
    for entry in list_versions():
        added = set(entry.get("db_tables_added") or [])
        if added and added.issubset(table_set):
            detected_version = str(entry["version"])
        elif not added and detected_version != "0.0.0":
            # Schema-unchanged release following the detected table milestone
            continue
        expected_tables.update(added)

    missing_tables = sorted(expected_tables - table_set)
    return {
        "exists": True,
        "db_path": str(target),
        "user_version": user_version,
        "expected_schema_version": CURRENT_SCHEMA_VERSION,
        "detected_schema_milestone": detected_version,
        "tables": tables,
        "missing_tables": missing_tables,
        "up_to_date": len(missing_tables) == 0,
    }


__all__ = [
    "CURRENT_SCHEMA_VERSION",
    "CURRENT_VERSION",
    "DEFAULT_DB_PATH",
    "MANIFEST_PATH",
    "PENDING_VERSION",
    "REPO_ROOT",
    "VERSIONS_DIR",
    "get_db_version_status",
    "get_version",
    "list_versions",
    "load_manifest",
]
