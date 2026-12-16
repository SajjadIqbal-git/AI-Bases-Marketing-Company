"""CLI helper to inspect Postroom version history, DB schema status, and regenerate VERSION_HISTORY.pdf.

Usage:
    .\\venv\\Scripts\\python.exe -m versions.check
    .\\venv\\Scripts\\python.exe -m versions.check --pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

from versions import CURRENT_SCHEMA_VERSION, CURRENT_VERSION, PENDING_VERSION, get_db_version_status, list_versions
from versions.generate_pdf import generate_pdf


def main() -> int:
    parser = argparse.ArgumentParser(description="Postroom version & DB schema status checker")
    parser.add_argument("--pdf", action="store_true", help="Regenerate VERSION_HISTORY.pdf in the project root")
    parser.add_argument("--db", type=str, default="", help="Optional path to SQLite DB (read-only check)")
    args = parser.parse_args()

    print(f"Postroom Version: v{CURRENT_VERSION} (pending: v{PENDING_VERSION}) | Expected DB Schema: v{CURRENT_SCHEMA_VERSION}")
    print("-" * 88)
    for v in list_versions():
        tables = ", ".join(v.get("db_tables_added") or []) or "-"
        print(f"v{v['version']:<6} | S{v['schema_version']} | {v['date_range']:<23} | {v['status']:<30} | {v['title']}")
        if tables != "-":
            print(f"         DB tables added: {tables}")
    print("-" * 88)

    db_status = get_db_version_status(Path(args.db) if args.db else None)
    if db_status["exists"]:
        state = "UP TO DATE" if db_status["up_to_date"] else "MISSING TABLES"
        print(
            f"DB Check [{state}]: {db_status['db_path']} | "
            f"tables={len(db_status['tables'])} | milestone=v{db_status['detected_schema_milestone']} | "
            f"missing={db_status['missing_tables']}"
        )
    else:
        print(f"DB Check: file not found at {db_status['db_path']}")

    if args.pdf:
        pdf_path = generate_pdf()
        print(f"PDF generated: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
