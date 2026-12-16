"""Generate VERSION_HISTORY.pdf in the project root from versions/manifest.json.

Uses the already-installed Microsoft Edge or Google Chrome headless print-to-pdf
engine so no extra Python packages are required.
"""

from __future__ import annotations

import html
import subprocess
import tempfile
from pathlib import Path

from versions import REPO_ROOT, get_db_version_status, load_manifest

DEFAULT_PDF_PATH = REPO_ROOT / "VERSION_HISTORY.pdf"

_BROWSER_CANDIDATES = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
)


def _find_browser() -> Path:
    for candidate in _BROWSER_CANDIDATES:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Microsoft Edge or Google Chrome was not found for PDF generation.")


def _esc(val: object) -> str:
    return html.escape(str(val or ""))


def _status_badge(status: str) -> str:
    low = (status or "").lower()
    if "pending" in low:
        cls = "badge-pending"
    elif "current" in low or "deployed" in low:
        cls = "badge-live"
    elif "released" in low:
        cls = "badge-ok"
    else:
        cls = "badge-muted"
    return f'<span class="badge {cls}">{_esc(status)}</span>'


def build_html() -> str:
    manifest = load_manifest()
    db_status = get_db_version_status()
    versions = manifest.get("versions", [])

    summary_rows = []
    detail_cards = []
    for v in versions:
        ver = _esc(v.get("version"))
        title = _esc(v.get("title"))
        date_range = _esc(v.get("date_range"))
        commits = _esc(v.get("commits"))
        status = _status_badge(v.get("status", ""))
        schema_v = _esc(v.get("schema_version"))
        platforms = ", ".join(_esc(p) for p in v.get("platforms", []))
        media = ", ".join(_esc(m) for m in v.get("media_types", []))
        tables = v.get("db_tables_added") or []
        tables_html = (
            ", ".join(f"<code>{_esc(t)}</code>" for t in tables)
            if tables
            else '<span class="muted">No new tables (schema unchanged)</span>'
        )
        highlights_html = "".join(f"<li>{_esc(h)}</li>" for h in v.get("highlights", []))
        mig_note = _esc(v.get("migration_notes", ""))

        summary_rows.append(
            f"""
            <tr>
              <td class="nowrap"><strong>v{ver}</strong></td>
              <td>{title}</td>
              <td class="nowrap">{date_range}</td>
              <td class="nowrap"><code>{commits}</code></td>
              <td class="center">S{schema_v}</td>
              <td>{status}</td>
            </tr>
            """
        )

        detail_cards.append(
            f"""
            <section class="card">
              <div class="card-header">
                <div>
                  <span class="ver-pill">v{ver}</span>
                  <span class="card-title">{title}</span>
                </div>
                <div>{status}</div>
              </div>
              <div class="meta-grid">
                <div><span class="meta-label">Date:</span> {date_range}</div>
                <div><span class="meta-label">Commits:</span> <code>{commits}</code></div>
                <div><span class="meta-label">DB Schema:</span> v{schema_v}</div>
                <div><span class="meta-label">Platforms:</span> {platforms}</div>
              </div>
              <div class="meta-row"><span class="meta-label">Media Capabilities:</span> {media}</div>
              <ul class="highlights">{highlights_html}</ul>
              <div class="migration-box">
                <div><span class="meta-label">DB Tables Added:</span> {tables_html}</div>
                <div style="margin-top:4px;"><span class="meta-label">Migration / Deploy Note:</span> {mig_note}</div>
              </div>
            </section>
            """
        )

    db_state_label = "UP TO DATE" if db_status.get("up_to_date") else "NEEDS CHECK"
    db_state_cls = "badge-live" if db_status.get("up_to_date") else "badge-pending"
    missing_html = (
        ", ".join(f"<code>{_esc(t)}</code>" for t in db_status.get("missing_tables", []))
        if db_status.get("missing_tables")
        else "None — all tracked tables present"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Postroom — Version Control &amp; Release History</title>
<style>
  @page {{
    size: A4;
    margin: 14mm 12mm 14mm 12mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", Arial, sans-serif;
    color: #0f2537;
    margin: 0;
    padding: 0;
    font-size: 9.5pt;
    line-height: 1.45;
  }}
  .hero {{
    background: linear-gradient(135deg, #0b2436 0%, #0f4c5c 100%);
    color: #ffffff;
    padding: 22px 24px;
    border-radius: 10px;
    margin-bottom: 16px;
  }}
  .hero h1 {{
    margin: 0 0 4px 0;
    font-size: 20pt;
    letter-spacing: -0.01em;
  }}
  .hero p {{
    margin: 0;
    color: #d6eef2;
    font-size: 9.8pt;
  }}
  .hero-stats {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-top: 14px;
  }}
  .stat {{
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 7px;
    padding: 8px 10px;
  }}
  .stat-label {{
    font-size: 7.5pt;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #bde4eb;
  }}
  .stat-val {{
    font-size: 11.5pt;
    font-weight: 700;
    margin-top: 2px;
  }}
  h2 {{
    font-size: 12.5pt;
    color: #0b2436;
    border-bottom: 2px solid #0f4c5c;
    padding-bottom: 4px;
    margin: 18px 0 10px 0;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.9pt;
    margin-bottom: 10px;
  }}
  th {{
    background: #0b2436;
    color: #ffffff;
    text-align: left;
    padding: 7px 8px;
    font-weight: 600;
  }}
  td {{
    border-bottom: 1px solid #d9e4ec;
    padding: 4.5px 6px;
    vertical-align: top;
  }}
  tr {{ page-break-inside: avoid; }}
  .section-block {{ page-break-inside: avoid; }}
  tr:nth-child(even) td {{ background: #f6fafc; }}
  .nowrap {{ white-space: nowrap; }}
  .center {{ text-align: center; }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8pt;
    background: #edf3f7;
    color: #0b2436;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  .badge {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 7.5pt;
    font-weight: 600;
    white-space: nowrap;
  }}
  .badge-live {{ background: #d6f5ec; color: #065f46; }}
  .badge-ok {{ background: #e0f2fe; color: #075985; }}
  .badge-pending {{ background: #fef3c7; color: #92400e; }}
  .badge-muted {{ background: #e5e7eb; color: #374151; }}
  .card {{
    border: 1px solid #cfdce6;
    border-radius: 8px;
    padding: 11px 13px;
    margin-bottom: 11px;
    page-break-inside: avoid;
    background: #ffffff;
  }}
  .card-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
  }}
  .ver-pill {{
    display: inline-block;
    background: #0f4c5c;
    color: #ffffff;
    font-weight: 700;
    font-size: 8.8pt;
    padding: 2px 8px;
    border-radius: 4px;
    margin-right: 6px;
  }}
  .card-title {{
    font-size: 10.5pt;
    font-weight: 700;
    color: #0b2436;
  }}
  .meta-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 3px 14px;
    font-size: 8.4pt;
    color: #334e68;
    margin-bottom: 3px;
  }}
  .meta-row {{
    font-size: 8.4pt;
    color: #334e68;
    margin-bottom: 5px;
  }}
  .meta-label {{ font-weight: 700; color: #0b2436; }}
  ul.highlights {{
    margin: 4px 0 8px 18px;
    padding: 0;
    font-size: 8.6pt;
  }}
  ul.highlights li {{ margin-bottom: 2px; }}
  .migration-box {{
    background: #f2f7fa;
    border-left: 3px solid #0f4c5c;
    padding: 6px 9px;
    border-radius: 0 4px 4px 0;
    font-size: 8.2pt;
    color: #243b53;
  }}
  .muted {{ color: #6b7f90; font-style: italic; }}
  .checklist {{
    background: #f6fafc;
    border: 1px solid #cfdce6;
    border-radius: 8px;
    padding: 10px 14px;
    page-break-inside: avoid;
    font-size: 8.6pt;
  }}
  .checklist ol {{ margin: 4px 0 0 18px; padding: 0; }}
  .checklist li {{ margin-bottom: 3px; }}
  .footer {{
    margin-top: 14px;
    font-size: 7.6pt;
    color: #6b7f90;
    text-align: center;
    border-top: 1px solid #d9e4ec;
    padding-top: 6px;
  }}
</style>
</head>
<body>
  <div class="hero">
    <h1>Postroom — Version Control &amp; Release History</h1>
    <p>{_esc(manifest.get("project"))} &nbsp;|&nbsp; Generated from <code>versions/manifest.json</code></p>
    <div class="hero-stats">
      <div class="stat">
        <div class="stat-label">Released Version</div>
        <div class="stat-val">v{_esc(manifest.get("current_released_version"))}</div>
      </div>
      <div class="stat">
        <div class="stat-label">Pending Local</div>
        <div class="stat-val">v{_esc(manifest.get("pending_version"))}</div>
      </div>
      <div class="stat">
        <div class="stat-label">DB Schema Level</div>
        <div class="stat-val">v{_esc(manifest.get("latest_schema_version"))} ({len(db_status.get("tables", []))} tables)</div>
      </div>
      <div class="stat">
        <div class="stat-label">Production URL</div>
        <div class="stat-val" style="font-size:9pt;">taslim.vdc.services:5000</div>
      </div>
    </div>
  </div>

  <h2>1. Version Overview</h2>
  <table>
    <thead>
      <tr>
        <th>Version</th>
        <th>Title</th>
        <th>Date</th>
        <th>Commits</th>
        <th class="center">Schema</th>
        <th>Status</th>
      </tr>
    </thead>
    <tbody>
      {"".join(summary_rows)}
    </tbody>
  </table>

  <h2>2. Live Database &amp; Migration Status (Read-Only Snapshot)</h2>
  <div class="migration-box" style="margin-bottom:12px;">
    <div><strong>Status:</strong> <span class="badge {db_state_cls}">{db_state_label}</span> &nbsp; <strong>Database:</strong> <code>{_esc(db_status.get("db_path"))}</code></div>
    <div style="margin-top:4px;"><strong>Detected Table Milestone:</strong> v{_esc(db_status.get("detected_schema_milestone"))} &nbsp;|&nbsp; <strong>Total Tables:</strong> {len(db_status.get("tables", []))} &nbsp;|&nbsp; <strong>Missing Tables:</strong> {missing_html}</div>
    <div style="margin-top:4px;"><strong>In-Code Check Command:</strong> <code>.\\venv\\Scripts\\python.exe -m versions.check</code> &nbsp;|&nbsp; <strong>Regenerate PDF:</strong> <code>.\\venv\\Scripts\\python.exe -m versions.check --pdf</code></div>
  </div>

  <h2>3. Detailed Release History</h2>
  {"".join(detail_cards)}

  <div class="section-block">
  <h2>4. Standard Release, DB Migration &amp; Deployment Checklist</h2>
  <div class="checklist">
    <ol>
      <li>Update <code>versions/manifest.json</code> with the new version, date, commits, DB tables added, and migration notes.</li>
      <li>Run read-only version &amp; DB status check: <code>.\\venv\\Scripts\\python.exe -m versions.check --pdf</code> (regenerates <code>VERSION_HISTORY.pdf</code>).</li>
      <li>Run full automated test suite: <code>.\\venv\\Scripts\\python.exe -m pytest tests\\ -q</code>.</li>
      <li>Build production frontend: <code>cd frontend; npm run build</code>.</li>
      <li>Commit changes and tag release: <code>git tag -a vX.Y.Z -m "Postroom vX.Y.Z"</code>.</li>
      <li>Take verified SQLite backup to <code>C:\\Sajjad\\postroom_backups</code> and run <code>.\\deploy.bat</code> from Administrator PowerShell.</li>
    </ol>
  </div>
  </div>

  <div class="footer">
    Postroom Version Control Registry &bull; Updated {_esc(manifest.get("updated_at"))} &bull; Branch: {_esc(manifest.get("branch"))} &bull; Backend: {_esc(manifest.get("backend_bind"))} &rarr; IIS HTTPS {_esc(manifest.get("production_url"))}
  </div>
</body>
</html>
"""


def generate_pdf(output_path: Path | str | None = None) -> Path:
    dest = Path(output_path) if output_path else DEFAULT_PDF_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    browser = _find_browser()
    html_text = build_html()

    with tempfile.TemporaryDirectory(prefix="postroom-verpdf-") as tmp:
        html_file = Path(tmp) / "version_history.html"
        html_file.write_text(html_text, encoding="utf-8")
        cmd = [
            str(browser),
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={dest.resolve()}",
            html_file.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True, timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if not dest.is_file() or dest.stat().st_size == 0:
        raise RuntimeError(f"PDF generation failed: {dest}")
    return dest


__all__ = ["DEFAULT_PDF_PATH", "build_html", "generate_pdf"]
