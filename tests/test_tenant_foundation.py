"""Mandatory verification tests for the multi-tenant database foundation."""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import pytest

import db
from video_engine.renderers.glass_promo import _resolve_tenant_branding


@pytest.fixture()
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run each test against an isolated copy of the real schema without touching .data/app.db."""
    test_db = tmp_path / "test_app.db"
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", test_db)
    db._ready.clear()
    db.init_db()
    yield test_db
    db._ready.clear()


def _make_company(email: str, name: str) -> dict:
    return db.create_company(
        email=email,
        password_hash="hashed-pw",
        company_name=name,
        what_they_do="Services",
        audience="Executives",
        offer="Consulting",
        proof="",
        voice="Professional",
        brand_colors="#000000",
        website="https://example.com",
    )


def test_migration_is_idempotent(temp_db: Path):
    # Force re-run of init_db / _migrate twice on the same database file
    db._ready.clear()
    db.init_db()
    db._ready.clear()
    db.init_db()
    with db.session() as conn:
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        for t in ("projects", "company_brand_assets", "characters", "character_versions", "character_assets", "creative_memory"):
            assert t in tables
        draft_cols = {r[1] for r in conn.execute("PRAGMA table_info(drafts)")}
        job_cols = {r[1] for r in conn.execute("PRAGMA table_info(video_jobs)")}
        assert "project_id" in draft_cols
        assert "project_id" in job_cols


def test_new_registrations_cannot_receive_admin(temp_db: Path):
    # Even on an empty DB, new registrations must ALWAYS get is_admin = 0.
    c1 = _make_company("a@example.com", "Alpha Corp")
    c2 = _make_company("b@example.com", "Beta Corp")
    assert c1["is_admin"] == 0
    assert c2["is_admin"] == 0
    assert db.is_admin(c1["id"]) is False
    assert db.is_admin(c2["id"]) is False


def test_cross_tenant_isolation_across_all_new_tables(temp_db: Path):
    ca = _make_company("a@tenant.test", "Tenant A")
    cb = _make_company("b@tenant.test", "Tenant B")
    a_id, b_id = ca["id"], cb["id"]

    # Projects
    pa = db.create_project(a_id, name="A Campaign", objective="Growth")
    assert db.get_project(pa["id"], a_id) is not None
    assert db.get_project(pa["id"], b_id) is None
    assert db.update_project(pa["id"], b_id, name="Hacked") is False
    assert db.delete_project(pa["id"], b_id) is False
    assert db.get_project(pa["id"], a_id)["name"] == "A Campaign"

    # Brand assets
    ba = db.add_brand_asset(a_id, asset_type="logo", storage_key="assets/a/logo.png", label="A Logo")
    assert db.get_active_brand_asset(b_id, "logo") is None
    assert db.delete_brand_asset(ba["id"], b_id) is False
    assert db.get_active_brand_asset(a_id, "logo")["storage_key"] == "assets/a/logo.png"

    # Characters & cross-company project_id rejection
    with pytest.raises(ValueError):
        db.create_character(b_id, name="Sneaky", project_id=pa["id"])
    cha = db.create_character(a_id, name="Advisor A", project_id=pa["id"], role="advisor", gender="male")
    chb = db.create_character(b_id, name="Advisor B", role="advisor", gender="female")
    assert db.get_character(cha["id"], b_id) is None
    assert db.delete_character(cha["id"], b_id) is False
    with pytest.raises(ValueError):
        db.update_character(chb["id"], b_id, project_id=pa["id"])

    # Versions & cross-character / cross-company active_version_id rejection
    va = db.create_character_version(a_id, cha["id"], appearance_description="White thobe", approve=True)
    cha2 = db.create_character(a_id, name="Advisor A2", role="consultant", gender="female")
    with pytest.raises(ValueError):
        db.approve_character_version(a_id, cha2["id"], va["id"])
    with pytest.raises(ValueError):
        db.approve_character_version(b_id, chb["id"], va["id"])
    with pytest.raises(ValueError):
        db.add_character_asset(a_id, cha2["id"], view_type="front", storage_key="x.png", version_id=va["id"])
    with pytest.raises(ValueError):
        db.add_character_asset(b_id, chb["id"], view_type="front", storage_key="x.png", version_id=va["id"])

    # Creative memory isolation & cross-company project_id rejection
    with pytest.raises(ValueError):
        db.upsert_creative_memory(b_id, memory_type="tone", memory_key="voice", value="hack", project_id=pa["id"])
    ma = db.upsert_creative_memory(a_id, memory_type="tone", memory_key="voice", value="formal")
    assert db.list_creative_memory(b_id) == []
    assert db.delete_creative_memory(ma["id"], b_id) is False


def test_memory_hierarchy_generation_over_project_over_brand(temp_db: Path):
    c = _make_company("hier@tenant.test", "Hierarchy Corp")
    cid = c["id"]
    p = db.create_project(cid, name="Launch")

    db.upsert_creative_memory(cid, memory_type="visual_style", memory_key="style", value="brand_2d")
    db.upsert_creative_memory(cid, memory_type="tone", memory_key="tone", value="brand_formal")
    db.upsert_creative_memory(cid, memory_type="visual_style", memory_key="style", value="project_3d", project_id=p["id"])

    # Brand only
    eff_brand = db.resolve_effective_memory(cid)
    assert eff_brand["style"] == "brand_2d"
    assert eff_brand["tone"] == "brand_formal"

    # Project overrides brand
    eff_proj = db.resolve_effective_memory(cid, project_id=p["id"])
    assert eff_proj["style"] == "project_3d"
    assert eff_proj["tone"] == "brand_formal"

    # Generation overrides project and brand
    eff_gen = db.resolve_effective_memory(
        cid,
        project_id=p["id"],
        generation_overrides={"style": "generation_glass_promo"},
    )
    assert eff_gen["style"] == "generation_glass_promo"
    assert eff_gen["tone"] == "brand_formal"


def test_brand_isolation_no_blueledger_leak(temp_db: Path):
    other = _make_company("other@example.com", "Other Firm")
    name, website, tagline, logo = _resolve_tenant_branding(other)
    assert name == "Other Firm"
    assert "blueledger" not in name.lower()
    assert "blueledger" not in website.lower()
    assert logo is None


def test_real_db_backup_restoration_and_existing_data(tmp_path: Path):
    backups = sorted(Path("backups").glob("app-pre-tenant-foundation-*.db"))
    assert backups, "Expected verified pre-migration backup in backups/"
    restored = tmp_path / "restored.db"
    shutil.copy2(backups[-1], restored)

    con = sqlite3.connect(str(restored))
    assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    row = con.execute("SELECT id, email, company_name, website, is_admin FROM companies WHERE id = 1").fetchone()
    assert row[0] == 1
    assert row[4] == 1
    assert con.execute("SELECT COUNT(*) FROM drafts").fetchone()[0] >= 1
    assert con.execute("SELECT COUNT(*) FROM video_jobs").fetchone()[0] >= 6
    con.close()
