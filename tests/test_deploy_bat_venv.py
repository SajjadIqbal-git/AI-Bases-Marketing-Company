"""Tests verifying deploy.bat Python/pip virtual-environment resolution."""

from __future__ import annotations

import subprocess
from pathlib import Path


def _extract_venv_block() -> str:
    txt = Path("deploy.bat").read_text(encoding="utf-8")
    assert 'if exist "%~dp0venv\\Scripts\\python.exe"' in txt
    assert 'else if exist "C:\\Sajjad\\venv\\Scripts\\python.exe"' in txt
    assert "if not defined PYTHON_EXE" in txt
    assert '"%PIP_EXE%" install -q -r requirements.txt' in txt
    assert '"%PYTHON_EXE%" -m pip install -q -r requirements.txt' in txt
    assert '"%PYTHON_EXE%" -c "import db, temp_storage; db.init_db(); temp_storage.get_storage()"' in txt
    assert "$py = '%PYTHON_EXE%';" in txt
    assert "Join-Path $root 'venv\\Scripts\\python.exe'" not in txt
    return txt


def test_deploy_bat_references_resolved_python_and_pip_consistently():
    txt = _extract_venv_block()
    # Ensure existing safeguards and port/URL defaults are preserved unchanged
    assert 'if "%APP_PORT%"=="" set "APP_PORT=8090"' in txt
    assert "PostroomBackend" in txt
    assert "git pull --ff-only origin main" in txt
    assert ":rollback" in txt
    assert "http://127.0.0.1:%APP_PORT%/health" in txt


def _run_resolver(tmp_path: Path, local_exists: bool, fallback_path: Path) -> subprocess.CompletedProcess[str]:
    if local_exists:
        lp = tmp_path / "venv" / "Scripts"
        lp.mkdir(parents=True, exist_ok=True)
        (lp / "python.exe").write_text("", encoding="utf-8")
        (lp / "pip.exe").write_text("", encoding="utf-8")
    script = tmp_path / "check_venv.bat"
    script.write_text(
        "@echo off\n"
        'set "PYTHON_EXE="\n'
        'set "PIP_EXE="\n'
        'if exist "%~dp0venv\\Scripts\\python.exe" (\n'
        '    set "PYTHON_EXE=%~dp0venv\\Scripts\\python.exe"\n'
        '    set "PIP_EXE=%~dp0venv\\Scripts\\pip.exe"\n'
        f') else if exist "{fallback_path}" (\n'
        f'    set "PYTHON_EXE={fallback_path}"\n'
        f'    set "PIP_EXE={fallback_path.with_name("pip.exe")}"\n'
        ')\n'
        'if not defined PYTHON_EXE (\n'
        '    echo ERROR: Python venv is missing.\n'
        '    exit /b 1\n'
        ')\n'
        'echo PYTHON_EXE=%PYTHON_EXE%\n'
        'echo PIP_EXE=%PIP_EXE%\n'
        'exit /b 0\n',
        encoding="utf-8",
    )
    return subprocess.run(["cmd.exe", "/c", str(script)], capture_output=True, text=True)


def test_venv_resolution_prefers_repo_local(tmp_path: Path):
    fb = tmp_path / "fallback" / "Scripts" / "python.exe"
    fb.parent.mkdir(parents=True)
    fb.write_text("", encoding="utf-8")
    res = _run_resolver(tmp_path, local_exists=True, fallback_path=fb)
    assert res.returncode == 0
    assert str(tmp_path / "venv" / "Scripts" / "python.exe") in res.stdout


def test_venv_resolution_uses_fallback_when_local_missing(tmp_path: Path):
    fb = tmp_path / "fallback" / "Scripts" / "python.exe"
    fb.parent.mkdir(parents=True)
    fb.write_text("", encoding="utf-8")
    res = _run_resolver(tmp_path, local_exists=False, fallback_path=fb)
    assert res.returncode == 0
    assert str(fb) in res.stdout


def test_venv_resolution_fails_when_both_missing(tmp_path: Path):
    fb = tmp_path / "does_not_exist" / "Scripts" / "python.exe"
    res = _run_resolver(tmp_path, local_exists=False, fallback_path=fb)
    assert res.returncode == 1
    assert "ERROR: Python venv is missing." in res.stdout
