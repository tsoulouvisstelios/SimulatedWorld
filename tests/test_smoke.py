"""Smoke tests: modules import, engine has no UI, nothing touches the internet."""

import importlib
import pkgutil
from pathlib import Path

import engine

ROOT = Path(__file__).resolve().parent.parent


def _py_files(folder):
    return [p for p in (ROOT / folder).rglob("*.py")]


def test_all_engine_modules_import():
    names = [m.name for m in pkgutil.iter_modules(engine.__path__)]
    assert len(names) >= 9
    for name in names:
        importlib.import_module(f"engine.{name}")


def test_no_streamlit_in_engine():
    for p in _py_files("engine"):
        assert "streamlit" not in p.read_text(encoding="utf-8").lower(), p


def test_no_http_in_app_or_engine():
    for folder in ("app", "engine"):
        for p in _py_files(folder):
            assert "http" not in p.read_text(encoding="utf-8").lower(), p
