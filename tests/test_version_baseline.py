import re
from pathlib import Path

from src import __version__

ROOT = Path(__file__).resolve().parents[1]


def test_version_single_source_of_truth():
    """pyproject version, package __version__ and FastAPI app version must stay in sync."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M)
    assert m is not None
    assert m.group(1) == __version__

    from app.server import app

    assert app.version == __version__


def test_python_baseline_is_312():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires-python = ">=3.12,<3.14"' in pyproject
    assert 'pythonVersion = "3.12"' in pyproject
    assert "python:3.12-" in (ROOT / "Dockerfile").read_text(encoding="utf-8")
