"""Each folder's pyproject.toml lists every module and package that other code imports.

The editable installs (Dockerfile, CI, README.md) make a top-level module
importable only when it is listed, so one left out would fail at import in
the image."""
from __future__ import annotations

from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")  # Python 3.11+

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "folder, not_imported",
    [("backend/llm", set()), ("backend", {"main"})],
)
def test_every_top_level_module_is_listed(folder: str, not_imported: set) -> None:
    config = tomllib.loads((ROOT / folder / "pyproject.toml").read_text())
    listed = set(config["tool"]["setuptools"]["py-modules"])
    on_disk = {path.stem for path in (ROOT / folder).glob("*.py")}
    assert listed == on_disk - not_imported


def test_the_vocabulary_package_lists_every_folder() -> None:
    folder = ROOT / "backend" / "vocabulary"
    config = tomllib.loads((folder / "pyproject.toml").read_text())["tool"]["setuptools"]
    assert config["package-dir"] == {"vocabulary": "."}
    on_disk = {".".join(("vocabulary",) + init.parent.relative_to(folder).parts)
               for init in folder.rglob("__init__.py")}
    assert set(config["packages"]) == on_disk
    assert "py-modules" not in config
