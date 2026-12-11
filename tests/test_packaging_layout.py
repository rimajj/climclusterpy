"""The two distributions built from this repository stay in step.

``climclusterpy-base`` holds the code; ``climclusterpy`` (packaging/climclusterpy) is a thin
distribution that pins it to the same version and adds the heavy optional dependencies.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

import climclusterpy

ROOT = Path(__file__).resolve().parents[1]
THIN = ROOT / "packaging" / "climclusterpy"

pytestmark = pytest.mark.skipif(
    not (ROOT / "pyproject.toml").exists() or not THIN.exists(),
    reason="needs a source checkout (the sdist does not carry packaging/)",
)


def _load(path: Path) -> dict:
    return tomllib.loads(path.read_text())["project"]


def test_thin_distribution_has_the_package_version():
    thin = _load(THIN / "pyproject.toml")
    assert thin["name"] == "climclusterpy"
    assert thin["version"] == climclusterpy.__version__


def test_thin_distribution_pins_the_base_to_the_same_version():
    thin = _load(THIN / "pyproject.toml")
    pins = list(thin["dependencies"])
    for specs in thin["optional-dependencies"].values():
        pins.extend(specs)
    assert pins
    for spec in pins:
        assert spec.startswith("climclusterpy-base[")
        assert spec.endswith(f"=={climclusterpy.__version__}")


def test_thin_distribution_installs_the_heavy_extras_of_the_base():
    thin = _load(THIN / "pyproject.toml")
    base = _load(ROOT / "pyproject.toml")
    assert base["name"] == "climclusterpy-base"
    extras = re.search(r"\[(.*)\]", thin["dependencies"][0]).group(1).split(",")
    assert set(extras) == {"lmnn", "ecoregions", "viz"}
    assert set(extras) <= set(base["optional-dependencies"])


def test_pet_extra_is_named_spei_with_features_as_alias():
    base = _load(ROOT / "pyproject.toml")["optional-dependencies"]
    assert base["spei"] == base["features"]
    thin = _load(THIN / "pyproject.toml")["optional-dependencies"]
    assert thin["spei"] == thin["features"]


def test_thin_license_matches():
    assert (THIN / "LICENSE").read_text() == (ROOT / "LICENSE").read_text()


INSTALL_PAGES = ["README.md", "docs/src/index.rst", "docs/src/install.rst"]


@pytest.mark.parametrize("page", INSTALL_PAGES)
def test_install_commands_name_the_current_release(page):
    # The documentation installs the released package from PyPI. A command that installs from
    # GitHub either takes the newest code (no tag) or must name the current release tag, or the
    # pages describe one version and install another.
    text = (ROOT / page).read_text(encoding="utf-8")
    assert "pip install climclusterpy-base" in text, f"{page} has no PyPI install command"
    tags = re.findall(r"git\+https://github\.com/rimajj/climclusterpy@(v[\w.]+)", text)
    assert set(tags) <= {f"v{climclusterpy.__version__}"}
    assert "gitlab.pik-potsdam.de" not in text


def test_project_urls_point_to_github():
    for path in ("pyproject.toml", "packaging/climclusterpy/pyproject.toml"):
        urls = tomllib.loads((ROOT / path).read_text())["project"]["urls"]
        assert urls["Repository"] == "https://github.com/rimajj/climclusterpy"
        assert all("gitlab" not in url for url in urls.values()), path
