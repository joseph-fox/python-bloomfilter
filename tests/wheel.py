"""Distribution checks collected explicitly by the clean wheel build."""

import sys
import tomllib
from importlib.metadata import metadata
from pathlib import Path

import pybloom_live


def test_distribution():
    """Check the installed distribution outside the source checkout.

    The imported module, package version and author must come from the built wheel.
    """
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    installed = metadata("pybloom-live")
    assert Path(sys.prefix) == Path.cwd()
    assert Path(pybloom_live.__file__).is_relative_to(Path.cwd())
    assert installed["Version"] == project["version"]
    assert installed["Author"] == project["authors"][0]["name"]
