"""Local submission metadata must identify the installed source snapshot."""
from importlib.metadata import version
from pathlib import Path

import yaml

import baoiad


def test_submission_version_agrees_with_package_and_citation():
    root = Path(__file__).resolve().parents[2]
    citation = yaml.safe_load((root / "CITATION.cff").read_text())
    assert citation["version"] == version("baoiad") == baoiad.__version__
    assert citation["license"] == "Apache-2.0"
    assert (root / "NOTICE.anomalib14").is_file()
