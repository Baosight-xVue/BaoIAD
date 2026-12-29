"""Focused tests for the repo-local method inventory validator."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_inventory_module():
    script_path = ROOT / 'tools' / 'check_method_inventory.py'
    spec = importlib.util.spec_from_file_location('method_inventory_validator', script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_inventory_matches_37_method_contract():
    inventory = _load_inventory_module()
    assert inventory.validate_inventory(ROOT) == []


def test_missing_config_is_reported(tmp_path, monkeypatch):
    validator = _load_inventory_module()
    catalog = validator.load_inventory()
    monkeypatch.setattr(validator, "load_inventory", lambda root: catalog)
    assert any("missing config" in err for err in validator.validate_inventory(tmp_path))
