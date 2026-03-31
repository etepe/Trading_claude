"""Configuration loader for FETM strategy."""

import os
from pathlib import Path
from typing import Any

import yaml


_CONFIG_DIR = Path(__file__).parent
_config_cache: dict[str, Any] = {}


def load_config(filename: str = "settings.yaml") -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        filename: Name of the config file in the config/ directory.

    Returns:
        Parsed configuration as a nested dict.
    """
    if filename in _config_cache:
        return _config_cache[filename]

    path = _CONFIG_DIR / filename
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    _config_cache[filename] = config
    return config


def get_settings() -> dict[str, Any]:
    """Load the main settings.yaml."""
    return load_config("settings.yaml")


def get_instruments(phase: str = "phase1") -> list[dict[str, Any]]:
    """Load instrument definitions for a given phase.

    Args:
        phase: One of 'phase1', 'phase2', etc.

    Returns:
        List of instrument dicts with ticker, name, asset_class, cost_bps.
    """
    instruments = load_config("instruments.yaml")
    return instruments[phase]["tickers"]
