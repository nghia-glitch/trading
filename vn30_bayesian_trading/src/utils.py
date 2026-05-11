"""Shared utilities: config loading, paths, logging helpers."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    """Return the project root directory (the folder containing config/)."""
    return Path(__file__).resolve().parents[1]


def load_yaml(rel_path: str) -> dict[str, Any]:
    """Load a YAML file relative to project root."""
    p = project_root() / rel_path
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_settings() -> dict[str, Any]:
    return load_yaml("config/settings.yaml")


def load_tickers() -> dict[str, Any]:
    return load_yaml("config/tickers.yaml")


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if missing. Returns Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_logger(name: str = "vn30") -> logging.Logger:
    """Return a console logger with a sensible default format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                              datefmt="%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


TRADING_DAYS_PER_YEAR = 252
