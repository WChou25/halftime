"""Reusable utility helpers for local file and model operations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Optional

import joblib
import pandas as pd


def log(message: str) -> None:
    """Emit a lightweight console log line."""
    print(f"[game-state_prediction] {message}")


def ensure_directories(paths: Iterable[Path]) -> None:
    """Create directories if they do not already exist."""
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    """Persist a DataFrame to CSV, creating parent directories automatically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log(f"Saved CSV to {path}")


def save_json(payload: Any, path: Path) -> None:
    """Persist JSON content, creating parent directories automatically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    log(f"Saved JSON to {path}")


def load_csv(path: Path) -> pd.DataFrame:
    """Read a CSV file into a DataFrame."""
    path = Path(path)
    log(f"Loading CSV from {path}")
    return pd.read_csv(path)


def save_model(model: Any, path: Path) -> None:
    """Persist a fitted model using joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    log(f"Saved model to {path}")


def load_model(path: Path) -> Any:
    """Load a joblib model from disk."""
    path = Path(path)
    log(f"Loading model from {path}")
    return joblib.load(path)


def safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    """Convert a value to float, returning the default when conversion fails."""
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    """Convert a value to int, returning the default when conversion fails."""
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default
