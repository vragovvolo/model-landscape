"""Shared artifact helpers for writing structured JSON to MLflow runs."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalars/arrays as native Python types."""

    def default(self, o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            val = float(o)
            return val if math.isfinite(val) else None
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return _sanitize_json(o.tolist())
        return super().default(o)


def _sanitize_key(key: Any) -> str | int | float | bool | None:
    if key is None or key is pd.NA or key is pd.NaT:
        return None
    if isinstance(key, (str, bool, int)):
        return key
    if isinstance(key, np.bool_):
        return bool(key)
    if isinstance(key, np.integer):
        return int(key)
    if isinstance(key, (float, np.floating)):
        val = float(key)
        return val if math.isfinite(val) else str(key)
    return str(key)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace non-finite/missing values with None."""
    if obj is None or obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {_sanitize_key(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def dumps_strict_json(payload: Any, *, indent: int | None = 2) -> str:
    """Serialize payload as strict RFC 8259 JSON (no NaN/Infinity tokens)."""
    sanitized = _sanitize_json(payload)
    return json.dumps(sanitized, indent=indent, allow_nan=False, cls=_NumpyEncoder)


def log_json_artifact(
    payload: dict,
    artifact_path: str,
    filename: str,
    *,
    run_id: str | None = None,
) -> None:
    """Write a dict as a strict JSON artifact on an MLflow run.

    Numpy scalars and arrays are converted to native Python equivalents and
    non-finite floats (``NaN``, ``±Inf``) are serialized as ``null``.

    Args:
        payload: The data to serialize.
        artifact_path: The artifact subdirectory (e.g. "lens").
        filename: The file name within that directory (e.g. "summary.json").
        run_id: Optional target MLflow run ID. Defaults to the active run.
    """
    serialized = dumps_strict_json(payload, indent=2)
    with tempfile.TemporaryDirectory(prefix="model_landscape_lens_") as tmp_dir:
        tmp_file = Path(tmp_dir) / filename
        tmp_file.write_text(serialized, encoding="utf-8")
        if run_id is not None:
            mlflow.tracking.MlflowClient().log_artifact(
                run_id, str(tmp_file), artifact_path=artifact_path
            )
        else:
            mlflow.log_artifact(str(tmp_file), artifact_path=artifact_path)
