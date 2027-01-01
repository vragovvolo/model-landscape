import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from model_landscape.lens._artifacts import dumps_strict_json
from model_landscape.lens.panels import log_panel


def test_log_panel_confusion_matrix(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    data = [[50, 10], [5, 35]]
    with mlflow.start_run() as run:
        result = log_panel("confusion_matrix", {"matrix": data}, labels=["good", "bad"])

    assert result["type"] == "confusion_matrix"
    assert result["labels"] == ["good", "bad"]
    assert result["data"]["matrix"] == data

    client = mlflow.tracking.MlflowClient()
    path = client.download_artifacts(run.info.run_id, "lens/panels/confusion_matrix.json")
    artifact = json.loads(Path(path).read_text())
    assert artifact["type"] == "confusion_matrix"


def test_log_panel_feature_importance_dataframe(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    df = pd.DataFrame({"feature": ["age", "income"], "importance": [0.6, 0.4]})
    with mlflow.start_run():
        result = log_panel("feature_importance", df, top_n=10)

    assert result["type"] == "feature_importance"
    assert result["top_n"] == 10
    assert isinstance(result["data"], list)
    assert result["data"][0]["feature"] == "age"


def test_log_panel_rejects_unknown_type(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    with mlflow.start_run():
        with pytest.raises(ValueError, match="Unknown panel type"):
            log_panel("not_a_panel", {"x": 1})


def test_log_panel_sets_tags(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    with mlflow.start_run() as run:
        log_panel("roc_curve", [{"fpr": 0.0, "tpr": 0.0}, {"fpr": 1.0, "tpr": 1.0}])

    client = mlflow.tracking.MlflowClient()
    run_data = client.get_run(run.info.run_id)
    assert run_data.data.tags.get("lens.panel.roc_curve") == "true"


def test_log_panel_does_not_set_tag_on_artifact_write_failure(experiment_id, monkeypatch):
    mlflow.set_experiment(experiment_id=experiment_id)

    def _fail_upload(*args, **kwargs):
        raise OSError("artifact upload failed")

    monkeypatch.setattr(mlflow, "log_artifact", _fail_upload)

    with mlflow.start_run() as run:
        with pytest.raises(OSError, match="artifact upload failed"):
            log_panel("roc_curve", {"auc": 0.9})

    client = mlflow.tracking.MlflowClient()
    run_data = client.get_run(run.info.run_id)
    assert "lens.panel.roc_curve" not in run_data.data.tags
    assert "lens.version" not in run_data.data.tags


def test_strict_json_sanitizes_nan_and_inf(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    payload = {
        "nan": float("nan"),
        "pos_inf": float("inf"),
        "neg_inf": float("-inf"),
        "np_vals": np.array([1.0, np.nan, np.inf, -np.inf]),
        "nested": [{"score": np.float64("nan")}, {"ok": np.int64(42)}],
    }

    text = dumps_strict_json(payload)
    assert "NaN" not in text
    assert "Infinity" not in text

    def _reject_constant(token: str):
        raise ValueError(f"Non-standard JSON token: {token}")

    parsed = json.loads(text, parse_constant=_reject_constant)
    assert parsed["nan"] is None
    assert parsed["pos_inf"] is None
    assert parsed["neg_inf"] is None
    assert parsed["np_vals"] == [1.0, None, None, None]
    assert parsed["nested"] == [{"score": None}, {"ok": 42}]

    with mlflow.start_run() as run:
        log_panel("roc_curve", payload)

    client = mlflow.tracking.MlflowClient()
    path = client.download_artifacts(run.info.run_id, "lens/panels/roc_curve.json")
    raw = Path(path).read_text()
    assert "NaN" not in raw
    assert "Infinity" not in raw
    artifact = json.loads(raw, parse_constant=_reject_constant)
    assert artifact["data"]["nan"] is None
    assert artifact["data"]["pos_inf"] is None


def test_strict_json_sanitizes_pandas_na_and_nat():
    payload = {"na": pd.NA, "nat": pd.NaT, "list": [pd.NA, pd.NaT, 1]}
    parsed = json.loads(dumps_strict_json(payload))
    assert parsed == {"na": None, "nat": None, "list": [None, None, 1]}


@pytest.mark.parametrize("reserved_key", ["type", "data", "schema_version", "lens_version"])
def test_log_panel_rejects_reserved_keys_in_extra(experiment_id, reserved_key):
    mlflow.set_experiment(experiment_id=experiment_id)
    with mlflow.start_run():
        with pytest.raises(ValueError, match="reserved panel keys"):
            log_panel("roc_curve", {"auc": 0.9}, extra={reserved_key: "override"})
