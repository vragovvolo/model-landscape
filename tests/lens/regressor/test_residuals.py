from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import plotly.graph_objects as go
import pytest

from model_landscape.lens.regressor import residuals


def test_residuals_test_only(reg_data):
    model, X, y, _, _ = reg_data
    fig = residuals(model, X, y)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1


def test_residuals_with_train_overlay(reg_data):
    model, X_te, y_te, X_tr, y_tr = reg_data
    fig = residuals(model, X_te, y_te, X_train=X_tr, y_train=y_tr)
    assert len(fig.data) == 2


def test_residuals_logs_artifacts(experiment_id, reg_data):
    mlflow.set_experiment(experiment_id=experiment_id)
    model, X_te, y_te, X_tr, y_tr = reg_data
    with mlflow.start_run() as run:
        residuals(model, X_te, y_te, X_train=X_tr, y_train=y_tr, log=True)

    client = mlflow.tracking.MlflowClient()
    json_path = client.download_artifacts(run.info.run_id, "lens/panels/residuals.json")
    payload = json.loads(Path(json_path).read_text())
    assert payload["type"] == "residuals"
    assert "test" in payload["data"]
    assert "train" in payload["data"]
    client.download_artifacts(run.info.run_id, "lens/panels/residuals.html")


def test_residuals_rejects_partial_train_args(reg_data):
    model, X_te, y_te, X_tr, y_tr = reg_data
    with pytest.raises(ValueError, match="both X_train and y_train"):
        residuals(model, X_te, y_te, X_train=X_tr)
    with pytest.raises(ValueError, match="both X_train and y_train"):
        residuals(model, X_te, y_te, y_train=y_tr)

    y_pred = model.predict(X_te)
    with pytest.raises(ValueError, match="both y_true_train and y_pred_train"):
        residuals.from_predictions(y_te, y_pred, y_true_train=y_tr)
    with pytest.raises(ValueError, match="both y_true_train and y_pred_train"):
        residuals.from_predictions(y_te, y_pred, y_pred_train=model.predict(X_tr))


def test_residuals_handles_n_by_1_and_rejects_2d_multi_column():
    y_true = np.array([[1.0], [2.0], [3.0], [4.0]])
    y_pred = np.array([1.1, 1.9, 3.2, 3.8])
    fig, data = residuals.from_predictions.__wrapped_impl__(y_true, y_pred)
    assert isinstance(fig, go.Figure)
    assert len(data["test"]) == 4

    with pytest.raises(ValueError, match="must be 1-D or shape"):
        residuals.from_predictions(np.ones((4, 2)), y_pred)

    with pytest.raises(ValueError, match="length mismatch"):
        residuals.from_predictions(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
