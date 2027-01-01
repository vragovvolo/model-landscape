from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import plotly.graph_objects as go
import pytest
from sklearn.svm import LinearSVC

from model_landscape.lens.classifier import discrimination_threshold


def test_discrimination_threshold_returns_figure(binary_data):
    model, X, y = binary_data
    fig = discrimination_threshold(model, X, y, n_thresholds=20)
    assert isinstance(fig, go.Figure)
    # 4 metric lines (precision, recall, f1, queue_rate)
    assert len(fig.data) == 4


def test_discrimination_threshold_rejects_multiclass(multiclass_data):
    model, X, y = multiclass_data
    with pytest.raises(ValueError, match="binary classifiers only"):
        discrimination_threshold(model, X, y)


def test_discrimination_threshold_logs_artifacts(experiment_id, binary_data):
    mlflow.set_experiment(experiment_id=experiment_id)
    model, X, y = binary_data
    with mlflow.start_run() as run:
        discrimination_threshold(model, X, y, n_thresholds=20, log=True)

    client = mlflow.tracking.MlflowClient()
    json_path = client.download_artifacts(
        run.info.run_id, "lens/panels/discrimination_threshold.json"
    )
    payload = json.loads(Path(json_path).read_text())
    assert payload["type"] == "discrimination_threshold"
    assert "best_threshold" in payload["data"]
    assert 0.0 <= payload["data"]["best_threshold"] <= 1.0
    client.download_artifacts(run.info.run_id, "lens/panels/discrimination_threshold.html")


def test_discrimination_threshold_negative_margins_achieve_perfect_f1():
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([-4.0, -3.0, -2.0, -1.0])

    fig, data = discrimination_threshold.from_scores.__wrapped_impl__(y_true, scores)
    assert isinstance(fig, go.Figure)
    assert data["best_f1"] == pytest.approx(1.0)
    assert data["best_threshold"] == pytest.approx(-2.0)


def test_discrimination_threshold_with_decision_function_model(binary_data):
    _, X, y = binary_data
    svc = LinearSVC(random_state=0, max_iter=5000).fit(X, y)
    fig, data = discrimination_threshold.__wrapped_impl__(svc, X, y, n_thresholds=40)
    assert isinstance(fig, go.Figure)
    assert data["best_f1"] > 0.85


@pytest.mark.parametrize(
    "scores",
    [
        np.array([-4.0, -3.0, -2.0, -1.0]),
        np.array([[-4.0], [-3.0], [-2.0], [-1.0]]),
        np.array([[4.0, -4.0], [3.0, -3.0], [2.0, -2.0], [1.0, -1.0]]),
    ],
)
def test_discrimination_threshold_handles_1d_n1_and_n2_scores(scores):
    y_true = np.array([0, 0, 1, 1])
    fig, data = discrimination_threshold.from_scores.__wrapped_impl__(y_true, scores)
    assert isinstance(fig, go.Figure)
    assert data["best_f1"] == pytest.approx(1.0)
    assert data["best_threshold"] == pytest.approx(-2.0)


def test_discrimination_threshold_string_pos_label():
    y_true = np.array(["legit", "legit", "fraud", "fraud"])
    scores_1d = np.array([-4.0, -3.0, -2.0, -1.0])
    _, data_1d = discrimination_threshold.from_scores.__wrapped_impl__(
        y_true, scores_1d, pos_label="fraud"
    )
    assert data_1d["best_f1"] == pytest.approx(1.0)
    assert data_1d["best_threshold"] == pytest.approx(-2.0)

    # Sorted classes are ["fraud", "legit"], so column 0 corresponds to "fraud".
    probs_2d = np.array([[0.1, 0.9], [0.2, 0.8], [0.8, 0.2], [0.9, 0.1]])
    _, data_2d = discrimination_threshold.from_scores.__wrapped_impl__(
        y_true, probs_2d, pos_label="fraud"
    )
    assert data_2d["best_f1"] == pytest.approx(1.0)


def test_discrimination_threshold_constant_scores_and_missing_positive_class():
    y_true = np.array([0, 0, 1, 1])
    _, const_prob = discrimination_threshold.from_scores.__wrapped_impl__(
        y_true, np.array([0.5, 0.5, 0.5, 0.5])
    )
    assert const_prob["best_f1"] > 0.0

    _, const_neg = discrimination_threshold.from_scores.__wrapped_impl__(
        y_true, np.array([-2.0, -2.0, -2.0, -2.0])
    )
    assert const_neg["best_threshold"] == pytest.approx(-2.0)

    _, no_pos = discrimination_threshold.from_scores.__wrapped_impl__(
        np.array([0, 0, 0, 0]), np.array([0.1, 0.4, 0.6, 0.9]), pos_label=1
    )
    assert no_pos["best_f1"] == 0.0

    with pytest.raises(ValueError, match="requires at least 2 classes"):
        discrimination_threshold.from_scores(np.array([0, 0, 0, 0]), np.array([0.1, 0.4, 0.6, 0.9]))
