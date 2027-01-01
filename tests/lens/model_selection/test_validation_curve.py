from __future__ import annotations

import json
from pathlib import Path

import mlflow
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier

from model_landscape.lens._plotly_theme import LENS_COLORWAY, hex_to_rgba
from model_landscape.lens.model_selection import validation_curve


def test_validation_curve_returns_figure(cls_dataset):
    X, y, _ = cls_dataset
    fig = validation_curve(
        RandomForestClassifier(n_estimators=10, random_state=0),
        X,
        y,
        param_name="max_depth",
        param_range=[2, 4, 8],
        cv=3,
    )
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 4


def test_validation_curve_logs_artifacts(experiment_id, cls_dataset):
    mlflow.set_experiment(experiment_id=experiment_id)
    X, y, _ = cls_dataset
    with mlflow.start_run() as run:
        validation_curve(
            RandomForestClassifier(n_estimators=10, random_state=0),
            X,
            y,
            param_name="max_depth",
            param_range=[2, 4, 8],
            cv=3,
            log=True,
        )

    client = mlflow.tracking.MlflowClient()
    json_path = client.download_artifacts(run.info.run_id, "lens/panels/validation_curve.json")
    payload = json.loads(Path(json_path).read_text())
    assert payload["type"] == "validation_curve"
    assert payload["data"]["param_name"] == "max_depth"
    assert len(payload["data"]["values"]) == 3
    client.download_artifacts(run.info.run_id, "lens/panels/validation_curve.html")


def test_validation_curve_band_colors_match_lines_and_preserves_caller_xaxis(cls_dataset):
    X, y, _ = cls_dataset
    caller_xaxis = {"title": "Depth"}
    fig = validation_curve(
        RandomForestClassifier(n_estimators=10, random_state=0),
        X,
        y,
        param_name="max_depth",
        param_range=[2, 4, 8],
        cv=3,
        log_x=True,
        xaxis=caller_xaxis,
    )
    train_line, train_band, val_line, val_band = fig.data
    assert train_line.line.color == LENS_COLORWAY[0]
    assert train_band.line.color == LENS_COLORWAY[0]
    assert train_band.fillcolor == hex_to_rgba(LENS_COLORWAY[0], 0.15)
    assert val_line.line.color == LENS_COLORWAY[1]
    assert val_band.line.color == LENS_COLORWAY[1]
    assert val_band.fillcolor == hex_to_rgba(LENS_COLORWAY[1], 0.15)
    assert fig.layout.xaxis.type == "log"
    assert "type" not in caller_xaxis

    fig_none = validation_curve(
        RandomForestClassifier(n_estimators=10, random_state=0),
        X,
        y,
        param_name="max_depth",
        param_range=[2, 4, 8],
        cv=3,
        log_x=True,
        xaxis=None,
    )
    assert fig_none.layout.xaxis.type == "log"
