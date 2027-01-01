from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pytest

from model_landscape import lens
from model_landscape.lens.classifier import roc_auc


def test_quickfn_extra_logged_without_breaking_plotly_layout(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.3, 0.7, 0.9])

    with mlflow.start_run() as run:
        fig = roc_auc.from_scores(
            y_true,
            y_score,
            log=True,
            extra={"split": "validation", "fold": 2},
        )

    assert len(fig.data) >= 2
    client = mlflow.tracking.MlflowClient()
    json_path = client.download_artifacts(run.info.run_id, "lens/panels/roc_curve.json")
    payload = json.loads(Path(json_path).read_text())
    assert payload["split"] == "validation"
    assert payload["fold"] == 2


def test_quickfn_rejects_non_dict_extra():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.3, 0.7, 0.9])
    with pytest.raises(TypeError, match="extra must be a dict"):
        roc_auc.from_scores(y_true, y_score, extra="not-a-dict")  # type: ignore[arg-type]


def test_quickfn_explicit_run_id_logs_without_touching_active_run(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.3, 0.7, 0.9])

    with mlflow.start_run(run_name="target") as target_run:
        mlflow.log_metric("acc", 0.95)
        target_id = target_run.info.run_id

    client = mlflow.tracking.MlflowClient()
    target_before = client.get_run(target_id)
    assert target_before.info.status == "FINISHED"

    with mlflow.start_run(run_name="active_other") as active_run:
        active_id = active_run.info.run_id
        roc_auc.from_scores(
            y_true,
            y_score,
            log=True,
            run_id=target_id,
            extra={"origin": "posthoc"},
        )
        assert mlflow.active_run().info.run_id == active_id

    target_after = client.get_run(target_id)
    active_after = client.get_run(active_id)

    assert target_after.info.status == "FINISHED"
    assert target_after.data.tags.get("lens.panel.roc_curve") == "true"
    assert target_after.data.tags.get("lens.figure.roc_curve") == "true"
    assert "lens.panel.roc_curve" not in active_after.data.tags
    assert "lens.figure.roc_curve" not in active_after.data.tags

    json_path = client.download_artifacts(target_id, "lens/panels/roc_curve.json")
    html_path = client.download_artifacts(target_id, "lens/panels/roc_curve.html")
    payload = json.loads(Path(json_path).read_text())
    assert payload["origin"] == "posthoc"
    assert Path(html_path).read_text().lstrip().startswith("<")


def test_quickfn_log_without_active_run_or_run_id_raises():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.3, 0.7, 0.9])
    with pytest.raises(RuntimeError, match="no active MLflow run"):
        roc_auc.from_scores(y_true, y_score, log=True)


def test_quickfn_figure_tag_not_set_when_figure_upload_fails(experiment_id, monkeypatch):
    mlflow.set_experiment(experiment_id=experiment_id)
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.3, 0.7, 0.9])

    def _boom(*args, **kwargs):
        raise OSError("figure upload failed")

    monkeypatch.setattr(mlflow, "log_figure", _boom)

    with mlflow.start_run() as run:
        with pytest.raises(OSError, match="figure upload failed"):
            roc_auc.from_scores(y_true, y_score, log=True)

    stored = mlflow.tracking.MlflowClient().get_run(run.info.run_id)
    assert stored.data.tags.get("lens.panel.roc_curve") == "true"
    assert "lens.figure.roc_curve" not in stored.data.tags


def test_lens_submodules_define_complete_all():
    modules = [
        lens,
        lens.classifier,
        lens.cost,
        lens.drift,
        lens.experiment,
        lens.export,
        lens.feature_importance,
        lens.model_selection,
        lens.panels,
        lens.regressor,
        lens.summary,
    ]
    for mod in modules:
        assert hasattr(mod, "__all__"), f"{mod.__name__} missing __all__"
        for name in mod.__all__:
            assert hasattr(mod, name), f"{mod.__name__}.__all__ lists missing {name!r}"
    assert "save_snapshot" in lens.drift.__all__
