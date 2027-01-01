from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from scipy import sparse
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

shap = pytest.importorskip("shap")

from model_landscape.lens import feature_importance  # noqa: E402
from model_landscape.lens.feature_importance import _is_tree_model, _subsample  # noqa: E402


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(
        n_samples=80,
        n_features=6,
        n_informative=4,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=0,
    )
    names = [f"f{i}" for i in range(X.shape[1])]
    return X, y, names


@pytest.fixture(scope="module")
def fitted_rf(data):
    X, y, _ = data
    return RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)


def test_autodetect_tree_vs_kernel(data, fitted_rf):
    X, y, _ = data
    lr = LogisticRegression(max_iter=500).fit(X, y)
    assert _is_tree_model(fitted_rf) is True
    assert _is_tree_model(lr) is False


def test_tree_explainer_multiclass(data, fitted_rf):
    X, _, names = data
    fig = feature_importance.shap_importance(fitted_rf, X, feature_names=names, max_samples=40)
    assert isinstance(fig, go.Figure)
    assert fig.data[0].type == "bar"
    xs = list(fig.data[0].x)
    assert len(xs) == len(names)
    assert all(v >= 0 for v in xs)  # mean |SHAP| is non-negative
    assert xs == sorted(xs, reverse=True)  # sorted descending


def test_kernel_explainer_fallback(data):
    X, y, names = data
    lr = LogisticRegression(max_iter=500).fit(X, y)
    fig = feature_importance.shap_importance(
        lr, X, feature_names=names, max_samples=10, background_samples=20, nsamples=64
    )
    assert isinstance(fig, go.Figure)
    assert len(fig.data[0].x) == len(names)


def test_from_shap_values_handles_list_and_3d():
    names = ["a", "b", "c"]
    # per-class list of (n_samples, n_features)
    sv_list = [np.ones((5, 3)), np.full((5, 3), 2.0)]
    fig = feature_importance.shap_importance.from_shap_values(names, sv_list, top_n=2)
    assert len(fig.data[0].y) == 2
    # 3-D (n_samples, n_features, n_classes)
    sv_3d = np.ones((5, 3, 2))
    fig2 = feature_importance.shap_importance.from_shap_values(names, sv_3d)
    assert len(fig2.data[0].y) == 3


def test_explicit_explainer_and_top_n(data, fitted_rf):
    X, _, names = data
    fig = feature_importance.shap_importance(
        fitted_rf, X, feature_names=names, explainer="tree", top_n=3
    )
    assert len(fig.data[0].x) == 3


def test_array_without_feature_names_raises(data, fitted_rf):
    X, _, _ = data
    with pytest.raises(ValueError):
        feature_importance.shap_importance(fitted_rf, X, max_samples=10)


def test_shap_importance_logs_artifacts(experiment_id, data, fitted_rf):
    X, _, names = data
    mlflow.set_experiment(experiment_id=experiment_id)
    with mlflow.start_run() as run:
        feature_importance.shap_importance(
            fitted_rf, X, feature_names=names, max_samples=20, top_n=4, log=True
        )
    client = mlflow.tracking.MlflowClient()
    json_path = client.download_artifacts(run.info.run_id, "lens/panels/feature_importance.json")
    payload = json.loads(Path(json_path).read_text())
    assert payload["type"] == "feature_importance"
    assert payload["top_n"] == 4
    assert len(payload["data"]) == 4
    client.download_artifacts(run.info.run_id, "lens/panels/feature_importance.html")


def test_subsample_is_random_and_reproducible_for_ordered_data():
    df = pd.DataFrame({"idx": np.arange(200), "val": np.arange(200, dtype=float)})
    s1 = _subsample(df, 20, random_state=42)
    s2 = _subsample(df, 20, random_state=42)
    s3 = _subsample(df, 20, random_state=7)

    assert len(s1) == 20
    assert s1["idx"].tolist() == s2["idx"].tolist()
    assert s1["idx"].tolist() != list(range(20))  # not biased head()
    assert s1["idx"].max() > 100
    assert s1["idx"].tolist() != s3["idx"].tolist()

    arr = np.arange(200).reshape(100, 2)
    a1 = _subsample(arr, 15, random_state=0)
    a2 = _subsample(arr, 15, random_state=0)
    assert a1.shape == (15, 2)
    assert np.array_equal(a1, a2)
    assert not np.array_equal(a1, arr[:15])

    sp = sparse.csr_matrix(arr)
    sp_sub = _subsample(sp, 15, random_state=0)
    assert sparse.issparse(sp_sub)
    assert sp_sub.shape == (15, 2)
    assert np.array_equal(sp_sub.toarray(), a1)


def test_from_shap_values_supports_shap_explanation_objects():
    values_2d = np.array([[1.0, -3.0, 2.0], [1.0, -1.0, 4.0]])
    expl = shap.Explanation(values=values_2d, feature_names=["a", "b", "c"])

    # Single-argument form pulls feature_names from Explanation
    fig_single = feature_importance.shap_importance.from_shap_values(expl)
    assert list(fig_single.data[0].y) == ["c", "b", "a"]
    assert list(fig_single.data[0].x) == pytest.approx([3.0, 2.0, 1.0])

    # Explicit None feature_names pulls from Explanation
    fig_none = feature_importance.shap_importance.from_shap_values(None, expl, top_n=2)
    assert list(fig_none.data[0].y) == ["c", "b"]

    # 3-D multiclass Explanation with explicit feature names override
    values_3d = np.ones((5, 3, 2))
    values_3d[:, 1, :] = 5.0
    expl_3d = shap.Explanation(values=values_3d, feature_names=["x", "y", "z"])
    fig_3d = feature_importance.shap_importance.from_shap_values(["f0", "f1", "f2"], expl_3d)
    assert list(fig_3d.data[0].y)[0] == "f1"
