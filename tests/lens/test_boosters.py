"""End-to-end smoke tests for non-sklearn ML packages.

Lens panels are meant to work against:
* sklearn-compatible estimators (the common case)
* low-level XGBoost ``Booster`` (from ``xgb.train``)

LightGBM ``Booster`` coverage lives in ``test_boosters_lightgbm.py``.

These tests confirm a Booster instance flows through the classifier and
regressor panels end-to-end without the user having to drop down to
``.from_scores`` / ``.from_predictions``.

XGBoost is part of the ``[dev]`` extra so these tests run by default;
if it is missing the module skips cleanly.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.model_selection import train_test_split

xgb = pytest.importorskip("xgboost")

# Importing the panels has to come *after* importorskip so the module-level
# skip kicks in cleanly on environments without xgboost.
from model_landscape.lens._models import (  # noqa: E402
    booster_class_scores,
    booster_predict_labels,
)
from model_landscape.lens.classifier import (  # noqa: E402
    class_prediction_error,
    classification_report,
    confusion_matrix,
    discrimination_threshold,
    precision_recall,
    roc_auc,
)
from model_landscape.lens.regressor import prediction_error, residuals  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures — train Boosters once per session
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def xgb_binary_booster():
    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0, test_size=0.3)
    dtrain = xgb.DMatrix(X_tr, label=y_tr)
    booster = xgb.train(
        {"objective": "binary:logistic", "verbosity": 0},
        dtrain,
        num_boost_round=20,
    )
    return booster, X_te, y_te


@pytest.fixture(scope="session")
def xgb_multiclass_booster():
    X, y = load_iris(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0, test_size=0.3)
    dtrain = xgb.DMatrix(X_tr, label=y_tr)
    booster = xgb.train(
        {"objective": "multi:softprob", "num_class": 3, "verbosity": 0},
        dtrain,
        num_boost_round=20,
    )
    return booster, X_te, y_te


@pytest.fixture(scope="session")
def xgb_regression_booster():
    X, y = load_diabetes(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0, test_size=0.3)
    dtrain = xgb.DMatrix(X_tr, label=y_tr)
    booster = xgb.train(
        {"objective": "reg:squarederror", "verbosity": 0},
        dtrain,
        num_boost_round=30,
    )
    return booster, X_te, y_te, X_tr, y_tr


# ---------------------------------------------------------------------------
# XGBoost Booster — classification
# ---------------------------------------------------------------------------


def test_xgb_booster_roc_auc(xgb_binary_booster):
    booster, X, y = xgb_binary_booster
    fig = roc_auc(booster, X, y)
    assert len(fig.data) >= 2  # at least one ROC trace + chance diagonal


def test_xgb_booster_multiclass_roc_auc(xgb_multiclass_booster):
    booster, X, y = xgb_multiclass_booster
    fig = roc_auc(booster, X, y)
    # 3 per-class + micro + diagonal
    assert len(fig.data) == 5


def test_xgb_booster_confusion_matrix(xgb_binary_booster):
    booster, X, y = xgb_binary_booster
    fig = confusion_matrix(booster, X, y)
    cm = fig.data[0].z
    # row sums must equal class counts in the test split
    assert sum(cm[0]) + sum(cm[1]) == len(y)


def test_xgb_booster_classification_report(xgb_multiclass_booster):
    booster, X, y = xgb_multiclass_booster
    fig = classification_report(booster, X, y)
    assert fig.data[0].type == "heatmap"


def test_xgb_booster_class_prediction_error(xgb_multiclass_booster):
    booster, X, y = xgb_multiclass_booster
    fig = class_prediction_error(booster, X, y)
    assert all(t.type == "bar" for t in fig.data)


def test_xgb_booster_precision_recall(xgb_binary_booster):
    booster, X, y = xgb_binary_booster
    fig = precision_recall(booster, X, y)
    assert len(fig.data) >= 1


def test_xgb_booster_logs_artifacts(experiment_id, xgb_binary_booster):
    mlflow.set_experiment(experiment_id=experiment_id)
    booster, X, y = xgb_binary_booster
    with mlflow.start_run() as run:
        roc_auc(booster, X, y, log=True)
        confusion_matrix(booster, X, y, log=True, labels=[0, 1])

    client = mlflow.tracking.MlflowClient()
    json_path = client.download_artifacts(run.info.run_id, "lens/panels/roc_curve.json")
    payload = json.loads(Path(json_path).read_text())
    assert payload["type"] == "roc_curve"
    assert payload["data"]["n_classes"] == 2


# ---------------------------------------------------------------------------
# XGBoost Booster — regression
# ---------------------------------------------------------------------------


def test_xgb_booster_prediction_error(xgb_regression_booster):
    booster, X, y, _, _ = xgb_regression_booster
    fig = prediction_error(booster, X, y)
    # scatter + best-fit + identity
    assert len(fig.data) == 3


def test_xgb_booster_residuals_with_train_overlay(xgb_regression_booster):
    booster, X_te, y_te, X_tr, y_tr = xgb_regression_booster
    fig = residuals(booster, X_te, y_te, X_train=X_tr, y_train=y_tr)
    assert len(fig.data) == 2  # train + test


# ---------------------------------------------------------------------------
# Unsupported model types still emit a useful error
# ---------------------------------------------------------------------------


class _BareModel:
    """No predict, no predict_proba, no decision_function, not a Booster."""


def test_unsupported_model_gives_actionable_error():
    with pytest.raises(AttributeError, match="from_scores"):
        roc_auc(_BareModel(), np.zeros((4, 2)), np.array([0, 1, 0, 1]))


def test_unsupported_regressor_gives_actionable_error():
    with pytest.raises(AttributeError, match="from_predictions"):
        prediction_error(_BareModel(), np.zeros((4, 2)), np.array([1.0, 2.0, 3.0, 4.0]))


def test_xgb_logitraw_booster_margins_and_dmatrix_passthrough():
    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0, test_size=0.3)
    dtrain = xgb.DMatrix(X_tr, label=y_tr)
    dtest = xgb.DMatrix(X_te)
    booster = xgb.train(
        {"objective": "binary:logitraw", "verbosity": 0},
        dtrain,
        num_boost_round=20,
    )

    scores = booster_class_scores(booster, dtest)
    assert scores.shape == (len(y_te), 2)
    assert np.allclose(scores[:, 0], -scores[:, 1])

    _, dt_data = discrimination_threshold.__wrapped_impl__(booster, X_te, y_te, n_thresholds=40)
    assert dt_data["best_f1"] > 0.85

    fig_cm = confusion_matrix(booster, dtest, y_te)
    cm = fig_cm.data[0].z
    accuracy = (cm[0][0] + cm[1][1]) / len(y_te)
    assert accuracy > 0.85


def test_booster_class_scores_squeezes_n_by_1():
    class _FakeBooster(xgb.Booster):
        def predict(self, data, *args, **kwargs):
            return np.array([[0.2], [0.8], [0.9]])

    scores = booster_class_scores(_FakeBooster(), np.zeros((3, 2)))
    assert scores.shape == (3, 2)
    assert np.allclose(scores[:, 1], [0.2, 0.8, 0.9])
    assert np.allclose(scores[:, 0], [0.8, 0.2, 0.1])


def test_xgb_booster_confusion_matrix_reversed_labels_does_not_invert(xgb_binary_booster):
    booster, X, y = xgb_binary_booster
    fig_std = confusion_matrix(booster, X, y, labels=[0, 1])
    fig_rev = confusion_matrix(booster, X, y, labels=[1, 0])

    cm_std = [list(row) for row in fig_std.data[0].z]
    cm_rev = [list(row) for row in fig_rev.data[0].z]
    assert cm_rev == [[cm_std[1][1], cm_std[1][0]], [cm_std[0][1], cm_std[0][0]]]
    assert (cm_rev[0][0] + cm_rev[1][1]) / len(y) > 0.85


def test_xgb_multi_softmax_booster_gives_actionable_error():
    X, y = load_iris(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0, test_size=0.3)
    dtrain = xgb.DMatrix(X_tr, label=y_tr)
    booster = xgb.train(
        {"objective": "multi:softmax", "num_class": 3, "verbosity": 0},
        dtrain,
        num_boost_round=10,
    )
    with pytest.raises(ValueError, match="multi:softprob"):
        roc_auc(booster, X_te, y_te)


def test_xgb_binary_hinge_label_panels_and_score_panel_errors():
    X = np.vstack([np.full((20, 2), -2.0), np.full((20, 2), 2.0)])
    y = np.array([0] * 20 + [1] * 20)
    dmat = xgb.DMatrix(X, label=y)
    booster = xgb.train(
        {"objective": "binary:hinge", "verbosity": 0},
        dmat,
        num_boost_round=10,
    )

    raw_preds = booster.predict(dmat).astype(int)
    assert raw_preds.tolist() == y.tolist()

    fig_dmat = confusion_matrix(booster, dmat, y)
    assert [list(row) for row in fig_dmat.data[0].z] == [[20, 0], [0, 20]]

    fig_arr = confusion_matrix(booster, X, y)
    assert [list(row) for row in fig_arr.data[0].z] == [[20, 0], [0, 20]]

    df = pd.DataFrame(X, columns=["f0", "f1"])
    fig_df = confusion_matrix(booster, df, y)
    assert [list(row) for row in fig_df.data[0].z] == [[20, 0], [0, 20]]

    # Asymmetric slice verifies reversed labels reorders axes without inverting predictions.
    X_asym, y_asym = X[:35], y[:35]
    fig_std = confusion_matrix(booster, X_asym, y_asym, labels=[0, 1])
    fig_rev = confusion_matrix(booster, X_asym, y_asym, labels=[1, 0])
    assert [list(row) for row in fig_std.data[0].z] == [[20, 0], [0, 15]]
    assert [list(row) for row in fig_rev.data[0].z] == [[15, 0], [0, 20]]

    y_str = np.array(["neg"] * 20 + ["pos"] * 15)
    fig_str = confusion_matrix(booster, X_asym, y_str)
    fig_str_rev = confusion_matrix(booster, X_asym, y_str, labels=["pos", "neg"])
    assert [list(row) for row in fig_str.data[0].z] == [[20, 0], [0, 15]]
    assert [list(row) for row in fig_str_rev.data[0].z] == [[15, 0], [0, 20]]

    _, cr_data = classification_report.__wrapped_impl__(booster, X, y)
    assert all(row["f1_score"] == pytest.approx(1.0) for row in cr_data)

    fig_cpe = class_prediction_error(booster, X, y)
    assert all(t.type == "bar" for t in fig_cpe.data)

    with pytest.raises(ValueError, match="binary:hinge"):
        roc_auc(booster, X, y)
    with pytest.raises(ValueError, match="binary:hinge"):
        precision_recall(booster, X, y)
    with pytest.raises(ValueError, match="binary:hinge"):
        discrimination_threshold(booster, X, y)

    margins = booster.predict(dmat, output_margin=True)
    fig_roc = roc_auc.from_scores(y, margins)
    assert len(fig_roc.data) >= 2


def test_xgb_multi_softmax_works_on_label_panels_and_rejects_score_panels():
    X, y = load_iris(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0, test_size=0.3)
    dtrain = xgb.DMatrix(X_tr, label=y_tr)
    booster = xgb.train(
        {"objective": "multi:softmax", "num_class": 3, "verbosity": 0},
        dtrain,
        num_boost_round=15,
    )

    fig_cm = confusion_matrix(booster, X_te, y_te)
    cm = [list(row) for row in fig_cm.data[0].z]
    assert sum(sum(row) for row in cm) == len(y_te)
    assert (cm[0][0] + cm[1][1] + cm[2][2]) / len(y_te) > 0.85

    fig_rev = confusion_matrix(booster, X_te, y_te, labels=[2, 1, 0])
    cm_rev = [list(row) for row in fig_rev.data[0].z]
    assert cm_rev == [list(reversed(row)) for row in reversed(cm)]

    fig_cr = classification_report(booster, X_te, y_te)
    assert fig_cr.data[0].type == "heatmap"

    fig_cpe = class_prediction_error(booster, X_te, y_te)
    assert all(t.type == "bar" for t in fig_cpe.data)

    with pytest.raises(ValueError, match="multi:softprob"):
        roc_auc(booster, X_te, y_te)
    with pytest.raises(ValueError, match="multi:softprob"):
        precision_recall(booster, X_te, y_te)


def test_xgb_logitraw_tied_margins_and_single_column_hard_labels():
    class _TiedMarginBooster(xgb.Booster):
        def save_config(self):
            return json.dumps({"learner": {"objective": {"name": "binary:logitraw"}}})

        def predict(self, data, *args, **kwargs):
            return np.array([[-0.5], [0.0], [0.25]])

    scores = booster_class_scores(_TiedMarginBooster(), np.zeros((3, 2)))
    assert scores.shape == (3, 2)
    assert np.allclose(scores, [[0.5, -0.5], [0.0, 0.0], [-0.25, 0.25]])

    fig_cm = confusion_matrix(_TiedMarginBooster(), np.zeros((3, 2)), np.array([0, 1, 1]))
    assert [list(row) for row in fig_cm.data[0].z] == [[1, 0], [0, 2]]

    class _SingleColHingeBooster(xgb.Booster):
        def save_config(self):
            return json.dumps({"learner": {"objective": {"name": "binary:hinge"}}})

        def predict(self, data, *args, **kwargs):
            return np.array([[0.0], [1.0], [0.0], [1.0]])

    fig_hinge = confusion_matrix(
        _SingleColHingeBooster(),
        np.zeros((4, 2)),
        np.array([0, 1, 0, 1]),
    )
    assert [list(row) for row in fig_hinge.data[0].z] == [[2, 0], [0, 2]]


def test_booster_predict_labels_validation_and_numpy_classes():
    class _StubHardBooster(xgb.Booster):
        def __init__(self, output):
            super().__init__()
            self._output = output

        def save_config(self):
            return json.dumps({"learner": {"objective": {"name": "binary:hinge"}}})

        def predict(self, data, *args, **kwargs):
            return np.asarray(self._output, dtype=float)

    X = np.zeros((2, 2))
    labels = booster_predict_labels(
        _StubHardBooster([0.0, 1.0]),
        X,
        np.array(["neg", "pos"]),
    )
    assert labels.tolist() == ["neg", "pos"]

    with pytest.raises(ValueError, match="non-empty"):
        booster_predict_labels(_StubHardBooster([0.0, 1.0]), X, np.array([]))

    with pytest.raises(ValueError, match="integer-valued"):
        booster_predict_labels(_StubHardBooster([0.4, 0.6]), X, [0, 1])

    with pytest.raises(ValueError, match="non-finite"):
        booster_predict_labels(_StubHardBooster([0.0, np.nan]), X, [0, 1])

    with pytest.raises(ValueError, match="non-finite"):
        booster_predict_labels(_StubHardBooster([0.0, np.inf]), X, [0, 1])

    for bad_preds in ([-1.0], [3.0], [1e30]):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(ValueError, match="outside"):
                booster_predict_labels(_StubHardBooster(bad_preds), np.zeros((1, 2)), [0, 1])
