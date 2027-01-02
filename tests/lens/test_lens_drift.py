import errno
import json
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.protos.databricks_pb2 import (
    PERMISSION_DENIED,
    RESOURCE_DOES_NOT_EXIST,
    TEMPORARILY_UNAVAILABLE,
)

from model_landscape.lens.drift import (
    _build_categorical_sketch,
    _build_numeric_sketch,
    _compare_categorical_sketches,
    _compare_numeric_sketches,
    _compute_ks_from_sketches,
    classify_drift,
    compute_psi,
    log_drift,
    save_snapshot,
)


def test_compute_psi_identical_distributions():
    rng = np.random.default_rng(42)
    data = rng.normal(0, 1, size=5000)
    psi = compute_psi(data, data)
    assert psi < 0.01


def test_compute_psi_shifted_distribution():
    rng = np.random.default_rng(42)
    ref = rng.normal(0, 1, size=5000)
    shifted = rng.normal(2, 1, size=5000)
    psi = compute_psi(ref, shifted)
    assert psi > 0.25


def test_classify_drift_thresholds():
    assert classify_drift(0.05) == "low"
    assert classify_drift(0.15) == "moderate"
    assert classify_drift(0.30) == "high"


def test_log_drift_creates_artifact(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    rng = np.random.default_rng(42)

    ref_features = pd.DataFrame(
        {
            "age": rng.normal(40, 10, 1000),
            "income": rng.normal(50000, 15000, 1000),
        }
    )
    ref_preds = rng.random(1000)

    with mlflow.start_run(run_name="reference"):
        mlflow.log_metric("auc", 0.9)
        log_drift(
            reference_run_id="none",
            features=ref_features,
            predictions=ref_preds,
            reference_features=ref_features,
            reference_predictions=ref_preds,
        )
        ref_run_id = mlflow.active_run().info.run_id

    cur_features = pd.DataFrame(
        {
            "age": rng.normal(45, 10, 1000),
            "income": rng.normal(40000, 15000, 1000),
        }
    )
    cur_preds = rng.random(1000) + 0.1

    with mlflow.start_run(run_name="drifted") as run:
        result = log_drift(
            reference_run_id=ref_run_id,
            features=cur_features,
            predictions=cur_preds,
            reference_features=ref_features,
            reference_predictions=ref_preds,
        )

    assert result["reference_run_id"] == ref_run_id
    assert len(result["features"]) == 2
    assert all(f["name"] in ("age", "income") for f in result["features"])
    assert result["prediction_shift"] is not None
    assert "psi" in result["prediction_shift"]

    client = mlflow.tracking.MlflowClient()
    stored = client.get_run(run.info.run_id)
    assert stored.data.tags.get("lens.has_drift") == "true"


def test_log_drift_without_predictions(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    rng = np.random.default_rng(42)

    ref_features = pd.DataFrame({"x": rng.normal(0, 1, 500)})
    cur_features = pd.DataFrame({"x": rng.normal(1, 1, 500)})

    with mlflow.start_run():
        result = log_drift(
            reference_run_id="none",
            features=cur_features,
            reference_features=ref_features,
        )

    assert len(result["features"]) == 1
    assert result["prediction_shift"] is None


def test_drift_snapshot_roundtrip(experiment_id):
    """Verify that a run's snapshot can be loaded by a subsequent drift call."""
    mlflow.set_experiment(experiment_id=experiment_id)
    rng = np.random.default_rng(42)

    features_v1 = pd.DataFrame(
        {
            "a": rng.normal(0, 1, 500),
            "b": rng.normal(10, 2, 500),
        }
    )

    with mlflow.start_run(run_name="v1") as run_v1:
        log_drift(
            reference_run_id="bootstrap",
            features=features_v1,
            predictions=rng.random(500),
            reference_features=features_v1,
            reference_predictions=rng.random(500),
        )
        v1_id = run_v1.info.run_id

    features_v2 = pd.DataFrame(
        {
            "a": rng.normal(0.5, 1, 500),
            "b": rng.normal(12, 2, 500),
        }
    )

    with mlflow.start_run(run_name="v2"):
        result = log_drift(
            reference_run_id=v1_id,
            features=features_v2,
        )

    assert len(result["features"]) == 2
    assert all(f["psi"] >= 0 for f in result["features"])


def _strict_loads(text: str):
    def _reject_constant(token: str):
        raise ValueError(f"Non-standard JSON token: {token}")

    return json.loads(text, parse_constant=_reject_constant)


def test_save_snapshot_and_unequal_missingness_roundtrip(experiment_id):
    """Columns with different null counts must round-trip cleanly without length errors."""
    mlflow.set_experiment(experiment_id=experiment_id)
    ref_df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, None, 30.0]})
    cur_df = pd.DataFrame({"a": [1.5, 2.5, 3.5], "b": [12.0, 20.0, None]})

    with mlflow.start_run(run_name="ref") as ref_run:
        snap = save_snapshot(ref_df, predictions=np.array([0.1, 0.5, 0.9]))
        ref_id = ref_run.info.run_id

    assert snap["schema_version"] == "2"
    assert snap["feature_stats"]["a"]["null_count"] == 0
    assert snap["feature_stats"]["b"]["null_count"] == 1
    assert "values" not in snap["feature_stats"]["a"]

    with mlflow.start_run(run_name="cur"):
        result = log_drift(
            reference_run_id=ref_id,
            features=cur_df,
            predictions=np.array([0.2, 0.6, 0.8]),
        )

    by_name = {f["name"]: f for f in result["features"]}
    assert set(by_name) == {"a", "b"}
    assert by_name["b"]["ref_null_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert by_name["b"]["cur_null_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert all(np.isfinite(f["psi"]) and np.isfinite(f["ks_statistic"]) for f in result["features"])
    assert result["prediction_shift"] is not None
    assert np.isfinite(result["prediction_shift"]["ks_statistic"])


def test_drift_handles_all_null_nan_and_inf_values(experiment_id):
    """All-null numeric columns, NaN predictions, and ±Inf produce strict JSON without crashes."""
    mlflow.set_experiment(experiment_id=experiment_id)
    ref_df = pd.DataFrame(
        {
            "all_null": [np.nan] * 5,
            "with_inf": [1.0, np.inf, -np.inf, 2.0, 3.0],
        }
    )
    cur_df = pd.DataFrame(
        {
            "all_null": [np.nan] * 5,
            "with_inf": [1.5, 2.5, np.inf, 3.5, 4.5],
        }
    )
    ref_preds = np.array([0.2, np.nan, np.inf, 0.4, 0.6])
    cur_preds = np.array([0.3, -np.inf, 0.5, 0.7, 0.8])

    with mlflow.start_run(run_name="ref") as ref_run:
        snap = save_snapshot(ref_df, predictions=ref_preds)
        ref_id = ref_run.info.run_id

    assert snap["feature_stats"]["all_null"]["count"] == 0
    assert snap["feature_stats"]["all_null"]["mean"] is None
    assert snap["feature_stats"]["with_inf"]["non_finite_count"] == 2
    assert snap["prediction_stats"]["null_count"] == 1
    assert snap["prediction_stats"]["non_finite_count"] == 1

    client = mlflow.tracking.MlflowClient()
    snap_path = client.download_artifacts(ref_id, "lens/drift_snapshot.json")
    _strict_loads(Path(snap_path).read_text())

    with mlflow.start_run(run_name="cur") as cur_run:
        result = log_drift(reference_run_id=ref_id, features=cur_df, predictions=cur_preds)

    assert [f["name"] for f in result["features"]] == ["with_inf"]
    assert result["prediction_shift"] is not None
    drift_path = client.download_artifacts(cur_run.info.run_id, "lens/drift.json")
    _strict_loads(Path(drift_path).read_text())


def test_drift_handles_constant_features(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    ref_df = pd.DataFrame({"same": [5.0, 5.0, 5.0], "shifted": [5.0, 5.0, 5.0]})
    cur_df = pd.DataFrame({"same": [5.0, 5.0, 5.0], "shifted": [10.0, 10.0, 10.0]})

    with mlflow.start_run(run_name="ref") as ref_run:
        save_snapshot(ref_df)
        ref_id = ref_run.info.run_id

    with mlflow.start_run(run_name="cur"):
        result = log_drift(reference_run_id=ref_id, features=cur_df)

    by_name = {f["name"]: f for f in result["features"]}
    assert by_name["same"]["psi"] == 0.0
    assert by_name["same"]["ks_statistic"] == 0.0
    assert by_name["same"]["status"] == "low"
    assert by_name["shifted"]["psi"] > 0.25
    assert by_name["shifted"]["ks_statistic"] == 1.0
    assert by_name["shifted"]["status"] == "high"


def test_drift_categorical_topk_and_schema_changes(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    ref_df = pd.DataFrame(
        {
            "cat": ["a", "a", "a", "b", "b", "c", "d", None],
            "removed_col": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        }
    )
    cur_df = pd.DataFrame(
        {
            "cat": ["d", "d", "d", "c", "c", "b", "a", None],
            "added_col": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        }
    )

    with mlflow.start_run(run_name="ref") as ref_run:
        snap = save_snapshot(ref_df, top_k=2)
        ref_id = ref_run.info.run_id

    cat_sketch = snap["feature_stats"]["cat"]
    assert cat_sketch["kind"] == "categorical"
    assert cat_sketch["null_count"] == 1
    assert cat_sketch["total_count"] == 8
    assert "__OTHER__" in cat_sketch["value_counts"]
    assert cat_sketch["value_counts"]["__OTHER__"] == 2

    with mlflow.start_run(run_name="cur"):
        result = log_drift(reference_run_id=ref_id, features=cur_df, top_k=2)

    assert len(result["features"]) == 1
    assert result["features"][0]["name"] == "cat"
    assert result["features"][0]["kind"] == "categorical"
    assert result["features"][0]["psi"] > 0.0
    assert result["schema_changes"] == {"added": ["added_col"], "removed": ["removed_col"]}


def test_drift_empty_dataframe(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    empty = pd.DataFrame()
    with mlflow.start_run(run_name="ref") as ref_run:
        snap = save_snapshot(empty)
        ref_id = ref_run.info.run_id
    assert snap["n_rows"] == 0
    assert snap["feature_stats"] == {}

    with mlflow.start_run(run_name="cur"):
        result = log_drift(reference_run_id=ref_id, features=empty)
    assert result["features"] == []


def test_legacy_v1_unequal_length_snapshot_compatibility(experiment_id):
    """Legacy v1 snapshots with unequal-length value arrays must load cleanly."""
    mlflow.set_experiment(experiment_id=experiment_id)
    v1_snapshot = {
        "lens_version": "0.4.0",
        "schema_version": "1",
        "feature_stats": {
            "a": {"mean": 2.0, "std": 0.8, "min": 1.0, "max": 3.0, "values": [1.0, 2.0, 3.0]},
            "b": {"mean": 20.0, "std": 10.0, "min": 10.0, "max": 30.0, "values": [10.0, 30.0]},
        },
        "prediction_stats": {"mean": 0.5, "std": 0.2, "values": [0.2, 0.8]},
    }

    with mlflow.start_run(run_name="legacy_v1") as v1_run:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "drift_snapshot.json"
            p.write_text(json.dumps(v1_snapshot))
            mlflow.log_artifact(str(p), artifact_path="lens")
        v1_id = v1_run.info.run_id

    cur_df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [15.0, 25.0, 35.0]})
    with mlflow.start_run(run_name="cur"):
        result = log_drift(
            reference_run_id=v1_id,
            features=cur_df,
            predictions=np.array([0.3, 0.5, 0.7]),
        )

    assert {f["name"] for f in result["features"]} == {"a", "b"}
    assert result["prediction_shift"] is not None


def test_missing_vs_malformed_snapshot_errors(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    cur_df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})

    with mlflow.start_run(run_name="no_snapshot") as missing_run:
        mlflow.log_metric("acc", 0.9)
        missing_id = missing_run.info.run_id

    with mlflow.start_run(run_name="check_missing"):
        with pytest.raises(FileNotFoundError, match="No drift snapshot found"):
            log_drift(reference_run_id=missing_id, features=cur_df)

    with mlflow.start_run(run_name="bad_json") as bad_json_run:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "drift_snapshot.json"
            p.write_text("{not valid json")
            mlflow.log_artifact(str(p), artifact_path="lens")
        bad_json_id = bad_json_run.info.run_id

    with mlflow.start_run(run_name="check_bad_json"):
        with pytest.raises(ValueError, match="Malformed drift snapshot JSON"):
            log_drift(reference_run_id=bad_json_id, features=cur_df)

    bad_schema = {
        "schema_version": "2",
        "feature_stats": {
            "a": {
                "kind": "numeric",
                "count": 5,
                "histogram": {"edges": [0.0, 1.0], "counts": [2, 3]},
            }
        },
    }
    with mlflow.start_run(run_name="bad_schema") as bad_schema_run:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "drift_snapshot.json"
            p.write_text(json.dumps(bad_schema))
            mlflow.log_artifact(str(p), artifact_path="lens")
        bad_schema_id = bad_schema_run.info.run_id

    with mlflow.start_run(run_name="check_bad_schema"):
        with pytest.raises(ValueError, match="Malformed drift snapshot"):
            log_drift(reference_run_id=bad_schema_id, features=cur_df)

    bad_2d_schema = {
        "schema_version": "2",
        "feature_stats": {
            "a": {
                "kind": "numeric",
                "count": 2,
                "histogram": {"edges": [[0.0], [1.0]], "counts": [[2]]},
            }
        },
    }
    with mlflow.start_run(run_name="bad_2d_schema") as bad_2d_run:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "drift_snapshot.json"
            p.write_text(json.dumps(bad_2d_schema))
            mlflow.log_artifact(str(p), artifact_path="lens")
        bad_2d_id = bad_2d_run.info.run_id

    with mlflow.start_run(run_name="check_bad_2d_schema"):
        with pytest.raises(ValueError, match="1-D arrays"):
            log_drift(reference_run_id=bad_2d_id, features=cur_df)


def test_snapshot_size_is_bounded_on_50k_rows(experiment_id):
    """Compact v2 snapshots must stay small even for 50,000 rows."""
    mlflow.set_experiment(experiment_id=experiment_id)
    rng = np.random.default_rng(7)
    n = 50_000
    df = pd.DataFrame({f"f{i}": rng.normal(i, 1.0, size=n) for i in range(5)})
    preds = rng.random(n)

    with mlflow.start_run(run_name="large") as run:
        snap = save_snapshot(df, predictions=preds)
        run_id = run.info.run_id

    assert snap["schema_version"] == "2"
    assert snap["n_rows"] == n
    assert all("sample" not in s and "values" not in s for s in snap["feature_stats"].values())

    client = mlflow.tracking.MlflowClient()
    snap_path = Path(client.download_artifacts(run_id, "lens/drift_snapshot.json"))
    assert snap_path.stat().st_size < 32_768

    with mlflow.start_run(run_name="large_with_sample"):
        snap_s1 = save_snapshot(df, include_raw_sample=True, max_sample_size=250)
        snap_s2 = save_snapshot(df, include_raw_sample=True, max_sample_size=250)
    assert len(snap_s1["feature_stats"]["f0"]["sample"]) == 250
    assert snap_s1["feature_stats"]["f0"]["sample"] == snap_s2["feature_stats"]["f0"]["sample"]


def test_log_drift_does_not_set_tag_when_artifact_write_fails(experiment_id, monkeypatch):
    mlflow.set_experiment(experiment_id=experiment_id)
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})

    def _boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("model_landscape.lens.drift.log_json_artifact", _boom)

    with mlflow.start_run() as run:
        with pytest.raises(OSError, match="disk full"):
            log_drift("none", features=df, reference_features=df)

    stored = mlflow.tracking.MlflowClient().get_run(run.info.run_id)
    assert "lens.has_drift" not in stored.data.tags


def test_numeric_drift_preserves_right_inclusive_reference_max_boundary(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    ref_vals = np.r_[np.arange(5000, dtype=float), np.full(5000, 5000.0)]
    cur_vals = ref_vals.copy()
    cur_vals[-1] = 5001.0

    with mlflow.start_run(run_name="ref_max_ties") as ref_run:
        save_snapshot(pd.DataFrame({"x": ref_vals}))
        ref_id = ref_run.info.run_id

    with mlflow.start_run(run_name="cur_one_row_above_max"):
        result = log_drift(reference_run_id=ref_id, features=pd.DataFrame({"x": cur_vals}))

    feat = result["features"][0]
    assert feat["status"] == "low"
    assert feat["psi"] < 0.05
    assert feat["ks_statistic"] < 0.05

    with mlflow.start_run(run_name="cur_identical_max_ties"):
        identical = log_drift(reference_run_id=ref_id, features=pd.DataFrame({"x": ref_vals}))

    assert identical["features"][0]["psi"] == 0.0
    assert identical["features"][0]["ks_statistic"] == 0.0
    assert identical["features"][0]["status"] == "low"

    ref_sketch, _ = _build_numeric_sketch(ref_vals, n_bins=20)
    cur_sketch, _ = _build_numeric_sketch(cur_vals, n_bins=20)
    sketch_only = _compare_numeric_sketches(ref_sketch, cur_sketch, cur_raw=None)
    assert sketch_only is not None
    assert sketch_only["psi"] < 0.1
    assert classify_drift(sketch_only["psi"]) == "low"

    min_ref = np.r_[np.full(5000, 0.0), np.arange(1, 5001, dtype=float)]
    min_cur = min_ref.copy()
    min_cur[0] = -1.0
    min_ref_sketch, _ = _build_numeric_sketch(min_ref, n_bins=20)
    min_cur_sketch, min_cur_raw = _build_numeric_sketch(min_cur, n_bins=20)
    min_metrics = _compare_numeric_sketches(min_ref_sketch, min_cur_sketch, cur_raw=min_cur_raw)
    assert min_metrics is not None
    assert min_metrics["psi"] < 0.05

    shifted = ref_vals + 10_000.0
    shift_sketch, shift_raw = _build_numeric_sketch(shifted, n_bins=20)
    shift_metrics = _compare_numeric_sketches(ref_sketch, shift_sketch, cur_raw=shift_raw)
    assert shift_metrics is not None
    assert shift_metrics["psi"] > 0.25
    assert classify_drift(shift_metrics["psi"]) == "high"
    assert shift_metrics["ks"] == pytest.approx(1.0, abs=1e-6)


def test_categorical_topk_boundary_tie_flip_remains_low_drift(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    cats = [f"c{i:02d}" for i in range(51) for _ in range(100)]
    cur_cats = list(cats)
    cur_cats[cur_cats.index("c49")] = "c50"

    ref_df = pd.DataFrame({"cat": cats})
    cur_df = pd.DataFrame({"cat": cur_cats})

    with mlflow.start_run(run_name="ref_cat_ties") as ref_run:
        save_snapshot(ref_df, predictions=pd.Series(cats), top_k=50)
        ref_id = ref_run.info.run_id

    with mlflow.start_run(run_name="cur_cat_tie_flip") as cur_run:
        result = log_drift(
            reference_run_id=ref_id,
            features=cur_df,
            predictions=pd.Series(cur_cats),
            top_k=50,
        )
        cur_id = cur_run.info.run_id

    feat = result["features"][0]
    assert feat["status"] == "low"
    assert feat["psi"] < 0.05
    assert result["prediction_shift"] is not None
    assert result["prediction_shift"]["status"] == "low"
    assert result["prediction_shift"]["psi"] < 0.05

    client = mlflow.tracking.MlflowClient()
    snap_path = client.download_artifacts(cur_id, "lens/drift_snapshot.json")
    saved_snap = json.loads(Path(snap_path).read_text(encoding="utf-8"))
    cur_vc = saved_snap["feature_stats"]["cat"]["value_counts"]
    assert cur_vc["c50"] == 101
    assert "c49" not in cur_vc
    assert cur_vc["__OTHER__"] == 99

    ref_sketch = _build_categorical_sketch(ref_df["cat"], top_k=50)
    cur_sketch = _build_categorical_sketch(cur_df["cat"], top_k=50)
    sketch_only = _compare_categorical_sketches(ref_sketch, cur_sketch, cur_raw=None)
    assert sketch_only is not None
    assert sketch_only["psi"] < 0.05
    assert classify_drift(sketch_only["psi"]) == "low"


def test_categorical_alignment_preserves_unseen_categories_and_null_bucket():
    ref_small = pd.Series(["A", "B"] * 50)
    cur_unseen = pd.Series(["A"] * 40 + ["B"] * 40 + ["C"] * 20)
    unseen_metrics = _compare_categorical_sketches(
        _build_categorical_sketch(ref_small, top_k=50),
        _build_categorical_sketch(cur_unseen, top_k=50),
        cur_raw=cur_unseen,
    )
    assert unseen_metrics is not None
    assert unseen_metrics["psi"] > 0.25

    ref_no_null = pd.Series(["a"] * 40 + ["b"] * 30 + ["c"] * 20 + ["d"] * 10)
    cur_with_null = pd.Series(["a"] * 20 + ["b"] * 15 + ["c"] * 10 + ["d"] * 5 + [None] * 50)
    ref_null_sketch = _build_categorical_sketch(ref_no_null, top_k=2)
    cur_null_sketch = _build_categorical_sketch(cur_with_null, top_k=2)
    raw_null_metrics = _compare_categorical_sketches(
        ref_null_sketch,
        cur_null_sketch,
        cur_raw=cur_with_null,
    )
    sketch_null_metrics = _compare_categorical_sketches(
        ref_null_sketch,
        cur_null_sketch,
        cur_raw=None,
    )
    assert raw_null_metrics is not None and raw_null_metrics["psi"] > 0.25
    assert sketch_null_metrics is not None and sketch_null_metrics["psi"] > 0.25


@pytest.mark.parametrize(
    ("exc", "expected_type"),
    [
        (TimeoutError("artifact download timed out"), TimeoutError),
        (PermissionError("access denied"), PermissionError),
        (
            mlflow.exceptions.MlflowException(
                "service unavailable",
                error_code=TEMPORARILY_UNAVAILABLE,
            ),
            mlflow.exceptions.MlflowException,
        ),
        (
            mlflow.exceptions.MlflowException(
                "forbidden",
                error_code=PERMISSION_DENIED,
            ),
            mlflow.exceptions.MlflowException,
        ),
    ],
)
def test_snapshot_download_propagates_non_missing_errors(
    experiment_id, monkeypatch, exc, expected_type
):
    mlflow.set_experiment(experiment_id=experiment_id)
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    preds = np.array([0.1, 0.5, 0.9])

    def _fail_download(*args, **kwargs):
        raise exc

    monkeypatch.setattr(mlflow.tracking.MlflowClient, "download_artifacts", _fail_download)

    with mlflow.start_run(run_name="direct_load_error"):
        with pytest.raises(expected_type):
            log_drift(reference_run_id="fake-run", features=df)

    with mlflow.start_run(run_name="optional_pred_snapshot_error"):
        with pytest.raises(expected_type):
            log_drift(
                reference_run_id="fake-run",
                features=df,
                predictions=preds,
                reference_features=df,
            )


@pytest.mark.parametrize(
    "exc",
    [
        FileNotFoundError("no such artifact"),
        OSError(errno.ENOENT, "No such file or directory"),
        mlflow.exceptions.MlflowException(
            "artifact missing",
            error_code=RESOURCE_DOES_NOT_EXIST,
        ),
    ],
)
def test_snapshot_download_treats_genuine_missing_artifact_as_not_found(
    experiment_id, monkeypatch, exc
):
    mlflow.set_experiment(experiment_id=experiment_id)
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    preds = np.array([0.1, 0.5, 0.9])

    def _missing_download(*args, **kwargs):
        raise exc

    monkeypatch.setattr(mlflow.tracking.MlflowClient, "download_artifacts", _missing_download)

    with mlflow.start_run(run_name="missing_required"):
        with pytest.raises(FileNotFoundError, match="No drift snapshot found"):
            log_drift(reference_run_id="fake-run", features=df)

    with mlflow.start_run(run_name="missing_optional_preds"):
        result = log_drift(
            reference_run_id="fake-run",
            features=df,
            predictions=preds,
            reference_features=df,
        )

    assert result["prediction_shift"] is None


def test_categorical_sketch_only_both_truncated_detects_real_shifts():
    ref_base = {
        "kind": "categorical",
        "top_k": 2,
        "n_unique": 5,
        "null_count": 0,
        "value_counts": {"a": 40, "b": 30, "__OTHER__": 30},
    }
    identical = _compare_categorical_sketches(ref_base, ref_base, cur_raw=None)
    assert identical is not None
    assert identical["psi"] == pytest.approx(0.0, abs=1e-9)

    cur_disjoint = {
        "kind": "categorical",
        "top_k": 2,
        "n_unique": 5,
        "null_count": 0,
        "value_counts": {"x": 40, "y": 30, "__OTHER__": 30},
    }
    disjoint = _compare_categorical_sketches(ref_base, cur_disjoint, cur_raw=None)
    assert disjoint is not None
    assert disjoint["psi"] > 0.25
    assert classify_drift(disjoint["psi"]) == "high"

    ref_40 = {
        "kind": "categorical",
        "top_k": 2,
        "n_unique": 5,
        "null_count": 0,
        "value_counts": {"a": 50, "b": 40, "__OTHER__": 10},
    }
    cur_40 = {
        "kind": "categorical",
        "top_k": 2,
        "n_unique": 5,
        "null_count": 0,
        "value_counts": {"a": 50, "x": 40, "__OTHER__": 10},
    }
    shifted_40 = _compare_categorical_sketches(ref_40, cur_40, cur_raw=None)
    assert shifted_40 is not None
    assert shifted_40["psi"] > 0.25
    assert classify_drift(shifted_40["psi"]) == "high"


def test_numeric_ks_consistent_on_constant_ref_and_far_outlier():
    ref_const = np.full(100, 5.0)
    cur_one_shift = np.r_[np.full(99, 5.0), np.array([6.0])]
    ref_c_sketch, _ = _build_numeric_sketch(ref_const, n_bins=20)
    cur_c_sketch, cur_c_raw = _build_numeric_sketch(cur_one_shift, n_bins=20)
    const_metrics = _compare_numeric_sketches(ref_c_sketch, cur_c_sketch, cur_raw=cur_c_raw)
    assert const_metrics is not None
    assert const_metrics["ks"] == pytest.approx(0.01, abs=1e-6)

    ref_tied = np.r_[np.arange(5000, dtype=float), np.full(5000, 5000.0)]
    cur_far = ref_tied.copy()
    cur_far[-1] = 1_000_000.0
    ref_t_sketch, _ = _build_numeric_sketch(ref_tied, n_bins=20)
    cur_t_sketch, cur_t_raw = _build_numeric_sketch(cur_far, n_bins=20)
    far_metrics = _compare_numeric_sketches(ref_t_sketch, cur_t_sketch, cur_raw=cur_t_raw)
    assert far_metrics is not None
    assert far_metrics["ks"] == pytest.approx(0.0001, abs=1e-6)
    assert far_metrics["psi"] < 0.05
    assert classify_drift(far_metrics["psi"]) == "low"


def test_numeric_extreme_finite_span_sketches_remain_finite():
    extreme_wide = {
        "kind": "numeric",
        "count": 2,
        "histogram": {"edges": [-1e308, 1e308], "counts": [2]},
    }
    extreme_split = {
        "kind": "numeric",
        "count": 2,
        "histogram": {"edges": [-1e308, 0.5e308, 1e308], "counts": [1, 1]},
    }
    const_zero = {
        "kind": "numeric",
        "count": 2,
        "histogram": {"edges": [0.0, 0.0], "counts": [2]},
    }

    m_rev = _compare_numeric_sketches(extreme_split, extreme_wide, cur_raw=None)
    assert m_rev is not None
    assert all(np.isfinite(v) for v in m_rev.values())
    assert m_rev["psi"] > 0.0
    assert m_rev["ks"] == pytest.approx(0.25, abs=1e-6)

    m_fwd = _compare_numeric_sketches(
        extreme_wide, extreme_split, cur_raw=np.array([-1e308, 1e308])
    )
    assert m_fwd is not None
    assert all(np.isfinite(v) for v in m_fwd.values())

    m_const = _compare_numeric_sketches(const_zero, extreme_wide, cur_raw=None)
    assert m_const is not None
    assert all(np.isfinite(v) for v in m_const.values())


def test_snapshot_download_missing_message_ignores_path_keywords(experiment_id, monkeypatch):
    mlflow.set_experiment(experiment_id=experiment_id)
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    preds = np.array([0.1, 0.5, 0.9])

    missing_with_path_keywords = [
        mlflow.exceptions.MlflowException(
            "No such file or directory: '/tmp/timeout/permission/lens/drift_snapshot.json'"
        ),
        OSError("No such file or directory: '/tmp/permission/timeout/lens/drift_snapshot.json'"),
    ]
    for exc in missing_with_path_keywords:

        def _raise_missing(*args, _exc=exc, **kwargs):
            raise _exc

        monkeypatch.setattr(mlflow.tracking.MlflowClient, "download_artifacts", _raise_missing)
        with mlflow.start_run(run_name="missing_path_keyword_required"):
            with pytest.raises(FileNotFoundError, match="No drift snapshot found"):
                log_drift(reference_run_id="fake-run", features=df)
        with mlflow.start_run(run_name="missing_path_keyword_optional"):
            result = log_drift(
                reference_run_id="fake-run",
                features=df,
                predictions=preds,
                reference_features=df,
            )
        assert result["prediction_shift"] is None

    non_missing_internal = [
        mlflow.exceptions.MlflowException("Internal database error"),
        mlflow.exceptions.MlflowException(
            "Permission denied: '/tmp/not_found/lens/drift_snapshot.json'"
        ),
    ]
    for exc in non_missing_internal:

        def _raise_internal(*args, _exc=exc, **kwargs):
            raise _exc

        monkeypatch.setattr(mlflow.tracking.MlflowClient, "download_artifacts", _raise_internal)
        with mlflow.start_run(run_name="non_missing_internal_error"):
            with pytest.raises(mlflow.exceptions.MlflowException):
                log_drift(
                    reference_run_id="fake-run",
                    features=df,
                    predictions=preds,
                    reference_features=df,
                )


def test_numeric_ks_matches_scipy_across_skewed_outlier_shifted_and_binary(experiment_id):
    scipy_stats = pytest.importorskip("scipy.stats")
    mlflow.set_experiment(experiment_id=experiment_id)

    rng = np.random.default_rng(42)
    n = 5000

    outlier_cur = rng.normal(3.0, 1.0, size=n)
    outlier_cur[0] = 1_000_000.0

    cases: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "lognormal_identical": (
            rng.lognormal(0.0, 2.0, size=n),
            rng.lognormal(0.0, 2.0, size=n),
        ),
        "lognormal_x3": (
            rng.lognormal(0.0, 2.0, size=n),
            rng.lognormal(0.0, 2.0, size=n) * 3.0,
        ),
        "normal_3sd_outlier": (
            rng.normal(0.0, 1.0, size=n),
            outlier_cur,
        ),
        "normal_05sd": (
            rng.normal(0.0, 1.0, size=n),
            rng.normal(0.5, 1.0, size=n),
        ),
        "binary_5_to_95": (
            rng.binomial(1, 0.05, size=n).astype(float),
            rng.binomial(1, 0.95, size=n).astype(float),
        ),
    }

    ref_df = pd.DataFrame({name: ref_vals for name, (ref_vals, _) in cases.items()})
    cur_df = pd.DataFrame({name: cur_vals for name, (_, cur_vals) in cases.items()})

    with mlflow.start_run(run_name="ks_ref") as ref_run:
        save_snapshot(ref_df)
        ref_id = ref_run.info.run_id

    with mlflow.start_run(run_name="ks_cur"):
        result = log_drift(reference_run_id=ref_id, features=cur_df)

    by_name = {feat["name"]: feat for feat in result["features"]}
    assert set(by_name) == set(cases)

    for name, (ref_vals, cur_vals) in cases.items():
        scipy_ks = float(scipy_stats.ks_2samp(ref_vals, cur_vals).statistic)
        logged_ks = by_name[name]["ks_statistic"]
        logged_msg = f"{name}: logged_ks={logged_ks}, scipy_ks={scipy_ks}"
        assert abs(logged_ks - scipy_ks) < 0.03, logged_msg

        ref_sketch, _ = _build_numeric_sketch(ref_vals, n_bins=20)
        cur_sketch, _ = _build_numeric_sketch(cur_vals, n_bins=20)
        sketch_only_ks = _compute_ks_from_sketches(ref_sketch, cur_sketch, cur_raw=None)
        sketch_msg = f"{name} (sketch-only): ks={sketch_only_ks}, scipy_ks={scipy_ks}"
        assert 0.0 <= sketch_only_ks <= scipy_ks + 0.03, sketch_msg
        if name == "normal_3sd_outlier":
            assert sketch_only_ks >= 0.75, sketch_msg
        elif name == "binary_5_to_95":
            assert sketch_only_ks >= 0.85, sketch_msg
        elif name == "lognormal_identical":
            assert sketch_only_ks <= 0.03, sketch_msg
        elif name == "lognormal_x3":
            assert sketch_only_ks > 0.0, sketch_msg


def test_numeric_ks_handles_lower_endpoint_ties_and_identical_binary():
    binary_ref = np.r_[np.zeros(4750, dtype=float), np.ones(250, dtype=float)]
    bin_sketch, bin_raw = _build_numeric_sketch(binary_ref, n_bins=20)
    assert _compute_ks_from_sketches(bin_sketch, bin_sketch, cur_raw=bin_raw) == 0.0
    assert _compute_ks_from_sketches(bin_sketch, bin_sketch, cur_raw=None) == 0.0

    min_ref = np.r_[np.full(5000, 0.0), np.arange(1, 5001, dtype=float)]
    min_cur = min_ref.copy()
    min_cur[0] = -1.0
    min_ref_sketch, min_ref_raw = _build_numeric_sketch(min_ref, n_bins=20)
    min_cur_sketch, min_cur_raw = _build_numeric_sketch(min_cur, n_bins=20)
    assert _compute_ks_from_sketches(min_ref_sketch, min_ref_sketch, cur_raw=min_ref_raw) == 0.0
    min_cur_ks = _compute_ks_from_sketches(min_ref_sketch, min_cur_sketch, cur_raw=min_cur_raw)
    assert min_cur_ks == pytest.approx(0.0001, abs=1e-6)


@pytest.mark.parametrize(
    "values",
    [
        np.array([1.0, 2.0]),
        np.array([1.0, 2.0, 3.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 100.0]),
        np.arange(10.0),
        np.array([0.0] * 9 + [1.0]),
    ],
)
def test_numeric_ks_zero_for_small_n_identical_distributions(experiment_id, values):
    mlflow.set_experiment(experiment_id=experiment_id)
    df = pd.DataFrame({"x": values})
    with mlflow.start_run(run_name="small_n_ref") as ref_run:
        save_snapshot(df)
        ref_id = ref_run.info.run_id
    with mlflow.start_run(run_name="small_n_cur"):
        result = log_drift(reference_run_id=ref_id, features=df)
    assert result["features"][0]["ks_statistic"] == 0.0


def test_numeric_ks_zero_for_zero_inflated_identical_distribution(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    values = np.concatenate(
        [
            np.linspace(-1.0, -0.01, 2600),
            np.zeros(4800),
            np.linspace(0.01, 1.07, 2600),
        ]
    )
    df = pd.DataFrame({"x": values})
    with mlflow.start_run(run_name="zi_ref") as ref_run:
        save_snapshot(df)
        ref_id = ref_run.info.run_id
    with mlflow.start_run(run_name="zi_cur"):
        result = log_drift(reference_run_id=ref_id, features=df)
    assert result["features"][0]["ks_statistic"] == 0.0


def test_numeric_ks_outlier_adjacent_to_tied_jump_stays_accurate(experiment_id):
    mlflow.set_experiment(experiment_id=experiment_id)
    min_ref = np.r_[np.full(5000, 0.0), np.arange(1, 5001, dtype=float)]
    min_cur = min_ref.copy()
    min_cur[0] = -94995.0

    max_ref = np.r_[np.arange(5000, dtype=float), np.full(5000, 5000.0)]
    max_cur = max_ref.copy()
    max_cur[-1] = 99995.0

    ref_df = pd.DataFrame({"min_tied": min_ref, "max_tied": max_ref})
    cur_df = pd.DataFrame({"min_tied": min_cur, "max_tied": max_cur})
    with mlflow.start_run(run_name="jump_ref") as ref_run:
        save_snapshot(ref_df)
        ref_id = ref_run.info.run_id
    with mlflow.start_run(run_name="jump_cur"):
        result = log_drift(reference_run_id=ref_id, features=cur_df)

    by_name = {feat["name"]: feat for feat in result["features"]}
    assert by_name["min_tied"]["ks_statistic"] == pytest.approx(0.0001, abs=1e-6)
    assert by_name["max_tied"]["ks_statistic"] == pytest.approx(0.0001, abs=1e-6)
