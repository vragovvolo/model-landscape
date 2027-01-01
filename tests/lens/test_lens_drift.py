import json
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from model_landscape.lens.drift import (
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
