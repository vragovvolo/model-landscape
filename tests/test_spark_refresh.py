from __future__ import annotations

import json
import math
import os
from uuid import uuid4

import pytest
from pyspark.sql import functions as F

from model_landscape.domain.models import InferenceContract, MonitorConfig, RefreshResult
from model_landscape.services.table_names import TableNames

if os.environ.get("MODEL_LANDSCAPE_REQUIRE_SPARK") == "1":
    # Required coverage must fail collection rather than skip missing dependencies.
    from pyspark.sql import SparkSession

    from model_landscape.services.spark_refresh import (
        SparkRefreshRepository,
    )
    from model_landscape.services.spark_refresh import (
        _iter_local_rows as iter_local_rows,
    )
else:
    SparkSession = pytest.importorskip("pyspark.sql").SparkSession
    SparkRefreshRepository = pytest.importorskip(
        "model_landscape.services.spark_refresh"
    ).SparkRefreshRepository
    iter_local_rows = pytest.importorskip("model_landscape.services.spark_refresh")._iter_local_rows


class DummyWarehouse:
    def __init__(self, spark: SparkSession) -> None:
        self._spark = spark

    def get_columns(self, table_name: str) -> list[str]:
        return list(self._spark.table(table_name).columns)

    def query(self, sql: str):
        raise AssertionError(f"Unexpected warehouse query: {sql}")


class RecordingSparkPersistenceRepository(SparkRefreshRepository):
    def __init__(
        self,
        *,
        spark: SparkSession,
        table_names: TableNames,
        table_frames: dict[str, object] | None = None,
    ) -> None:
        super().__init__(
            warehouse=DummyWarehouse(spark),  # type: ignore[arg-type]
            table_names=table_names,
            spark=spark,
        )
        self._table_frames = table_frames or {}
        self.deleted: list[tuple[str, str]] = []
        self.appended: list[tuple[str, list[dict[str, object]]]] = []
        self.rewritten: list[str] = []
        self.synced = False
        self.replaced_bin_specs: list[tuple[str, dict[str, tuple[float, ...]]]] = []

    def _read_table(self, table_name: str):
        frame = self._table_frames.get(table_name)
        if frame is None and table_name.endswith(".refresh_runs"):
            # No published generation yet: behave like Spark on a missing table.
            raise Exception(
                f"[TABLE_OR_VIEW_NOT_FOUND] The table or view `{table_name}` cannot be found."
            )
        if frame is None:
            raise AssertionError(f"Unexpected table read: {table_name}")
        return frame

    def _delete_where(self, table_name: str, predicate_sql: str) -> None:
        self.deleted.append((table_name, predicate_sql))

    def _append_df_to_table(self, table_name: str, frame) -> None:
        self.appended.append((table_name, [row.asDict(recursive=True) for row in frame.collect()]))

    def _sync_read_model(self) -> None:
        self.synced = True


class RecordingSparkAppendRepository(RecordingSparkPersistenceRepository):
    def _rewrite_quality_summary(self, model_key: str, *, source_run_id: str | None = None) -> None:
        del source_run_id
        self.rewritten.append(model_key)

    def get_performance_bin_specs(self, model_key: str) -> dict[str, tuple[float, ...]]:
        del model_key
        return {"amount": (0.0, 1.0, 2.0)}

    def replace_performance_bin_specs(
        self,
        model_key: str,
        specs: dict[str, tuple[float, ...]],
        *,
        source_run_id: str | None = None,
    ) -> None:
        del source_run_id
        self.replaced_bin_specs.append((model_key, specs))


def _spark() -> SparkSession:
    required = os.environ.get("MODEL_LANDSCAPE_REQUIRE_SPARK") == "1"
    try:
        active = SparkSession.getActiveSession()
        if active is not None:
            return active
        builder = SparkSession.builder.appName("model-landscape-spark-tests")
        if not required:
            builder = builder.master("local[1]")
        return builder.getOrCreate()
    except Exception as error:  # pragma: no cover - environment-dependent
        if required:
            pytest.fail(f"Required Spark session is unavailable: {error}")
        pytest.skip(f"Local Spark is unavailable in this environment: {error}")


def _source_table_name() -> str:
    return f"model_landscape_source_{uuid4().hex}"


def _label_table_name() -> str:
    return f"model_landscape_labels_{uuid4().hex}"


def test_iter_local_rows_returns_dicts_compatible_with_refresh_runtime() -> None:
    spark = _spark()
    frame = spark.createDataFrame(
        [
            {"generation_id": "gen-1", "window_end": "2026-01-21"},
        ]
    )

    rows = list(iter_local_rows(frame))

    assert rows == [{"generation_id": "gen-1", "window_end": "2026-01-21"}]
    assert rows[0].get("generation_id") == "gen-1"


class PersistedSparkRefreshRepository(SparkRefreshRepository):
    def __init__(
        self,
        *,
        spark: SparkSession,
        persisted_quality_rows: list[dict[str, object]],
        persisted_feature_rows: list[dict[str, object]],
        persisted_performance_rows: list[dict[str, object]],
    ) -> None:
        super().__init__(
            warehouse=DummyWarehouse(spark),  # type: ignore[arg-type]
            table_names=TableNames(catalog="main", schema="default"),
            spark=spark,
        )
        self._persisted_quality_rows = persisted_quality_rows
        self._persisted_feature_rows = persisted_feature_rows
        self._persisted_performance_rows = persisted_performance_rows

    def _load_persisted_daily_quality_profile_df(
        self, model_key: str, start_date: str, end_date: str
    ):
        del model_key, start_date, end_date
        return self._daily_quality_profile_df_from_rows(self._persisted_quality_rows)

    def _load_persisted_daily_feature_profile_df(
        self, model_key: str, start_date: str, end_date: str
    ):
        del model_key, start_date, end_date
        return self._daily_feature_profile_df_from_rows(self._persisted_feature_rows)

    def _load_persisted_daily_performance_profile_df(
        self, model_key: str, start_date: str, end_date: str
    ):
        del model_key, start_date, end_date
        return self._daily_performance_profile_df_from_rows(self._persisted_performance_rows)


@pytest.mark.parametrize("disable_cache", [False, True])
def test_build_daily_profiles_uses_spark_for_quality_feature_and_performance_rows(
    monkeypatch, disable_cache
) -> None:
    spark = _spark()
    if disable_cache:
        monkeypatch.setattr("model_landscape.services.spark_refresh.is_remote", lambda: True)

        def reject_cache(*args, **kwargs):
            raise AssertionError("Remote profile generation must not persist or unpersist frames")

        frame_type = type(spark.range(0))
        monkeypatch.setattr(frame_type, "persist", reject_cache)
        monkeypatch.setattr(frame_type, "unpersist", reject_cache)
    source_table = _source_table_name()
    spark.createDataFrame(
        [
            {
                "event_ts": "2026-01-01T00:00:00",
                "prediction": 0.9,
                "label": 1,
                "amount": 100.0,
                "country": "US",
            },
            {
                "event_ts": "2026-01-01T01:00:00",
                "prediction": 0.1,
                "label": 0,
                "amount": 110.0,
                "country": "CA",
            },
            {
                "event_ts": "2026-01-01T02:00:00",
                "prediction": 0.8,
                "label": 1,
                "amount": 115.0,
                "country": "US",
            },
            {
                "event_ts": "2026-01-01T03:00:00",
                "prediction": 0.2,
                "label": 0,
                "amount": 118.0,
                "country": "CA",
            },
            {
                "event_ts": "2026-01-01T04:00:00",
                "prediction": 0.7,
                "label": 1,
                "amount": 122.0,
                "country": "US",
            },
            {
                "event_ts": "2026-01-01T05:00:00",
                "prediction": 0.3,
                "label": 0,
                "amount": 128.0,
                "country": "CA",
            },
            {
                "event_ts": "2026-01-02T00:00:00",
                "prediction": 0.8,
                "label": 1,
                "amount": 120.0,
                "country": "US",
            },
            {
                "event_ts": "2026-01-02T01:00:00",
                "prediction": 0.2,
                "label": 0,
                "amount": 130.0,
                "country": "US",
            },
            {
                "event_ts": "2026-01-02T02:00:00",
                "prediction": 0.75,
                "label": 1,
                "amount": 132.0,
                "country": "US",
            },
            {
                "event_ts": "2026-01-02T03:00:00",
                "prediction": 0.25,
                "label": 0,
                "amount": 135.0,
                "country": "CA",
            },
            {
                "event_ts": "2026-01-02T04:00:00",
                "prediction": 0.85,
                "label": 1,
                "amount": 140.0,
                "country": "US",
            },
            {
                "event_ts": "2026-01-02T05:00:00",
                "prediction": 0.15,
                "label": 0,
                "amount": 145.0,
                "country": "CA",
            },
        ]
    ).createOrReplaceTempView(source_table)
    repository = SparkRefreshRepository(
        warehouse=DummyWarehouse(spark),  # type: ignore[arg-type]
        table_names=TableNames(catalog="main", schema="default"),
        spark=spark,
    )
    config = MonitorConfig(
        model_key="fraud_v1",
        display_name="Fraud V1",
        source_table=source_table,
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            label_col="label",
            feature_columns=("amount", "country"),
            categorical_columns=("country",),
        ),
        problem_type="classification",
    )

    result = repository.build_daily_profiles(
        config,
        start_date="2026-01-01",
        end_date="2026-01-02",
        computed_at="2026-01-03T00:00:00+00:00",
        include_drift_quality=True,
        include_performance=True,
        existing_bin_specs=None,
    )

    assert len(result.daily_quality_profile_rows) == 2
    assert len(result.daily_feature_profile_rows) == 4
    assert "amount" in result.performance_bin_specs
    assert result.daily_performance_profile_rows
    assert result.daily_label_metric_rows
    amount_profile = next(
        row
        for row in result.daily_feature_profile_rows
        if row["feature_name"] == "amount" and row["profile_date"] == "2026-01-01"
    )
    distribution_payload = json.loads(str(amount_profile["distribution_json"]))
    assert distribution_payload["edges"]
    assert distribution_payload["counts"]
    assert distribution_payload["sample_values"] == []
    metric_names = {row["metric_name"] for row in result.daily_performance_profile_rows}
    assert {"f1", "precision", "recall"} <= metric_names


def test_daily_numeric_feature_rows_include_last_edge_value() -> None:
    spark = _spark()
    repository = SparkRefreshRepository(
        warehouse=DummyWarehouse(spark),  # type: ignore[arg-type]
        table_names=TableNames(catalog="main", schema="default"),
        spark=spark,
    )
    config = MonitorConfig(
        model_key="fraud_v1",
        display_name="Fraud V1",
        source_table="unused",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            label_col="label",
            feature_columns=("amount",),
        ),
        problem_type="classification",
    )
    source_df = spark.createDataFrame(
        [
            {"amount": 0.0},
            {"amount": 0.5},
            {"amount": 1.0},
            {"amount": 1.5},
            {"amount": 2.0},
        ]
    ).withColumn("_model_landscape_profile_date", F.lit("2026-01-01").cast("date"))

    rows = repository._build_daily_numeric_feature_rows(
        config=config,
        source_df=source_df,
        feature="amount",
        computed_at="2026-01-02T00:00:00+00:00",
        bin_specs={"amount": (0.0, 1.0, 2.0)},
    )

    distribution = json.loads(str(rows[0]["distribution_json"]))
    assert distribution["counts"] == [2.0, 3.0]


def test_daily_classification_metrics_by_bin_include_last_edge_value() -> None:
    spark = _spark()
    repository = SparkRefreshRepository(
        warehouse=DummyWarehouse(spark),  # type: ignore[arg-type]
        table_names=TableNames(catalog="main", schema="default"),
        spark=spark,
    )
    config = MonitorConfig(
        model_key="fraud_v1",
        display_name="Fraud V1",
        source_table="unused",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            label_col="label",
            feature_columns=("amount",),
        ),
        problem_type="classification",
    )
    source_df = spark.createDataFrame(
        [
            {"amount": 0.0, "prediction": 1.0, "label": 1},
            {"amount": 0.5, "prediction": 1.0, "label": 0},
            {"amount": 1.0, "prediction": 0.0, "label": 0},
            {"amount": 1.5, "prediction": 1.0, "label": 1},
            {"amount": 2.0, "prediction": 1.0, "label": 1},
        ]
    ).withColumn("_model_landscape_profile_date", F.lit("2026-01-01").cast("date"))

    metric_df = repository._daily_classification_metrics_by_bin_df(
        config,
        source_df,
        "amount",
        (0.0, 1.0, 2.0),
        ("accuracy",),
    )

    assert metric_df is not None
    rows = metric_df.orderBy("bin_label").collect()
    assert [row["bin_label"] for row in rows] == ["[0, 1)", "[1, 2)"]
    assert [int(row["row_count"]) for row in rows] == [2, 3]


def test_append_refresh_result_backfills_missing_model_key_before_persisting() -> None:
    spark = _spark()
    repository = RecordingSparkAppendRepository(
        spark=spark,
        table_names=TableNames(catalog="main", schema="default"),
        table_frames={},
    )

    repository.append_refresh_result(
        "fraud_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            daily_quality_profile_rows=[
                {
                    "profile_date": "2026-01-01",
                    "row_count": 5,
                    "prediction_mean": 0.5,
                    "prediction_std": 0.1,
                    "null_rates": "{}",
                    "label_row_count": 5,
                    "computed_at": "2026-01-02T00:00:00+00:00",
                }
            ],
        ),
        source_run_id="run-1",
    )

    daily_quality_rows = next(
        rows
        for table_name, rows in repository.appended
        if table_name == repository._table_names.daily_quality_profiles
    )
    assert daily_quality_rows[0]["model_key"] == "fraud_v1"


def test_append_refresh_result_backfills_missing_computed_at_before_persisting() -> None:
    spark = _spark()
    repository = RecordingSparkAppendRepository(
        spark=spark,
        table_names=TableNames(catalog="main", schema="default"),
        table_frames={},
    )

    repository.append_refresh_result(
        "fraud_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            daily_quality_profile_rows=[
                {
                    "model_key": "fraud_v1",
                    "profile_date": "2026-01-01",
                    "row_count": 5,
                    "prediction_mean": 0.5,
                    "prediction_std": 0.1,
                    "null_rates": "{}",
                    "label_row_count": 5,
                }
            ],
        ),
        source_run_id="run-1",
    )

    daily_quality_rows = next(
        rows
        for table_name, rows in repository.appended
        if table_name == repository._table_names.daily_quality_profiles
    )
    assert daily_quality_rows[0]["computed_at"] is not None


def test_performance_bin_spec_df_sets_computed_at_before_strict_schema_write() -> None:
    spark = _spark()
    repository = SparkRefreshRepository(
        warehouse=DummyWarehouse(spark),  # type: ignore[arg-type]
        table_names=TableNames(catalog="main", schema="default"),
        spark=spark,
    )

    rows = repository._performance_bin_spec_df_from_specs(
        "fraud_v1",
        {"amount": (0.0, 1.0, 2.0)},
    ).collect()

    assert rows[0]["computed_at"] is not None


def test_spark_refresh_repository_uses_shared_external_join_key_without_entity_id() -> None:
    spark = _spark()
    source_table = _source_table_name()
    labels_table = _label_table_name()
    spark.createDataFrame(
        [
            {
                "event_ts": "2026-01-01T00:00:00",
                "prediction": 0.9,
                "transaction_id": "t1",
                "amount": 100.0,
            },
            {
                "event_ts": "2026-01-01T01:00:00",
                "prediction": 0.2,
                "transaction_id": "t2",
                "amount": 120.0,
            },
        ]
    ).createOrReplaceTempView(source_table)
    spark.createDataFrame(
        [
            {"transaction_id": "t1", "label": 1, "label_ts": "2026-01-02T00:00:00"},
            {"transaction_id": "t2", "label": 0, "label_ts": "2026-01-02T00:01:00"},
        ]
    ).createOrReplaceTempView(labels_table)
    repository = SparkRefreshRepository(
        warehouse=DummyWarehouse(spark),  # type: ignore[arg-type]
        table_names=TableNames(catalog="main", schema="default"),
        spark=spark,
    )
    config = MonitorConfig(
        model_key="risk_ios",
        display_name="Risk iOS",
        source_table=source_table,
        labels_table=labels_table,
        labels_join_col="transaction_id",
        labels_order_col="label_ts",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            label_col="label",
            feature_columns=("amount", "transaction_id"),
        ),
        problem_type="classification",
    )

    profile = repository.get_source_profile(config, start_date="2026-01-01", end_date="2026-01-01")
    label_signature = repository.get_label_watermark(
        config, start_date="2026-01-01", end_date="2026-01-01"
    )

    assert profile["label_row_count"] == 2
    assert label_signature == "2026-01-02T00:01:00"


def test_spark_refresh_repository_derives_window_rows_from_spark_daily_profiles() -> None:
    spark = _spark()
    source_table = _source_table_name()
    spark.createDataFrame(
        [
            {
                "event_ts": "2026-01-01T00:00:00",
                "prediction": 0.2,
                "label": 0,
                "amount": 100.0,
                "country": "US",
            },
            {
                "event_ts": "2026-01-01T01:00:00",
                # One baseline positive keeps precision/recall/f1 defined, so the
                # baseline window has performance rows to compare against.
                "prediction": 0.7,
                "label": 1,
                "amount": 105.0,
                "country": "CA",
            },
            {
                "event_ts": "2026-01-02T00:00:00",
                "prediction": 0.25,
                "label": 0,
                "amount": 110.0,
                "country": "US",
            },
            {
                "event_ts": "2026-01-02T01:00:00",
                "prediction": 0.35,
                "label": 0,
                "amount": 115.0,
                "country": "CA",
            },
            {
                "event_ts": "2026-01-03T00:00:00",
                "prediction": 0.8,
                "label": 1,
                "amount": 180.0,
                "country": "US",
            },
            {
                "event_ts": "2026-01-03T01:00:00",
                "prediction": 0.7,
                "label": 1,
                "amount": 185.0,
                "country": "US",
            },
            {
                "event_ts": "2026-01-04T00:00:00",
                "prediction": 0.85,
                "label": 1,
                "amount": 190.0,
                "country": "CA",
            },
            {
                "event_ts": "2026-01-04T01:00:00",
                "prediction": 0.75,
                "label": 1,
                "amount": 195.0,
                "country": "US",
            },
        ]
    ).createOrReplaceTempView(source_table)
    seed_repository = SparkRefreshRepository(
        warehouse=DummyWarehouse(spark),  # type: ignore[arg-type]
        table_names=TableNames(catalog="main", schema="default"),
        spark=spark,
    )
    config = MonitorConfig(
        model_key="fraud_v1",
        display_name="Fraud V1",
        source_table=source_table,
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            label_col="label",
            feature_columns=("amount", "country"),
            categorical_columns=("country",),
        ),
        problem_type="classification",
    )
    baseline_profiles = seed_repository.build_daily_profiles(
        config,
        start_date="2026-01-01",
        end_date="2026-01-02",
        computed_at="2026-01-05T00:00:00+00:00",
        include_drift_quality=True,
        include_performance=True,
        # The fixture has fewer rows than PERFORMANCE_BIN_COUNT, too few to derive
        # bin edges, so pin one bin spanning both periods: numeric drift needs
        # histogram edges, and per-bin performance needs a bin shared by the
        # baseline (100-115) and current (180-195) windows.
        existing_bin_specs={"amount": (100.0, 200.0)},
    )
    current_profiles = seed_repository.build_daily_profiles(
        config,
        start_date="2026-01-03",
        end_date="2026-01-04",
        computed_at="2026-01-05T00:00:00+00:00",
        include_drift_quality=True,
        include_performance=True,
        existing_bin_specs=baseline_profiles.performance_bin_specs,
    )
    repository = PersistedSparkRefreshRepository(
        spark=spark,
        persisted_quality_rows=baseline_profiles.daily_quality_profile_rows,
        persisted_feature_rows=baseline_profiles.daily_feature_profile_rows,
        persisted_performance_rows=baseline_profiles.daily_performance_profile_rows,
    )

    result = repository.derive_refresh_result_from_daily_profile_rows(
        config=config,
        metadata_list=[
            {
                "window_id": "fraud_v1:daily:2026-01-03:2026-01-04:2026-01-01:2026-01-02",
                "model_key": "fraud_v1",
                "window_grain": "daily",
                "window_start": "2026-01-03",
                "window_end": "2026-01-04",
                "baseline_start": "2026-01-01",
                "baseline_end": "2026-01-02",
                "baseline_kind": "rolling",
            }
        ],
        current_daily_quality_profile_rows=current_profiles.daily_quality_profile_rows,
        current_daily_feature_profile_rows=current_profiles.daily_feature_profile_rows,
        current_daily_performance_profile_rows=current_profiles.daily_performance_profile_rows,
        current_daily_class_quality_profile_rows=current_profiles.daily_class_quality_profile_rows,
        current_daily_class_feature_profile_rows=current_profiles.daily_class_feature_profile_rows,
        current_daily_label_metric_rows=current_profiles.daily_label_metric_rows,
        derivation_start="2026-01-01",
        derivation_end="2026-01-04",
        computed_at="2026-01-05T00:00:00+00:00",
        prior_open_incidents={},
        include_drift_quality=True,
        include_performance=True,
    )

    assert len(result.window_rows) == 1
    assert result.quality_history_rows[0]["row_count"] == 4
    assert result.drift_rows
    assert {"amount", "country"} <= {row["feature_name"] for row in result.drift_rows}
    numeric_metrics = [
        row["metric_value"] for row in result.drift_rows if row["feature_name"] == "amount"
    ]
    assert numeric_metrics
    assert all(math.isfinite(float(metric)) for metric in numeric_metrics)
    assert result.performance_rows
    assert all(row["window_id"] for row in result.performance_rows)


def test_spark_refresh_repository_qualifies_model_key_when_joining_quality_profiles_to_window_metadata() -> (
    None
):
    spark = _spark()
    repository = PersistedSparkRefreshRepository(
        spark=spark,
        persisted_quality_rows=[],
        persisted_feature_rows=[],
        persisted_performance_rows=[],
    )
    config = MonitorConfig(
        model_key="fraud_v1",
        display_name="Fraud V1",
        source_table="unused_source",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            feature_columns=("amount",),
        ),
        problem_type="classification",
    )

    result = repository.derive_refresh_result_from_daily_profile_rows(
        config=config,
        metadata_list=[
            {
                "window_id": "fraud_v1:daily:2026-01-03:2026-01-03:2026-01-01:2026-01-02",
                "model_key": "fraud_v1",
                "window_grain": "daily",
                "window_start": "2026-01-03",
                "window_end": "2026-01-03",
                "baseline_start": "2026-01-01",
                "baseline_end": "2026-01-02",
                "baseline_kind": "rolling",
            }
        ],
        current_daily_quality_profile_rows=[
            {
                "model_key": "fraud_v1",
                "profile_date": "2026-01-03",
                "row_count": 10,
                "prediction_mean": 0.5,
                "prediction_std": 0.1,
                "null_rates": '{"amount": 0.0}',
                "label_row_count": 0,
                "computed_at": "2026-01-05T00:00:00+00:00",
            }
        ],
        current_daily_feature_profile_rows=[],
        current_daily_performance_profile_rows=[],
        current_daily_class_quality_profile_rows=[],
        current_daily_class_feature_profile_rows=[],
        current_daily_label_metric_rows=[],
        derivation_start="2026-01-03",
        derivation_end="2026-01-03",
        computed_at="2026-01-05T00:00:00+00:00",
        prior_open_incidents={},
        include_drift_quality=True,
        include_performance=False,
    )

    assert result.quality_history_rows == [
        {
            "model_key": "fraud_v1",
            "window_id": "fraud_v1:daily:2026-01-03:2026-01-03:2026-01-01:2026-01-02",
            "window_start": "2026-01-03",
            "window_end": "2026-01-03",
            "baseline_start": "2026-01-01",
            "baseline_end": "2026-01-02",
            "row_count": 10,
            "prediction_mean": 0.5,
            # Pooled std is recombined from daily sums, so allow float error.
            "prediction_std": pytest.approx(0.1),
            "null_rates": '{"amount": 0.0}',
            "computed_at": "2026-01-05T00:00:00+00:00",
        }
    ]


def test_spark_refresh_repository_derives_recovered_incident_history_without_new_drift_rows() -> (
    None
):
    spark = _spark()
    repository = PersistedSparkRefreshRepository(
        spark=spark,
        persisted_quality_rows=[],
        persisted_feature_rows=[],
        persisted_performance_rows=[],
    )
    config = MonitorConfig(
        model_key="fraud_v1",
        display_name="Fraud V1",
        source_table="unused_source",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            feature_columns=("amount",),
        ),
        problem_type="classification",
    )

    result = repository.derive_refresh_result_from_daily_profile_rows(
        config=config,
        metadata_list=[
            {
                "window_id": "fraud_v1:daily:2026-01-03:2026-01-03:2026-01-01:2026-01-02",
                "model_key": "fraud_v1",
                "window_grain": "daily",
                "window_start": "2026-01-03",
                "window_end": "2026-01-03",
                "baseline_start": "2026-01-01",
                "baseline_end": "2026-01-02",
                "baseline_kind": "rolling",
            }
        ],
        current_daily_quality_profile_rows=[
            {
                "model_key": "fraud_v1",
                "profile_date": "2026-01-03",
                "row_count": 10,
                "prediction_mean": 0.5,
                "prediction_std": 0.1,
                "null_rates": '{"amount": 0.0}',
                "label_row_count": 0,
                "computed_at": "2026-01-05T00:00:00+00:00",
            }
        ],
        current_daily_feature_profile_rows=[],
        current_daily_performance_profile_rows=[],
        current_daily_class_quality_profile_rows=[],
        current_daily_class_feature_profile_rows=[],
        current_daily_label_metric_rows=[],
        derivation_start="2026-01-01",
        derivation_end="2026-01-03",
        computed_at="2026-01-05T00:00:00+00:00",
        prior_open_incidents={
            ("fraud_v1", "amount", "psi"): {
                "model_key": "fraud_v1",
                "feature_name": "amount",
                "metric_name": "psi",
                "severity": "warning",
                "status": "open",
                "metric_value": 0.12,
                "window_end": "2026-01-02",
                "observed_at": "2026-01-02T00:00:00+00:00",
            }
        },
        include_drift_quality=True,
        include_performance=False,
    )

    assert result.incident_rows == []
    assert result.incident_history_rows == [
        {
            "model_key": "fraud_v1",
            "feature_name": "amount",
            "metric_name": "psi",
            "event_type": "recovered",
            "severity": "warning",
            "status": "closed",
            "metric_value": 0.0,
            "window_id": "fraud_v1:daily:2026-01-03:2026-01-03:2026-01-01:2026-01-02",
            "window_start": "2026-01-03",
            "window_end": "2026-01-03",
            "baseline_start": "2026-01-01",
            "baseline_end": "2026-01-02",
            "observed_at": "2026-01-05T00:00:00+00:00",
        }
    ]


def test_spark_refresh_repository_reads_and_replaces_performance_bin_specs_via_spark() -> None:
    spark = _spark()
    table_names = TableNames(catalog="main", schema="default")
    repository = RecordingSparkPersistenceRepository(
        spark=spark,
        table_names=table_names,
        table_frames={
            # Bin specs are generation-scoped: reads use the latest published generation.
            table_names.refresh_runs: spark.createDataFrame(
                [
                    {
                        "model_key": "payments_risk_v1",
                        "generation_id": "gen-1",
                        "published_at": "2026-01-20T00:05:00+00:00",
                        "completed_at": "2026-01-20T00:05:00+00:00",
                        "started_at": "2026-01-20T00:00:00+00:00",
                    }
                ]
            ),
            table_names.performance_bin_specs: spark.createDataFrame(
                [
                    {
                        "model_key": "payments_risk_v1",
                        "feature_name": "amount",
                        "edges_json": "[0.0, 1.5, 3.0]",
                        "computed_at": "2026-01-20T00:00:00+00:00",
                        "source_run_id": "gen-1",
                    },
                    {
                        "model_key": "payments_risk_v1",
                        "feature_name": "amount",
                        "edges_json": "[9.0, 9.5, 10.0]",
                        "computed_at": "2026-01-19T00:00:00+00:00",
                        "source_run_id": "gen-0",
                    },
                ]
            ),
        },
    )

    assert repository.get_performance_bin_specs("payments_risk_v1") == {"amount": (0.0, 1.5, 3.0)}

    repository.replace_performance_bin_specs("payments_risk_v1", {"amount": (0.0, 2.0, 4.0)})
    repository.replace_performance_bin_specs(
        "payments_risk_v1", {"amount": (0.0, 2.0, 4.0)}, source_run_id="gen-2"
    )

    assert repository.deleted == [
        (table_names.performance_bin_specs, "model_key = 'payments_risk_v1'"),
        (
            table_names.performance_bin_specs,
            "model_key = 'payments_risk_v1' AND source_run_id = 'gen-2'",
        ),
    ]
    appended_rows = repository.appended[-1][1]
    assert json.loads(str(appended_rows[0]["edges_json"])) == [0.0, 2.0, 4.0]
    assert appended_rows[0]["source_run_id"] == "gen-2"


def test_spark_refresh_repository_rewrites_quality_summary_from_spark_daily_profiles() -> None:
    spark = _spark()
    table_names = TableNames(catalog="main", schema="default")
    daily_quality_df = (
        spark.createDataFrame(
            [
                {
                    "model_key": "payments_risk_v1",
                    "profile_date": "2026-01-19",
                    "row_count": 100,
                    "prediction_mean": 0.2,
                    "prediction_std": 0.1,
                    "null_rates": '{"amount": 0.0}',
                    "label_row_count": 90,
                    "computed_at": "2026-01-19T00:00:00+00:00",
                    "source_run_id": "run-1",
                },
                {
                    "model_key": "payments_risk_v1",
                    "profile_date": "2026-01-20",
                    "row_count": 50,
                    "prediction_mean": 0.6,
                    "prediction_std": 0.2,
                    "null_rates": '{"amount": 20.0}',
                    "label_row_count": 40,
                    "computed_at": "2026-01-20T00:00:00+00:00",
                    "source_run_id": "run-2",
                },
            ]
        )
        .withColumn("profile_date", F.to_date("profile_date"))
        .withColumn("computed_at", F.to_timestamp("computed_at"))
    )
    repository = RecordingSparkPersistenceRepository(
        spark=spark,
        table_names=table_names,
        table_frames={table_names.daily_quality_profiles: daily_quality_df},
    )

    repository._rewrite_quality_summary("payments_risk_v1")

    assert repository.deleted == [
        (table_names.quality_metrics, "model_key = 'payments_risk_v1'"),
    ]
    quality_rows = next(
        rows
        for table_name, rows in repository.appended
        if table_name == table_names.quality_metrics
    )
    summary = quality_rows[0]
    assert summary["total_rows"] == 150
    assert str(summary["min_date"]) == "2026-01-19"
    assert str(summary["max_date"]) == "2026-01-20"
    assert round(float(summary["prediction_mean"]), 4) == 0.3333
    assert json.loads(str(summary["daily_volume"])) == {"2026-01-19": 100, "2026-01-20": 50}
    assert json.loads(str(summary["null_rates"])) == {"amount": 6.67}


def test_spark_refresh_repository_replace_all_refresh_results_uses_spark_table_writes() -> None:
    spark = _spark()
    table_names = TableNames(catalog="main", schema="default")
    repository = RecordingSparkAppendRepository(spark=spark, table_names=table_names)

    repository.replace_all_refresh_results(
        "payments_risk_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            incident_history_rows=[],
            quality_history_rows=[],
            window_rows=[
                {
                    "window_id": "window-1",
                    "model_key": "payments_risk_v1",
                    "window_grain": "daily",
                    "window_start": "2026-01-20",
                    "window_end": "2026-01-20",
                    "baseline_start": "2026-01-13",
                    "baseline_end": "2026-01-19",
                    "baseline_kind": "rolling",
                    "created_at": "2026-01-20T00:00:00+00:00",
                }
            ],
            daily_quality_profile_rows=[
                {
                    "model_key": "payments_risk_v1",
                    "profile_date": "2026-01-20",
                    "row_count": 100,
                    "prediction_mean": 0.42,
                    "prediction_std": 0.11,
                    "null_rates": '{"amount": 0.0}',
                    "label_row_count": 80,
                    "computed_at": "2026-01-20T00:00:00+00:00",
                }
            ],
            daily_label_metric_rows=[
                {
                    "model_key": "payments_risk_v1",
                    "profile_date": "2026-01-20",
                    "actual_positive_count": 40,
                    "actual_negative_count": 60,
                    "predicted_positive_count": 45,
                    "predicted_negative_count": 55,
                    "tp": 35,
                    "fp": 10,
                    "fn": 5,
                    "tn": 50,
                    "precision": 0.7778,
                    "recall": 0.875,
                    "f1": 0.8235,
                    "accuracy": 0.85,
                    "computed_at": "2026-01-20T00:00:00+00:00",
                }
            ],
            performance_bin_specs={"amount": (0.0, 10.0, 20.0)},
        ),
        source_run_id="run-1",
    )

    deleted_tables = {table_name for table_name, _ in repository.deleted}
    assert table_names.comparison_windows not in deleted_tables
    assert table_names.daily_quality_profiles not in deleted_tables
    assert table_names.performance_bin_specs not in deleted_tables
    appended_tables = {table_name for table_name, _ in repository.appended}
    assert table_names.comparison_windows in appended_tables
    assert table_names.daily_quality_profiles in appended_tables
    assert table_names.daily_label_metrics in appended_tables
    assert repository.rewritten == ["payments_risk_v1"]
    assert repository.synced is False
    assert repository.replaced_bin_specs == [("payments_risk_v1", {"amount": (0.0, 10.0, 20.0)})]


def test_spark_refresh_repository_append_refresh_result_persists_window_id_for_drift_and_performance_metrics() -> (
    None
):
    spark = _spark()
    table_names = TableNames(catalog="main", schema="default")
    repository = RecordingSparkAppendRepository(spark=spark, table_names=table_names)

    repository.append_refresh_result(
        "payments_risk_v1",
        RefreshResult(
            drift_rows=[
                {
                    "model_key": "payments_risk_v1",
                    "window_id": "window-1",
                    "feature_name": "amount",
                    "metric_name": "psi",
                    "metric_value": 0.12,
                    "window_start": "2026-01-20",
                    "window_end": "2026-01-20",
                    "baseline_start": "2026-01-13",
                    "baseline_end": "2026-01-19",
                    "ref_mean": 10.0,
                    "cur_mean": 11.0,
                    "ref_std": 1.0,
                    "cur_std": 1.1,
                    "ref_null_pct": 0.0,
                    "cur_null_pct": 0.0,
                    "ref_count": 100,
                    "cur_count": 100,
                    "computed_at": "2026-01-20T00:00:00+00:00",
                }
            ],
            quality_rows=[],
            performance_rows=[
                {
                    "model_key": "payments_risk_v1",
                    "window_id": "window-1",
                    "feature_name": "amount",
                    "bin_label": "[0, 100)",
                    "baseline_metric": 0.7,
                    "current_metric": 0.8,
                    "delta": 0.1,
                    "volume_pct": 60.0,
                    "contribution": 0.06,
                    "metric_name": "f1",
                    "window_start": "2026-01-20",
                    "window_end": "2026-01-20",
                    "computed_at": "2026-01-20T00:00:00+00:00",
                }
            ],
            incident_rows=[],
            incident_history_rows=[],
            daily_quality_profile_rows=[],
            daily_feature_profile_rows=[],
            daily_performance_profile_rows=[],
            performance_bin_specs={"amount": (0.0, 1.0, 2.0)},
        ),
        source_run_id="run-3",
    )

    drift_rows = next(
        rows for table_name, rows in repository.appended if table_name == table_names.drift_metrics
    )
    performance_rows = next(
        rows
        for table_name, rows in repository.appended
        if table_name == table_names.performance_metrics
    )

    assert drift_rows[0]["window_id"] == "window-1"
    assert performance_rows[0]["window_id"] == "window-1"


def test_spark_refresh_repository_append_refresh_result_clears_recovered_incidents() -> None:
    spark = _spark()
    table_names = TableNames(catalog="main", schema="default")
    repository = RecordingSparkAppendRepository(spark=spark, table_names=table_names)

    repository.append_refresh_result(
        "payments_risk_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            incident_history_rows=[
                {
                    "model_key": "payments_risk_v1",
                    "feature_name": "amount",
                    "metric_name": "psi",
                    "event_type": "recovered",
                    "severity": "warning",
                    "status": "closed",
                    "metric_value": 0.0,
                    "window_id": "window-1",
                    "window_start": "2026-01-20",
                    "window_end": "2026-01-20",
                    "baseline_start": "2026-01-13",
                    "baseline_end": "2026-01-19",
                    "observed_at": "2026-01-20T00:00:00+00:00",
                }
            ],
            daily_quality_profile_rows=[
                {
                    "model_key": "payments_risk_v1",
                    "profile_date": "2026-01-20",
                    "row_count": 100,
                    "prediction_mean": 0.42,
                    "prediction_std": 0.11,
                    "null_rates": '{"amount": 0.0}',
                    "label_row_count": 80,
                    "computed_at": "2026-01-20T00:00:00+00:00",
                }
            ],
            performance_bin_specs={"amount": (0.0, 2.0, 4.0)},
        ),
        source_run_id="run-2",
    )

    # Incident rows are generation-scoped: the recovered state is written into
    # the new generation, which readers only see once it is published.
    assert (
        table_names.incidents,
        "model_key = 'payments_risk_v1' AND source_run_id = 'run-2'",
    ) in repository.deleted
    assert any(
        table_name == table_names.daily_quality_profiles for table_name, _ in repository.appended
    )
    assert repository.rewritten == ["payments_risk_v1"]
    assert repository.synced is False
    assert repository.replaced_bin_specs == [("payments_risk_v1", {"amount": (0.0, 2.0, 4.0)})]


def _unreadable_repository(message: str):
    repository = SparkRefreshRepository.__new__(SparkRefreshRepository)
    repository._table_names = TableNames("model_observability", "control_plane")

    def _read_table(table_name: str):
        raise Exception(message)

    repository._read_table = _read_table
    return repository


def test_latest_generation_lookup_raises_on_permission_error() -> None:
    repository = _unreadable_repository(
        "[PERMISSION_DENIED] User does not have SELECT on refresh_runs"
    )

    with pytest.raises(Exception, match="PERMISSION_DENIED"):
        repository.get_latest_published_generation_id("model-a")


def test_latest_generation_lookup_returns_none_when_table_missing() -> None:
    repository = _unreadable_repository(
        "[TABLE_OR_VIEW_NOT_FOUND] The table or view `refresh_runs` cannot be found"
    )

    assert repository.get_latest_published_generation_id("model-a") is None


def test_existing_window_keys_raise_on_unreadable_windows(monkeypatch) -> None:
    repository = _unreadable_repository("[INTERNAL_ERROR] warehouse unavailable")
    monkeypatch.setattr(repository, "get_latest_published_generation_id", lambda model_key: "gen-1")

    with pytest.raises(Exception, match="INTERNAL_ERROR"):
        repository.get_existing_window_keys("model-a")


def test_spark_sql_string_literal_escapes_backslashes_and_quotes_and_rejects_nul() -> None:
    from model_landscape.services.spark_refresh import _spark_col, _sql_string_literal

    assert _sql_string_literal("plain_model") == "'plain_model'"
    assert _sql_string_literal("a'b") == r"'a\'b'"
    assert _sql_string_literal(r"a\b") == r"'a\\b'"
    # Spark SQL backslash+quote injection payload must not break out of string literal.
    assert _sql_string_literal(r"\' OR 1=1 --") == r"'\\\' OR 1=1 --'"
    with pytest.raises(ValueError, match="NUL"):
        _sql_string_literal("bad\x00key")
    with pytest.raises(ValueError, match="Invalid SQL identifier"):
        _spark_col("col`; DROP TABLE x --")


def test_spark_repository_quotes_hyphenated_source_and_labels_tables() -> None:
    read_tables: list[str] = []

    class _FakeSparkFrame:
        def __init__(self, columns: list[str]) -> None:
            self.columns = columns

        def select(self, *_args):
            return self

        def where(self, *_args):
            return self

        def distinct(self):
            return self

        def limit(self, _n: int):
            return self

        def count(self) -> int:
            return 1

    class _StubSpark:
        def table(self, name: str) -> _FakeSparkFrame:
            read_tables.append(name)
            return _FakeSparkFrame(
                ["event_ts", "prediction", "entity_id", "label", "label_ts", "amount"]
            )

    repository = SparkRefreshRepository.__new__(SparkRefreshRepository)
    repository._spark = _StubSpark()
    repository._table_names = TableNames("prod-ml-catalog", "model-obs")

    config = MonitorConfig(
        model_key="spark_hyphen",
        display_name="Spark Hyphen",
        source_table="prod-cat.ml-schema.inference-logs",
        labels_table="prod-cat.ml-schema.ext-labels",
        labels_join_col="entity_id",
        labels_order_col="label_ts",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            entity_id_col="entity_id",
            label_col="label",
            feature_columns=("amount",),
        ),
    )

    repository.validate_monitor_source(config)

    assert read_tables == [
        "`prod-cat`.`ml-schema`.`inference-logs`",
        "`prod-cat`.`ml-schema`.`ext-labels`",
    ]


class _StubExpr:
    def __init__(self, evaluator) -> None:
        self._evaluator = evaluator

    def __call__(self, row: dict[str, object]) -> object:
        return self._evaluator(row)

    def __eq__(self, other: object) -> _StubExpr:  # type: ignore[override]
        return _StubExpr(
            lambda row: self(row) == (other(row) if isinstance(other, _StubExpr) else other)
        )

    def __ge__(self, other: object) -> _StubExpr:
        return _StubExpr(
            lambda row: self(row) >= (other(row) if isinstance(other, _StubExpr) else other)
        )

    def __le__(self, other: object) -> _StubExpr:
        return _StubExpr(
            lambda row: self(row) <= (other(row) if isinstance(other, _StubExpr) else other)
        )


class _StubFunctions:
    @staticmethod
    def col(name: str) -> _StubExpr:
        return _StubExpr(lambda row: row.get(name))

    @staticmethod
    def lit(value: object) -> _StubExpr:
        return _StubExpr(lambda row: value)

    @staticmethod
    def to_date(expr: _StubExpr) -> _StubExpr:
        return _StubExpr(lambda row: str(expr(row)) if expr(row) is not None else None)


class _StubSparkFrame:
    def __init__(
        self,
        rows: list[dict[str, object]],
        columns: list[str] | None = None,
    ) -> None:
        self.rows = [dict(row) for row in rows]
        self.columns = list(columns or (rows[0].keys() if rows else ()))

    def filter(self, expr: _StubExpr) -> _StubSparkFrame:
        return _StubSparkFrame([row for row in self.rows if bool(expr(row))], columns=self.columns)

    def select(self, *names: str) -> _StubSparkFrame:
        selected = [{name: row.get(name) for name in names} for row in self.rows]
        return _StubSparkFrame(selected, columns=list(names))

    def withColumn(self, name: str, expr: _StubExpr) -> _StubSparkFrame:
        updated = [{**row, name: expr(row)} for row in self.rows]
        cols = self.columns if name in self.columns else [*self.columns, name]
        return _StubSparkFrame(updated, columns=cols)

    def take(self, n: int) -> list[dict[str, object]]:
        return self.rows[:n]


class _StubSparkSession:
    def createDataFrame(self, rows: list[dict[str, object]], schema=None) -> _StubSparkFrame:
        cols = list(schema.fieldNames()) if schema is not None else None
        return _StubSparkFrame(rows, columns=cols)


def test_load_persisted_daily_profile_loaders_filter_strictly_by_published_source_run_id(
    monkeypatch,
) -> None:
    import model_landscape.services.spark_refresh as spark_refresh_module

    monkeypatch.setattr(spark_refresh_module, "F", _StubFunctions)
    table_names = TableNames("main", "control_plane")

    def _rows_with_generations(base_row: dict[str, object]) -> _StubSparkFrame:
        return _StubSparkFrame(
            [
                {**base_row, "source_run_id": "gen-published"},
                {**base_row, "source_run_id": "gen-previous"},
                {**base_row, "source_run_id": "gen-failed"},
                {**base_row, "model_key": "other_model", "source_run_id": "gen-published"},
                {**base_row, "profile_date": "2025-12-01", "source_run_id": "gen-published"},
            ]
        )

    tables = {
        table_names.daily_quality_profiles: _rows_with_generations(
            {
                "model_key": "fraud_v1",
                "profile_date": "2026-01-10",
                "row_count": 50,
                "prediction_mean": 0.4,
                "prediction_std": 0.1,
                "null_rates": "{}",
                "label_row_count": 50,
                "computed_at": "2026-01-11T00:00:00+00:00",
            }
        ),
        table_names.daily_class_quality_profiles: _rows_with_generations(
            {
                "model_key": "fraud_v1",
                "profile_date": "2026-01-10",
                "class_basis": "actual",
                "class_value": "positive",
                "row_count": 20,
                "prediction_mean": 0.7,
                "prediction_std": 0.1,
                "null_rates": "{}",
                "label_row_count": 20,
                "computed_at": "2026-01-11T00:00:00+00:00",
            }
        ),
        table_names.daily_feature_profiles: _rows_with_generations(
            {
                "model_key": "fraud_v1",
                "profile_date": "2026-01-10",
                "feature_name": "amount",
                "feature_kind": "numeric",
                "row_count": 50,
                "non_null_count": 50,
                "null_pct": 0.0,
                "mean": 10.0,
                "std": 1.0,
                "min_value": 1.0,
                "max_value": 20.0,
                "distribution_json": '{"edges":[0,10,20],"counts":[25,25],"sample_values":[]}',
                "computed_at": "2026-01-11T00:00:00+00:00",
            }
        ),
        table_names.daily_class_feature_profiles: _rows_with_generations(
            {
                "model_key": "fraud_v1",
                "profile_date": "2026-01-10",
                "class_basis": "actual",
                "class_value": "positive",
                "feature_name": "amount",
                "feature_kind": "numeric",
                "row_count": 20,
                "non_null_count": 20,
                "null_pct": 0.0,
                "mean": 15.0,
                "std": 1.0,
                "min_value": 10.0,
                "max_value": 20.0,
                "distribution_json": '{"edges":[0,10,20],"counts":[0,20],"sample_values":[]}',
                "computed_at": "2026-01-11T00:00:00+00:00",
            }
        ),
        table_names.daily_performance_profiles: _rows_with_generations(
            {
                "model_key": "fraud_v1",
                "profile_date": "2026-01-10",
                "feature_name": "amount",
                "bin_label": "[0, 10)",
                "metric_name": "f1",
                "metric_value": 0.85,
                "row_count": 25,
                "volume_pct": 50.0,
                "computed_at": "2026-01-11T00:00:00+00:00",
            }
        ),
        table_names.daily_label_metrics: _rows_with_generations(
            {
                "model_key": "fraud_v1",
                "profile_date": "2026-01-10",
                "actual_positive_count": 20,
                "actual_negative_count": 30,
                "predicted_positive_count": 18,
                "predicted_negative_count": 32,
                "tp": 16,
                "fp": 2,
                "fn": 4,
                "tn": 28,
                "precision": 0.8889,
                "recall": 0.8,
                "f1": 0.8421,
                "accuracy": 0.88,
                "computed_at": "2026-01-11T00:00:00+00:00",
            }
        ),
    }

    repository = SparkRefreshRepository.__new__(SparkRefreshRepository)
    repository._spark = _StubSparkSession()
    repository._table_names = table_names
    repository._read_table = lambda table_name: tables[table_name]
    repository.get_latest_published_generation_id = lambda model_key: "gen-published"

    loaders = (
        (
            repository._load_persisted_daily_quality_profile_df,
            spark_refresh_module.QUALITY_PROFILE_SCHEMA,
        ),
        (
            repository._load_persisted_daily_class_quality_profile_df,
            spark_refresh_module.CLASS_QUALITY_PROFILE_SCHEMA,
        ),
        (
            repository._load_persisted_daily_feature_profile_df,
            spark_refresh_module.FEATURE_PROFILE_SCHEMA,
        ),
        (
            repository._load_persisted_daily_class_feature_profile_df,
            spark_refresh_module.CLASS_FEATURE_PROFILE_SCHEMA,
        ),
        (
            repository._load_persisted_daily_performance_profile_df,
            spark_refresh_module.PERFORMANCE_PROFILE_SCHEMA,
        ),
        (
            repository._load_persisted_daily_label_metric_df,
            spark_refresh_module.DAILY_LABEL_METRIC_SCHEMA,
        ),
    )

    for loader, expected_schema in loaders:
        frame = loader("fraud_v1", "2026-01-01", "2026-01-15")
        assert len(frame.rows) == 1
        assert frame.rows[0]["model_key"] == "fraud_v1"
        assert frame.rows[0]["profile_date"] == "2026-01-10"
        assert frame.columns == list(expected_schema.fieldNames())
        assert "source_run_id" not in frame.columns


def test_load_persisted_daily_profile_loaders_return_empty_typed_df_without_published_generation(
    monkeypatch,
) -> None:
    import model_landscape.services.spark_refresh as spark_refresh_module

    monkeypatch.setattr(spark_refresh_module, "F", _StubFunctions)
    table_names = TableNames("main", "control_plane")
    repository = SparkRefreshRepository.__new__(SparkRefreshRepository)
    repository._spark = _StubSparkSession()
    repository._table_names = table_names
    repository.get_latest_published_generation_id = lambda model_key: None

    def _forbid_table_read(table_name: str):
        raise AssertionError(f"Should not read {table_name} when no published generation exists")

    repository._read_table = _forbid_table_read

    loaders = (
        (
            repository._load_persisted_daily_quality_profile_df,
            spark_refresh_module.QUALITY_PROFILE_SCHEMA,
        ),
        (
            repository._load_persisted_daily_class_quality_profile_df,
            spark_refresh_module.CLASS_QUALITY_PROFILE_SCHEMA,
        ),
        (
            repository._load_persisted_daily_feature_profile_df,
            spark_refresh_module.FEATURE_PROFILE_SCHEMA,
        ),
        (
            repository._load_persisted_daily_class_feature_profile_df,
            spark_refresh_module.CLASS_FEATURE_PROFILE_SCHEMA,
        ),
        (
            repository._load_persisted_daily_performance_profile_df,
            spark_refresh_module.PERFORMANCE_PROFILE_SCHEMA,
        ),
        (
            repository._load_persisted_daily_label_metric_df,
            spark_refresh_module.DAILY_LABEL_METRIC_SCHEMA,
        ),
    )

    for loader, expected_schema in loaders:
        frame = loader("fraud_v1", "2026-01-01", "2026-01-15")
        assert frame.rows == []
        assert frame.columns == list(expected_schema.fieldNames())


def test_derive_refresh_result_skips_persisted_profile_merge_on_bootstrap(monkeypatch) -> None:
    import model_landscape.services.spark_refresh as spark_refresh_module

    monkeypatch.setattr(spark_refresh_module, "F", _StubFunctions)
    table_names = TableNames("main", "control_plane")
    repository = SparkRefreshRepository.__new__(SparkRefreshRepository)
    repository._spark = _StubSparkSession()
    repository._table_names = table_names

    persisted_loads: list[str] = []
    merge_calls: list[tuple[str, ...]] = []

    repository._load_persisted_daily_quality_profile_df = lambda *args: (
        persisted_loads.append("quality") or _StubSparkFrame([])
    )
    repository._load_persisted_daily_feature_profile_df = lambda *args: (
        persisted_loads.append("feature") or _StubSparkFrame([])
    )
    repository._load_persisted_daily_performance_profile_df = lambda *args: (
        persisted_loads.append("performance") or _StubSparkFrame([])
    )
    repository._merge_profile_df = lambda *, persisted_df, current_df, key_columns: (
        merge_calls.append(key_columns) or current_df
    )
    repository._derive_quality_history_rows_from_df = lambda **kwargs: []
    repository._derive_drift_rows_from_df = lambda **kwargs: []
    repository._derive_performance_rows_from_df = lambda **kwargs: []

    config = MonitorConfig(
        model_key="fraud_v1",
        display_name="Fraud V1",
        source_table="main.demo.inference",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            label_col="label",
            feature_columns=("amount",),
        ),
    )
    metadata_list = [
        {
            "window_id": "fraud_v1|rolling|2026-01-01|2026-01-01|2026-01-02|2026-01-02",
            "model_key": "fraud_v1",
            "window_grain": "daily",
            "window_start": "2026-01-02",
            "window_end": "2026-01-02",
            "baseline_start": "2026-01-01",
            "baseline_end": "2026-01-01",
            "baseline_kind": "rolling",
        }
    ]

    repository.derive_refresh_result_from_daily_profile_rows(
        config=config,
        metadata_list=metadata_list,
        current_daily_quality_profile_rows=[],
        current_daily_class_quality_profile_rows=[],
        current_daily_feature_profile_rows=[],
        current_daily_class_feature_profile_rows=[],
        current_daily_performance_profile_rows=[],
        current_daily_label_metric_rows=[],
        derivation_start="2026-01-01",
        derivation_end="2026-01-02",
        computed_at="2026-01-03T00:00:00+00:00",
        include_drift_quality=True,
        include_performance=True,
        scope="bootstrap",
    )

    assert persisted_loads == []
    assert merge_calls == []

    repository.derive_refresh_result_from_daily_profile_rows(
        config=config,
        metadata_list=metadata_list,
        current_daily_quality_profile_rows=[],
        current_daily_class_quality_profile_rows=[],
        current_daily_feature_profile_rows=[],
        current_daily_class_feature_profile_rows=[],
        current_daily_performance_profile_rows=[],
        current_daily_label_metric_rows=[],
        derivation_start="2026-01-01",
        derivation_end="2026-01-02",
        computed_at="2026-01-03T00:00:00+00:00",
        include_drift_quality=True,
        include_performance=True,
        scope="drift_quality",
    )

    assert persisted_loads == ["quality", "feature", "performance"]
    assert len(merge_calls) == 3

    persisted_loads.clear()
    merge_calls.clear()
    repository.derive_refresh_result_from_daily_profile_rows(
        config=config,
        metadata_list=metadata_list,
        current_daily_quality_profile_rows=[],
        current_daily_class_quality_profile_rows=[],
        current_daily_feature_profile_rows=[],
        current_daily_class_feature_profile_rows=[],
        current_daily_performance_profile_rows=[],
        current_daily_label_metric_rows=[],
        derivation_start="2026-01-01",
        derivation_end="2026-01-02",
        computed_at="2026-01-03T00:00:00+00:00",
        include_drift_quality=False,
        include_performance=True,
        scope="performance_repair",
    )

    assert persisted_loads == ["quality", "performance"]
    assert len(merge_calls) == 2


def test_spark_append_refresh_result_incident_and_class_profile_deletes(monkeypatch) -> None:
    import model_landscape.services.spark_refresh as spark_refresh_module

    monkeypatch.setattr(spark_refresh_module, "F", _StubFunctions)
    table_names = TableNames("main", "control_plane")

    def _stub_repo(existing_keys: set[tuple[str, str, str, str]]):
        deleted: list[tuple[str, str]] = []
        repo = SparkRefreshRepository.__new__(SparkRefreshRepository)
        repo._spark = _StubSparkSession()
        repo._table_names = table_names
        repo.get_latest_published_generation_id = lambda model_key: "gen-prev"
        repo._copy_generation_state = lambda *args, **kwargs: None
        repo.get_existing_window_keys = lambda model_key: set(existing_keys)
        repo._delete_where = lambda table_name, predicate: deleted.append((table_name, predicate))
        repo._append_df_to_table = lambda table_name, frame: None
        repo._rewrite_quality_summary = lambda model_key, source_run_id=None: None
        repo._sync_read_model = lambda: None
        # Bypass timestamp/coalesce Spark helpers for pure-Python execution.
        repo._typed_df_from_rows = lambda rows, **kwargs: _StubSparkFrame(rows)
        return repo, deleted

    # Cleared provisional false alarm at latest window deletes incident_history & incidents,
    # and deletes class profiles by profile_date (no class_basis filter).
    clear_keys = {("2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04")}
    clear_repo, clear_deleted = _stub_repo(clear_keys)
    clear_repo.append_refresh_result(
        "fraud_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            incident_history_rows=[],
            window_rows=[
                {
                    "window_id": "w-2026-01-04",
                    "model_key": "fraud_v1",
                    "window_grain": "daily",
                    "window_start": "2026-01-03",
                    "window_end": "2026-01-04",
                    "baseline_start": "2026-01-01",
                    "baseline_end": "2026-01-02",
                    "baseline_kind": "rolling",
                    "created_at": "2026-01-04T21:00:00+00:00",
                }
            ],
            daily_quality_profile_rows=[
                {
                    "model_key": "fraud_v1",
                    "profile_date": "2026-01-04",
                    "row_count": 50,
                    "prediction_mean": 0.5,
                    "prediction_std": 0.1,
                    "null_rates": "{}",
                    "label_row_count": 50,
                    "computed_at": "2026-01-04T21:00:00+00:00",
                }
            ],
            daily_feature_profile_rows=[
                {
                    "model_key": "fraud_v1",
                    "profile_date": "2026-01-04",
                    "feature_name": "amount",
                    "feature_kind": "numeric",
                    "row_count": 50,
                    "non_null_count": 50,
                    "null_pct": 0.0,
                    "mean": 10.0,
                    "std": 1.0,
                    "min_value": 1.0,
                    "max_value": 20.0,
                    "distribution_json": "{}",
                    "computed_at": "2026-01-04T21:00:00+00:00",
                }
            ],
        ),
        source_run_id="gen-new",
    )

    assert any(
        table == table_names.incident_history and "'w-2026-01-04'" in pred
        for table, pred in clear_deleted
    )
    assert any(table == table_names.incidents for table, _ in clear_deleted)
    class_quality_preds = [
        pred for table, pred in clear_deleted if table == table_names.daily_class_quality_profiles
    ]
    class_feature_preds = [
        pred for table, pred in clear_deleted if table == table_names.daily_class_feature_profiles
    ]
    assert class_quality_preds and all("class_basis" not in pred for pred in class_quality_preds)
    assert class_feature_preds and all("class_basis" not in pred for pred in class_feature_preds)

    # Interior-gap heal (window_end < persisted latest) must NOT delete incidents.
    gap_repo, gap_deleted = _stub_repo({("2026-01-07", "2026-01-08", "2026-01-09", "2026-01-10")})
    gap_repo.append_refresh_result(
        "fraud_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            incident_history_rows=[],
            window_rows=[
                {
                    "window_id": "w-2026-01-06",
                    "model_key": "fraud_v1",
                    "window_grain": "daily",
                    "window_start": "2026-01-05",
                    "window_end": "2026-01-06",
                    "baseline_start": "2026-01-03",
                    "baseline_end": "2026-01-04",
                    "baseline_kind": "rolling",
                    "created_at": "2026-01-15T12:00:00+00:00",
                }
            ],
        ),
        source_run_id="gen-gap",
    )

    assert not any(table == table_names.incidents for table, _ in gap_deleted)


def test_spark_prune_published_generations_excludes_running_and_newer_published_runs() -> None:
    spark = _spark()
    table_names = TableNames(catalog="main", schema="default")
    refresh_runs_df = spark.createDataFrame(
        [
            {
                "run_id": "gen-2",
                "model_key": "payments_risk_v1",
                "status": "completed",
                "generation_id": "gen-2",
                "published_at": "2026-01-21T00:05:00+00:00",
                "completed_at": "2026-01-21T00:05:00+00:00",
                "started_at": "2026-01-21T00:00:00+00:00",
            },
            {
                "run_id": "gen-1",
                "model_key": "payments_risk_v1",
                "status": "completed",
                "generation_id": "gen-1",
                "published_at": "2026-01-20T00:05:00+00:00",
                "completed_at": "2026-01-20T00:05:00+00:00",
                "started_at": "2026-01-20T00:00:00+00:00",
            },
            {
                "run_id": "run-active-inflight",
                "model_key": "payments_risk_v1",
                "status": "running",
                "generation_id": "",
                "published_at": None,
                "completed_at": None,
                "started_at": "2026-01-21T01:00:00+00:00",
            },
        ]
    )
    repository = RecordingSparkPersistenceRepository(
        spark=spark,
        table_names=table_names,
        table_frames={table_names.refresh_runs: refresh_runs_df},
    )

    repository.prune_published_generations("payments_risk_v1", keep=0)

    assert len(repository.deleted) == len(
        repository._generation_scoped_tables(include_quality_metrics=True)
    )
    for _, predicate in repository.deleted:
        assert "'gen-2'" in predicate
        assert "'run-active-inflight'" in predicate
        assert "'gen-1'" not in predicate
        assert "active_runs.status = 'running'" in predicate
        assert "active_runs.run_id = _t.source_run_id" in predicate
        assert "= COALESCE(_t.source_run_id" not in predicate
        assert "newer_published.generation_id = _t.source_run_id" in predicate
        assert (
            "newer_published.published_at >= CAST('2026-01-21T00:05:00+00:00' AS TIMESTAMP)"
            in predicate
        )

    repository.deleted.clear()
    repository.prune_published_generations("payments_risk_v1", keep=2)
    _, keep2_predicate = repository.deleted[0]
    assert "'gen-2'" in keep2_predicate
    assert "'gen-1'" in keep2_predicate
    assert (
        "newer_published.published_at >= CAST('2026-01-20T00:05:00+00:00' AS TIMESTAMP)"
        in keep2_predicate
    )


def test_spark_complete_refresh_run_syncs_read_model_only_on_publish() -> None:
    spark = _spark()
    table_names = TableNames(catalog="main", schema="default")

    class _ExecWarehouse(DummyWarehouse):
        def __init__(self) -> None:
            super().__init__(spark)
            self.executed_params: list[tuple[str, tuple]] = []

        def execute_params(self, sql: str, params: tuple) -> None:
            self.executed_params.append((sql, params))

    repository = RecordingSparkAppendRepository(spark=spark, table_names=table_names)
    repository._warehouse = _ExecWarehouse()  # type: ignore[assignment]

    repository.replace_all_refresh_results(
        "payments_risk_v1",
        RefreshResult(drift_rows=[], quality_rows=[], performance_rows=[], incident_rows=[]),
        source_run_id="gen-staged",
    )
    assert repository.synced is False

    repository.complete_refresh_run(
        "gen-staged",
        status="completed",
        generation_id="gen-staged",
        publish=True,
    )
    assert repository.synced is True


def test_spark_append_refresh_result_respects_explicit_incident_replacement_scope(
    monkeypatch,
) -> None:
    import model_landscape.services.spark_refresh as spark_refresh_module

    monkeypatch.setattr(spark_refresh_module, "F", _StubFunctions)
    table_names = TableNames("main", "control_plane")

    def _stub_repo():
        deleted: list[tuple[str, str]] = []
        repo = SparkRefreshRepository.__new__(SparkRefreshRepository)
        repo._spark = _StubSparkSession()
        repo._table_names = table_names
        repo.get_latest_published_generation_id = lambda model_key: "gen-prev"
        repo._copy_generation_state = lambda *args, **kwargs: None
        repo._delete_where = lambda table_name, predicate: deleted.append((table_name, predicate))
        repo._append_df_to_table = lambda table_name, frame: None
        repo._rewrite_quality_summary = lambda model_key, source_run_id=None: None
        repo._sync_read_model = lambda: None
        repo._typed_df_from_rows = lambda rows, **kwargs: _StubSparkFrame(rows)
        return repo, deleted

    # Pure interior gap heal must delete neither incident_history nor incidents.
    gap_repo, gap_deleted = _stub_repo()
    gap_repo.append_refresh_result(
        "fraud_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            incident_history_rows=[],
            window_rows=[
                {
                    "window_id": "w-2026-01-09",
                    "model_key": "fraud_v1",
                    "window_grain": "daily",
                    "window_start": "2026-01-08",
                    "window_end": "2026-01-09",
                    "baseline_start": "2026-01-06",
                    "baseline_end": "2026-01-07",
                    "baseline_kind": "rolling",
                    "created_at": "2026-01-15T12:00:00+00:00",
                    "source_observed_at": "2026-01-15T12:00:00+00:00",
                }
            ],
            replace_current_incidents=False,
            incident_history_replace_window_ids=(),
        ),
        source_run_id="gen-gap",
    )

    assert not any(table == table_names.incident_history for table, _ in gap_deleted)
    assert not any(table == table_names.incidents for table, _ in gap_deleted)
    assert any(
        table == table_names.comparison_windows and "'w-2026-01-09'" in pred
        for table, pred in gap_deleted
    )

    # Mixed gap + provisional rescore deletes incident_history only for the provisional window
    # and replaces current incidents.
    mixed_repo, mixed_deleted = _stub_repo()
    mixed_repo.append_refresh_result(
        "fraud_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            incident_history_rows=[],
            window_rows=[
                {
                    "window_id": "w-2026-01-06",
                    "model_key": "fraud_v1",
                    "window_grain": "daily",
                    "window_start": "2026-01-05",
                    "window_end": "2026-01-06",
                    "baseline_start": "2026-01-03",
                    "baseline_end": "2026-01-04",
                    "baseline_kind": "rolling",
                    "created_at": "2026-01-11T12:00:00+00:00",
                    "source_observed_at": "2026-01-11T12:00:00+00:00",
                },
                {
                    "window_id": "w-2026-01-10",
                    "model_key": "fraud_v1",
                    "window_grain": "daily",
                    "window_start": "2026-01-09",
                    "window_end": "2026-01-10",
                    "baseline_start": "2026-01-07",
                    "baseline_end": "2026-01-08",
                    "baseline_kind": "rolling",
                    "created_at": "2026-01-11T12:00:00+00:00",
                    "source_observed_at": "2026-01-11T12:00:00+00:00",
                },
            ],
            replace_current_incidents=True,
            incident_history_replace_window_ids=("w-2026-01-10",),
        ),
        source_run_id="gen-mixed",
    )

    history_preds = [pred for table, pred in mixed_deleted if table == table_names.incident_history]
    assert len(history_preds) == 1
    assert "'w-2026-01-10'" in history_preds[0]
    assert "'w-2026-01-06'" not in history_preds[0]
    assert any(table == table_names.incidents for table, _ in mixed_deleted)


def test_spark_numeric_histogram_schema_version_patterns_without_jvm() -> None:
    import re

    import model_landscape.services.spark_refresh as spark_refresh_module

    window_fields = {field.name: field for field in spark_refresh_module.WINDOW_WRITE_SCHEMA.fields}
    assert "source_observed_at" in window_fields
    assert window_fields["source_observed_at"].nullable is True

    key_re = re.compile(spark_refresh_module._SCHEMA_VERSION_KEY_PATTERN)
    int_re = re.compile(spark_refresh_module._SCHEMA_VERSION_INT_PATTERN)

    unversioned = '{"edges": [0.0, 1.0], "counts": [10.0]}'
    assert key_re.search(unversioned) is None

    for valid_json in (
        '{"schema_version": 1, "edges": [0.0, 1.0], "counts": [10.0]}',
        '{"edges": [0.0, 1.0], "counts": [10.0], "schema_version": 1}',
        '{"schema_version":1}',
    ):
        assert key_re.search(valid_json) is not None
        assert int_re.search(valid_json) is not None

    for invalid_json in (
        '{"schema_version": 99, "edges": [0.0, 1.0], "counts": [10.0]}',
        '{"schema_version": 10, "edges": [0.0, 1.0], "counts": [10.0]}',
        '{"schema_version": "99", "edges": [0.0, 1.0], "counts": [10.0]}',
        '{"schema_version": "1", "edges": [0.0, 1.0], "counts": [10.0]}',
        '{"schema_version": null, "edges": [0.0, 1.0], "counts": [10.0]}',
        '{"schema_version": true, "edges": [0.0, 1.0], "counts": [10.0]}',
        '{"schema_version": false, "edges": [0.0, 1.0], "counts": [10.0]}',
        '{"schema_version": 1.0, "edges": [0.0, 1.0], "counts": [10.0]}',
        '{"schema_version": 1.5, "edges": [0.0, 1.0], "counts": [10.0]}',
        '{"schema_version": [1], "edges": [0.0, 1.0], "counts": [10.0]}',
        '{"schema_version": {}, "edges": [0.0, 1.0], "counts": [10.0]}',
    ):
        assert key_re.search(invalid_json) is not None
        assert int_re.search(invalid_json) is None


def test_spark_window_observations_prefer_source_observed_at_and_fall_back_to_created_at() -> None:
    spark = _spark()
    table_names = TableNames(catalog="main", schema="default")
    refresh_runs_df = spark.createDataFrame(
        [
            {
                "model_key": "fraud_v1",
                "generation_id": "gen-1",
                "published_at": "2026-01-12T00:05:00+00:00",
                "completed_at": "2026-01-12T00:05:00+00:00",
                "started_at": "2026-01-12T00:00:00+00:00",
            }
        ]
    )
    seed_repo = RecordingSparkAppendRepository(spark=spark, table_names=table_names)
    windows_df = seed_repo._window_df_from_rows(
        [
            {
                "window_id": "w-1",
                "model_key": "fraud_v1",
                "window_grain": "daily",
                "window_start": "2026-01-09",
                "window_end": "2026-01-10",
                "baseline_start": "2026-01-07",
                "baseline_end": "2026-01-08",
                "baseline_kind": "rolling",
                "created_at": "2026-01-12T00:09:00+00:00",
                "source_observed_at": "2026-01-12T00:01:00+00:00",
            },
            {
                "window_id": "w-2",
                "model_key": "fraud_v1",
                "window_grain": "daily",
                "window_start": "2026-01-08",
                "window_end": "2026-01-09",
                "baseline_start": "2026-01-06",
                "baseline_end": "2026-01-07",
                "baseline_kind": "rolling",
                "created_at": "2026-01-11T00:05:00+00:00",
            },
        ],
        source_run_id="gen-1",
    )
    repository = RecordingSparkPersistenceRepository(
        spark=spark,
        table_names=table_names,
        table_frames={
            table_names.refresh_runs: refresh_runs_df,
            table_names.comparison_windows: windows_df,
        },
    )

    observations = repository.get_existing_window_observations("fraud_v1")
    key_1 = ("2026-01-07", "2026-01-08", "2026-01-09", "2026-01-10")
    key_2 = ("2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09")
    assert observations == {
        key_1: "2026-01-12T00:01:00+00:00",
        key_2: "2026-01-11T00:05:00+00:00",
    }

    # Pre-migration table without a source_observed_at column falls back cleanly to created_at.
    legacy_repo = RecordingSparkPersistenceRepository(
        spark=spark,
        table_names=table_names,
        table_frames={
            table_names.refresh_runs: refresh_runs_df,
            table_names.comparison_windows: windows_df.drop("source_observed_at"),
        },
    )
    assert legacy_repo.get_existing_window_observations("fraud_v1") == {
        key_1: "2026-01-12T00:09:00+00:00",
        key_2: "2026-01-11T00:05:00+00:00",
    }


def test_spark_numeric_drift_strict_schema_version_validation_and_warning_diagnostic(
    caplog,
) -> None:
    spark = _spark()
    repository = PersistedSparkRefreshRepository(
        spark=spark,
        persisted_quality_rows=[],
        persisted_feature_rows=[],
        persisted_performance_rows=[],
    )
    bad_cases = {
        "bad_int": '{"schema_version": 99, "edges": [0.0, 1.0, 2.0], "counts": [0.0, 100.0]}',
        "bad_str_99": '{"schema_version": "99", "edges": [0.0, 1.0, 2.0], "counts": [0.0, 100.0]}',
        "bad_str_1": '{"schema_version": "1", "edges": [0.0, 1.0, 2.0], "counts": [0.0, 100.0]}',
        "bad_null": '{"schema_version": null, "edges": [0.0, 1.0, 2.0], "counts": [0.0, 100.0]}',
        "bad_bool": '{"schema_version": true, "edges": [0.0, 1.0, 2.0], "counts": [0.0, 100.0]}',
        "bad_float": '{"schema_version": 1.5, "edges": [0.0, 1.0, 2.0], "counts": [0.0, 100.0]}',
    }
    feature_names = ("valid_v1", "valid_legacy", "empty_day", *bad_cases.keys())
    config = MonitorConfig(
        model_key="hist_strict_v1",
        display_name="Histogram Strict Validation",
        source_table="unused_source",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            feature_columns=feature_names,
        ),
        problem_type="classification",
    )

    def _feature_row(profile_date: str, feature_name: str, dist_json: str) -> dict[str, object]:
        return {
            "model_key": "hist_strict_v1",
            "profile_date": profile_date,
            "feature_name": feature_name,
            "feature_kind": "numeric",
            "row_count": 100,
            "non_null_count": 100,
            "null_pct": 0.0,
            "mean": 1.0,
            "std": 0.25,
            "min_value": 0.0,
            "max_value": 2.0,
            "distribution_json": dist_json,
            "computed_at": "2026-01-03T00:00:00+00:00",
        }

    valid_base = '{"schema_version": 1, "edges": [0.0, 1.0, 2.0], "counts": [100.0, 0.0]}'
    valid_cur = '{"schema_version": 1, "edges": [0.0, 1.0, 2.0], "counts": [0.0, 100.0]}'
    legacy_base = '{"edges": [0.0, 1.0, 2.0], "counts": [100.0, 0.0]}'
    legacy_cur = '{"edges": [0.0, 1.0, 2.0], "counts": [0.0, 100.0]}'

    rows: list[dict[str, object]] = [
        _feature_row("2026-01-01", "valid_v1", valid_base),
        _feature_row("2026-01-02", "valid_v1", valid_cur),
        _feature_row("2026-01-01", "valid_legacy", legacy_base),
        _feature_row("2026-01-02", "valid_legacy", legacy_cur),
        _feature_row("2026-01-01", "empty_day", "{}"),
        _feature_row("2026-01-02", "empty_day", "{}"),
    ]
    for feature_name, bad_json in bad_cases.items():
        rows.append(_feature_row("2026-01-01", feature_name, valid_base))
        rows.append(_feature_row("2026-01-02", feature_name, bad_json))

    metadata_df = repository._metadata_df(
        [
            {
                "window_id": "hist_strict_v1|rolling|2026-01-01|2026-01-01|2026-01-02|2026-01-02",
                "model_key": "hist_strict_v1",
                "window_grain": "daily",
                "window_start": "2026-01-02",
                "window_end": "2026-01-02",
                "baseline_start": "2026-01-01",
                "baseline_end": "2026-01-01",
                "baseline_kind": "rolling",
            }
        ],
        default_model_key="hist_strict_v1",
    )
    feature_df = repository._daily_feature_profile_df_from_rows(
        rows, default_model_key="hist_strict_v1"
    )

    with caplog.at_level("WARNING", logger="model_landscape.services.spark_refresh"):
        drift_rows = repository._derive_numeric_drift_rows_from_df(
            config=config,
            metadata_df=metadata_df,
            feature_df=feature_df,
            computed_at="2026-01-03T00:00:00+00:00",
        )

    assert {row["feature_name"] for row in drift_rows} == {"valid_v1", "valid_legacy"}
    assert any(
        "Rejected 6 numeric feature profile row(s)" in message and "hist_strict_v1" in message
        for message in caplog.messages
    )


def test_spark_append_refresh_result_preserves_earliest_created_at_without_jvm(
    monkeypatch,
) -> None:
    import model_landscape.services.spark_refresh as spark_refresh_module

    monkeypatch.setattr(spark_refresh_module, "F", _StubFunctions)
    table_names = TableNames("main", "control_plane")
    written_windows: list[dict[str, object]] = []

    repo = SparkRefreshRepository.__new__(SparkRefreshRepository)
    repo._spark = _StubSparkSession()
    repo._table_names = table_names
    repo.get_latest_published_generation_id = lambda model_key: "gen-1"
    repo._copy_generation_state = lambda *args, **kwargs: None
    repo._load_existing_window_created_at = lambda model_key, generation_ids: (
        {"w-1": "2026-01-10T02:00:00+00:00"},
        {
            ("2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"): "2026-01-10T02:00:00+00:00",
            ("2026-01-07", "2026-01-08", "2026-01-09", "2026-01-10"): "2026-01-11T03:00:00+00:00",
        },
    )
    repo._delete_where = lambda table_name, predicate: None
    repo._rewrite_quality_summary = lambda model_key, source_run_id=None: None
    repo._sync_read_model = lambda: None
    repo._typed_df_from_rows = lambda rows, **kwargs: _StubSparkFrame(rows)

    def _record_append(table_name: str, frame) -> None:
        if table_name == table_names.comparison_windows:
            written_windows.extend(frame.rows)

    repo._append_df_to_table = _record_append

    repo.append_refresh_result(
        "fraud_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            window_rows=[
                {
                    "window_id": "w-1",
                    "model_key": "fraud_v1",
                    "window_grain": "daily",
                    "window_start": "2026-01-08",
                    "window_end": "2026-01-09",
                    "baseline_start": "2026-01-06",
                    "baseline_end": "2026-01-07",
                    "baseline_kind": "rolling",
                    "created_at": "2026-01-10T18:00:00+00:00",
                    "source_observed_at": "2026-01-10T18:00:00+00:00",
                },
                {
                    "window_id": "w-2-matched-by-key",
                    "model_key": "fraud_v1",
                    "window_grain": "daily",
                    "window_start": "2026-01-09",
                    "window_end": "2026-01-10",
                    "baseline_start": "2026-01-07",
                    "baseline_end": "2026-01-08",
                    "baseline_kind": "rolling",
                    "created_at": "2026-01-11T18:00:00+00:00",
                    "source_observed_at": "2026-01-11T18:00:00+00:00",
                },
                {
                    "window_id": "w-3-new",
                    "model_key": "fraud_v1",
                    "window_grain": "daily",
                    "window_start": "2026-01-10",
                    "window_end": "2026-01-11",
                    "baseline_start": "2026-01-08",
                    "baseline_end": "2026-01-09",
                    "baseline_kind": "rolling",
                    "created_at": "2026-01-12T06:00:00+00:00",
                    "source_observed_at": "2026-01-12T06:00:00+00:00",
                },
            ],
            replace_current_incidents=False,
            incident_history_replace_window_ids=(),
        ),
        source_run_id="gen-2",
    )

    by_id = {str(row["window_id"]): row for row in written_windows}
    assert by_id["w-1"]["created_at"] == "2026-01-10T02:00:00+00:00"
    assert by_id["w-1"]["source_observed_at"] == "2026-01-10T18:00:00+00:00"
    assert by_id["w-2-matched-by-key"]["created_at"] == "2026-01-11T03:00:00+00:00"
    assert by_id["w-2-matched-by-key"]["source_observed_at"] == "2026-01-11T18:00:00+00:00"
    assert by_id["w-3-new"]["created_at"] == "2026-01-12T06:00:00+00:00"
    assert by_id["w-3-new"]["source_observed_at"] == "2026-01-12T06:00:00+00:00"


def test_spark_window_timestamps_and_append_preserve_earliest_created_at() -> None:
    spark = _spark()
    table_names = TableNames(catalog="main", schema="default")
    refresh_runs_df = spark.createDataFrame(
        [
            {
                "model_key": "fraud_v1",
                "generation_id": "gen-1",
                "published_at": "2026-01-12T00:05:00+00:00",
                "completed_at": "2026-01-12T00:05:00+00:00",
                "started_at": "2026-01-12T00:00:00+00:00",
            }
        ]
    )
    seed_repo = RecordingSparkAppendRepository(spark=spark, table_names=table_names)
    windows_df = seed_repo._window_df_from_rows(
        [
            {
                "window_id": "w-1",
                "model_key": "fraud_v1",
                "window_grain": "daily",
                "window_start": "2026-01-09",
                "window_end": "2026-01-10",
                "baseline_start": "2026-01-07",
                "baseline_end": "2026-01-08",
                "baseline_kind": "rolling",
                "created_at": "2026-01-10T06:00:00+00:00",
                "source_observed_at": "2026-01-10T12:00:00+00:00",
            },
            {
                "window_id": "w-1",
                "model_key": "fraud_v1",
                "window_grain": "daily",
                "window_start": "2026-01-09",
                "window_end": "2026-01-10",
                "baseline_start": "2026-01-07",
                "baseline_end": "2026-01-08",
                "baseline_kind": "rolling",
                "created_at": "2026-01-10T02:00:00+00:00",
                "source_observed_at": "2026-01-10T08:00:00+00:00",
            },
        ],
        source_run_id="gen-1",
    )

    appended_frames: dict[str, object] = {}

    class _CapturingAppendRepo(RecordingSparkAppendRepository):
        def _copy_generation_state(
            self,
            model_key: str,
            *,
            from_generation_id: str,
            to_generation_id: str,
        ) -> None:
            del model_key, from_generation_id, to_generation_id

        def _append_df_to_table(self, table_name: str, frame) -> None:
            appended_frames[table_name] = frame
            super()._append_df_to_table(table_name, frame)

    repository = _CapturingAppendRepo(
        spark=spark,
        table_names=table_names,
        table_frames={
            table_names.refresh_runs: refresh_runs_df,
            table_names.comparison_windows: windows_df,
        },
    )

    key_1 = ("2026-01-07", "2026-01-08", "2026-01-09", "2026-01-10")
    key_2 = ("2026-01-08", "2026-01-09", "2026-01-10", "2026-01-11")
    assert repository.get_existing_window_timestamps("fraud_v1") == {
        key_1: ("2026-01-10T12:00:00+00:00", "2026-01-10T02:00:00+00:00"),
    }

    repository.append_refresh_result(
        "fraud_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            window_rows=[
                {
                    "window_id": "w-1",
                    "model_key": "fraud_v1",
                    "window_grain": "daily",
                    "window_start": "2026-01-09",
                    "window_end": "2026-01-10",
                    "baseline_start": "2026-01-07",
                    "baseline_end": "2026-01-08",
                    "baseline_kind": "rolling",
                    "created_at": "2026-01-11T06:00:00+00:00",
                    "source_observed_at": "2026-01-11T06:00:00+00:00",
                },
                {
                    "window_id": "w-2",
                    "model_key": "fraud_v1",
                    "window_grain": "daily",
                    "window_start": "2026-01-10",
                    "window_end": "2026-01-11",
                    "baseline_start": "2026-01-08",
                    "baseline_end": "2026-01-09",
                    "baseline_kind": "rolling",
                    "created_at": "2026-01-11T06:00:00+00:00",
                    "source_observed_at": "2026-01-11T06:00:00+00:00",
                },
            ],
            replace_current_incidents=False,
            incident_history_replace_window_ids=(),
        ),
        source_run_id="gen-2",
    )

    gen2_runs_df = spark.createDataFrame(
        [
            {
                "model_key": "fraud_v1",
                "generation_id": "gen-2",
                "published_at": "2026-01-12T01:05:00+00:00",
                "completed_at": "2026-01-12T01:05:00+00:00",
                "started_at": "2026-01-12T01:00:00+00:00",
            }
        ]
    )
    readback_repo = RecordingSparkPersistenceRepository(
        spark=spark,
        table_names=table_names,
        table_frames={
            table_names.refresh_runs: gen2_runs_df,
            table_names.comparison_windows: appended_frames[table_names.comparison_windows],
        },
    )
    assert readback_repo.get_existing_window_timestamps("fraud_v1") == {
        key_1: ("2026-01-11T06:00:00+00:00", "2026-01-10T02:00:00+00:00"),
        key_2: ("2026-01-11T06:00:00+00:00", "2026-01-11T06:00:00+00:00"),
    }


def test_window_df_from_rows_sanitizes_blank_and_na_timestamps() -> None:
    import pandas as pd

    repository = SparkRefreshRepository.__new__(SparkRefreshRepository)
    captured_payload: list[dict[str, object]] = []

    def _capture_typed_df(rows, **kwargs):
        del kwargs
        captured_payload.extend(rows)
        return rows

    repository._typed_df_from_rows = _capture_typed_df

    repository._window_df_from_rows(
        [
            {
                "window_id": "w-blank",
                "model_key": "fraud_v1",
                "window_grain": "daily",
                "window_start": "2026-01-03",
                "window_end": "2026-01-04",
                "baseline_start": "2026-01-01",
                "baseline_end": "2026-01-02",
                "baseline_kind": "rolling",
                "created_at": "   ",
                "source_observed_at": "   ",
            },
            {
                "window_id": "w-nat",
                "model_key": "fraud_v1",
                "window_grain": "daily",
                "window_start": "2026-01-04",
                "window_end": "2026-01-05",
                "baseline_start": "2026-01-02",
                "baseline_end": "2026-01-03",
                "baseline_kind": "rolling",
                "created_at": pd.NaT,
                "source_observed_at": pd.NaT,
            },
            {
                "window_id": "w-na",
                "model_key": "fraud_v1",
                "window_grain": "daily",
                "window_start": "2026-01-05",
                "window_end": "2026-01-06",
                "baseline_start": "2026-01-03",
                "baseline_end": "2026-01-04",
                "baseline_kind": "rolling",
                "created_at": pd.NA,
                "source_observed_at": pd.NA,
            },
        ],
        source_run_id="gen-sanitize",
    )

    by_window_id = {str(row["window_id"]): row for row in captured_payload}
    for window_id in ("w-blank", "w-nat", "w-na"):
        created_at = by_window_id[window_id]["created_at"]
        source_observed_at = by_window_id[window_id]["source_observed_at"]
        assert isinstance(created_at, str)
        assert created_at.strip() != ""
        assert created_at not in {"NaT", "<NA>"}
        assert not pd.isna(pd.to_datetime(created_at, errors="coerce", utc=True))
        assert source_observed_at is None
