from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import replace
from datetime import datetime, timedelta
from threading import Lock

import pandas as pd
import pytest

from model_landscape.config import settings
from model_landscape.domain.models import (
    InferenceContract,
    MLflowLineage,
    MonitorConfig,
    MonitorRuntimeState,
    RefreshResult,
)
from model_landscape.services import refresh_runner as refresh_runner_module
from model_landscape.services.control_plane import (
    ControlPlaneRepository,
    PermanentDeleteUnsupportedError,
)
from model_landscape.services.inference_contracts import build_inference_contract as build_contract
from model_landscape.services.onboarding import build_default_baseline, build_fixed_baseline
from model_landscape.services.refresh_engine import (
    build_daily_feature_profile_rows,
    build_daily_performance_profile_rows,
    build_daily_quality_profile_rows,
)
from model_landscape.services.refresh_runner import (
    MonitorRefreshResult,
    RefreshCounts,
    run_refresh_cycle,
)
from model_landscape.services.spark_refresh import SparkDailyProfiles
from model_landscape.services.table_names import TableNames


class FakeWarehouse:
    def __init__(self) -> None:
        self.executed: list[str] = []
        self.executed_params: list[tuple[str, tuple]] = []
        self.executed_atomic_params: list[tuple[str, tuple]] = []
        self.batch_calls: list[tuple[str, list[tuple]]] = []
        self.queries: list[str] = []
        self.query_param_calls: list[tuple[str, tuple]] = []
        self.distinct_model_ids = 2
        self.duplicate_label_keys = 0
        self.alter_field_already_exists = False
        self.schema_exists = False
        self.catalog_exists = False
        self.existing_tables: set[str] = set()
        self.table_schemas: dict[str, list[dict[str, str]]] = {}
        self.fail_create_schema = False
        self.fail_create_table = False
        self.fail_atomic_delete = False
        self.latest_published_generation = "published-1"
        self.comparison_window_rows: list[dict[str, object]] = []
        self.drift_window_rows: list[dict[str, object]] = []
        self._tracked_refresh_runs: dict[str, dict[str, object]] = {}
        self._tracked_runtime_states: dict[str, dict[str, object]] = {}
        self.monitor_row = {
            "model_key": "payments_risk_v1",
            "display_name": "Payments Risk",
            "source_table": "catalog.schema.inference_logs",
            "timestamp_col": "event_ts",
            "model_id_col": "model_id",
            "model_id_value": "m1",
            "prediction_col": "prediction",
            "model_version_col": "",
            "model_version_value": "",
            "prediction_score_col": "",
            "label_col": "label",
            "entity_id_col": "entity_id",
            "feature_columns": '["amount","segment"]',
            "slice_columns": '["segment"]',
            "categorical_columns": '["segment"]',
            "baseline_kind": "rolling",
            "baseline_n_days": 7,
            "baseline_start": "",
            "baseline_end": "",
            "baseline_max_comparison_days": 90,
            "problem_type": "classification",
            "labels_table": "",
            "labels_join_col": "",
            "labels_order_col": "",
            "performance_metric_names": '["f1","precision","recall"]',
            "default_performance_metric": "f1",
            "performance_binning_mode": "quantile",
            "performance_binning_clip_percentile": None,
            "drift_cadence_preset": "6h",
            "performance_cadence_preset": "disabled",
            "schedule_enabled": True,
            "threshold_overrides": "{}",
            "mlflow_experiment_name": "",
            "mlflow_experiment_id": "",
            "mlflow_run_id": "",
            "mlflow_registered_model_name": "",
            "mlflow_model_version": "",
            "created_by": "app",
            "status": "active",
        }

    def execute(self, sql: str) -> None:
        if "CREATE SCHEMA IF NOT EXISTS" in sql:
            if self.fail_create_schema:
                raise Exception("[PERMISSION_DENIED] Missing CREATE privilege")
            self.schema_exists = True
        if "CREATE TABLE IF NOT EXISTS" in sql:
            if self.fail_create_table:
                raise Exception("[PERMISSION_DENIED] Missing CREATE privilege")
            table_name = sql.split("CREATE TABLE IF NOT EXISTS", 1)[1].split("(", 1)[0].strip()
            self.existing_tables.add(table_name)
        if self.alter_field_already_exists and "ALTER TABLE" in sql and "ADD COLUMNS" in sql:
            raise Exception("[FIELD_ALREADY_EXISTS] Column already exists")
        if "ALTER TABLE" in sql and "ADD COLUMNS" in sql:
            table_name = sql.split("ALTER TABLE", 1)[1].split("ADD COLUMNS", 1)[0].strip()
            payload = sql.split("ADD COLUMNS", 1)[1].strip()
            payload = payload.removeprefix("(").removesuffix(")")
            column_name, data_type = payload.split(None, 1)
            schema = list(self.table_schemas.get(table_name, []))
            schema.append({"col_name": column_name.strip("`"), "data_type": data_type.strip()})
            self.table_schemas[table_name] = schema
        self.executed.append(sql)

    def execute_params(self, sql: str, params: tuple) -> None:
        self.executed_params.append((sql, params))
        if ("INSERT INTO" in sql and "monitor_configs" in sql) or (
            "MERGE INTO" in sql and "monitor_configs" in sql
        ):
            array_literals = re.findall(r"ARRAY\\(([^)]*)\\)", sql)
            performance_metric_names = "[]"
            if len(array_literals) >= 4:
                values = [
                    token.strip().strip("'")
                    for token in array_literals[3].split(",")
                    if token.strip()
                ]
                performance_metric_names = json.dumps(values)
            self.monitor_row = {
                "model_key": params[0],
                "display_name": params[1],
                "source_table": params[2],
                "timestamp_col": params[3],
                "model_id_col": params[4],
                "model_id_value": params[5],
                "prediction_col": params[6],
                "model_version_col": params[7],
                "model_version_value": params[8],
                "prediction_score_col": params[9],
                "label_col": params[10],
                "entity_id_col": params[11],
                "feature_columns": '["amount","segment"]',
                "slice_columns": '["segment"]',
                "categorical_columns": '["segment"]',
                "baseline_kind": params[12],
                "baseline_n_days": params[13],
                "baseline_start": params[14] or "",
                "baseline_end": params[15] or "",
                "baseline_max_comparison_days": params[16],
                "problem_type": params[17],
                "labels_table": params[18],
                "labels_join_col": params[19],
                "labels_order_col": params[20],
                "performance_metric_names": performance_metric_names,
                "default_performance_metric": params[21],
                "performance_binning_mode": params[22],
                "performance_binning_clip_percentile": params[23],
                "drift_cadence_preset": params[24],
                "performance_cadence_preset": params[25],
                "schedule_enabled": params[26],
                "threshold_overrides": params[27],
                "mlflow_experiment_name": params[28],
                "mlflow_experiment_id": params[29],
                "mlflow_run_id": params[30],
                "mlflow_registered_model_name": params[31],
                "mlflow_model_version": params[32],
                "created_by": params[33],
                "status": params[34],
            }
        elif "INSERT INTO" in sql and "refresh_runs" in sql:
            run_id = str(params[0])
            self._tracked_refresh_runs[run_id] = {
                "run_id": run_id,
                "model_key": params[1],
                "status": params[5],
                "generation_id": params[20] if len(params) > 20 else "",
                "published_at": None,
                "error_message": params[19] if len(params) > 19 else "",
            }
        elif "UPDATE" in sql and "refresh_runs" in sql and "AND status = 'running'" in sql:
            run_id = str(params[-1])
            existing = self._tracked_refresh_runs.get(run_id)
            if existing is not None and str(existing.get("status") or "") == "running":
                existing["status"] = params[0]
                existing["error_message"] = params[12]
                existing["generation_id"] = params[13]
                existing["published_at"] = params[14]
        elif (
            "UPDATE" in sql
            and "monitor_runtime_state" in sql
            and "owner_run_id = ''" in sql
            and "lease_expires_at = CAST(NULL AS TIMESTAMP)" in sql
        ):
            model_key = str(params[0])
            existing = self._tracked_runtime_states.get(model_key)
            if existing is not None and str(existing.get("owner_run_id") or "") == str(params[1]):
                current_rev = int(existing.get("owner_revision") or 0)
                if len(params) == 2 or current_rev <= int(params[2]):
                    existing["owner_run_id"] = ""
                    existing["owner_revision"] = current_rev + 1
                    existing["lease_expires_at"] = None
        elif "UPDATE" in sql and "monitor_runtime_state" in sql and "bootstrap_status = %s" in sql:
            model_key = str(params[12])
            existing = self._tracked_runtime_states.get(model_key)
            if existing is not None:
                cur_owner = str(existing.get("owner_run_id") or "")
                cur_rev = existing.get("owner_revision")
                if len(params) == 15:
                    allowed = (
                        cur_owner == str(params[13])
                        and cur_rev is not None
                        and int(cur_rev) == int(params[14])
                    )
                else:
                    allowed = cur_owner == str(params[13]) or not cur_owner
                if allowed:
                    existing.update(
                        {
                            "bootstrap_status": params[0],
                            "last_drift_refresh_at": params[1],
                            "last_performance_refresh_at": params[2],
                            "next_drift_due_at": params[3],
                            "next_performance_due_at": params[4],
                            "last_label_watermark": params[5],
                            "last_run_status": params[6],
                            "last_run_error": params[7],
                            "last_run_started_at": params[8],
                            "last_run_completed_at": params[9],
                            "backoff_until": params[10],
                            "consecutive_failures": params[11],
                        }
                    )
        elif "MERGE INTO" in sql and "monitor_runtime_state" in sql:
            model_key = str(params[0])
            if "COALESCE(target.owner_revision, 0) + 1" in sql:
                run_id = str(params[1])
                expires_iso = str(params[2])
                now_iso = str(params[3])
                existing = self._tracked_runtime_states.get(model_key)
                if existing is None:
                    self._tracked_runtime_states[model_key] = {
                        "model_key": model_key,
                        "bootstrap_status": "pending",
                        "last_drift_refresh_at": None,
                        "last_performance_refresh_at": None,
                        "next_drift_due_at": None,
                        "next_performance_due_at": None,
                        "last_label_watermark": "",
                        "last_run_status": "",
                        "last_run_error": "",
                        "last_run_started_at": None,
                        "last_run_completed_at": None,
                        "backoff_until": None,
                        "consecutive_failures": 0,
                        "owner_run_id": run_id,
                        "owner_revision": 1,
                        "lease_expires_at": expires_iso,
                    }
                else:
                    cur_owner = str(existing.get("owner_run_id") or "").strip()
                    cur_exp = existing.get("lease_expires_at")
                    can_acquire = (
                        not cur_owner
                        or cur_owner == run_id
                        or cur_exp is None
                        or str(cur_exp) <= now_iso
                    )
                    if can_acquire:
                        existing["owner_run_id"] = run_id
                        existing["owner_revision"] = int(existing.get("owner_revision") or 0) + 1
                        existing["lease_expires_at"] = expires_iso
            else:
                existing = self._tracked_runtime_states.get(model_key)
                if existing is None:
                    self._tracked_runtime_states[model_key] = {
                        "model_key": model_key,
                        "bootstrap_status": params[1],
                        "last_drift_refresh_at": params[2],
                        "last_performance_refresh_at": params[3],
                        "next_drift_due_at": params[4],
                        "next_performance_due_at": params[5],
                        "last_label_watermark": params[6],
                        "last_run_status": params[7],
                        "last_run_error": params[8],
                        "last_run_started_at": params[9],
                        "last_run_completed_at": params[10],
                        "backoff_until": params[11],
                        "consecutive_failures": params[12],
                        "owner_run_id": None,
                        "owner_revision": None,
                        "lease_expires_at": None,
                    }
                else:
                    existing.update(
                        {
                            "bootstrap_status": params[1],
                            "last_drift_refresh_at": params[2],
                            "last_performance_refresh_at": params[3],
                            "next_drift_due_at": params[4],
                            "next_performance_due_at": params[5],
                            "last_label_watermark": params[6],
                            "last_run_status": params[7],
                            "last_run_error": params[8],
                            "last_run_started_at": params[9],
                            "last_run_completed_at": params[10],
                            "backoff_until": params[11],
                            "consecutive_failures": params[12],
                        }
                    )

    def execute_atomic_params(self, sql: str, params: tuple) -> None:
        if self.fail_atomic_delete:
            raise RuntimeError("atomic deletes unsupported")
        self.executed_atomic_params.append((sql, params))

    def execute_batch(self, insert_template: str, rows: list[tuple], batch_size: int = 200) -> None:
        del batch_size
        self.batch_calls.append((insert_template, rows))

    def query(self, sql: str, cache: bool = False) -> pd.DataFrame:
        del cache
        self.queries.append(sql)
        if sql == "SHOW CATALOGS LIKE 'model_observability'":
            if self.catalog_exists:
                return pd.DataFrame([{"catalog": "model_observability"}])
            return pd.DataFrame(columns=["catalog"])
        if sql.startswith("SHOW SCHEMAS IN model_observability LIKE '"):
            schema_name = sql.split("LIKE '", 1)[1].rsplit("'", 1)[0].replace("\\", "")
            if schema_name == "control_plane" and self.schema_exists:
                return pd.DataFrame([{"databaseName": "control_plane"}])
            if schema_name == "control_plane":
                return pd.DataFrame(columns=["databaseName"])
        if sql.startswith("SHOW TABLES IN model_observability.control_plane LIKE '"):
            table_name = sql.split("LIKE '", 1)[1].rsplit("'", 1)[0].replace("\\", "")
            qualified_name = f"model_observability.control_plane.{table_name}"
            if qualified_name in self.existing_tables:
                return pd.DataFrame([{"tableName": table_name}])
            return pd.DataFrame(columns=["tableName"])
        if "COUNT(*) AS total_rows" in sql and "FROM catalog.schema.inference_logs s" in sql:
            return pd.DataFrame(
                [
                    {
                        "total_rows": 21,
                        "min_ts": "2026-01-01T00:00:00",
                        "max_ts": "2026-01-21T00:00:00",
                        "prediction_mean": 0.42,
                        "prediction_std": 0.11,
                        "label_row_count": 15,
                    }
                ]
            )
        if "GROUP BY CAST(s.`event_ts` AS DATE)" in sql:
            return pd.DataFrame(
                [
                    {"day_key": "2026-01-20", "row_count": 10},
                    {"day_key": "2026-01-21", "row_count": 11},
                ]
            )
        if "ROUND(AVG(CASE WHEN s.`amount` IS NULL" in sql:
            return pd.DataFrame([{"amount": 1.25, "segment": 0.0}])
        if "historical_drift AS" in sql:
            return pd.DataFrame(
                [
                    {
                        "model_key": self.monitor_row["model_key"],
                        "display_name": self.monitor_row["display_name"],
                        "max_psi": 0.34,
                        "feature_count": 2,
                        "latest_window_end": "2026-01-20",
                        "total_rows": 120,
                        "latest_data_date": "2026-01-20",
                        "last_refresh_at": "2026-01-20T12:00:00+00:00",
                        "open_incident_count": 1,
                    }
                ]
            )
        if "COUNT(DISTINCT" in sql:
            return pd.DataFrame([{"distinct_model_ids": self.distinct_model_ids}])
        if "duplicate_key_count" in sql:
            return pd.DataFrame([{"duplicate_key_count": self.duplicate_label_keys}])
        if "matched_rows" in sql and "unmatched_rows" in sql:
            return pd.DataFrame([{"inference_rows": 10, "matched_rows": 7, "unmatched_rows": 3}])
        if "AS label_value" in sql:
            return pd.DataFrame([{"label_value": "0"}, {"label_value": "1"}])
        if "AS sampled_value" in sql:
            return pd.DataFrame([{"sampled_value": "m1"}])
        if "FROM model_observability.control_plane.incidents" in sql and "status = 'open'" in sql:
            return pd.DataFrame(
                [
                    {
                        "model_key": self.monitor_row["model_key"],
                        "feature_name": "amount",
                        "metric_name": "psi",
                        "severity": "critical",
                        "metric_value": 0.34,
                        "window_end": "2026-01-20",
                        "observed_at": "2026-01-20T12:00:00+00:00",
                    }
                ]
            )
        return pd.DataFrame(
            [
                {
                    "event_ts": "2026-01-20T00:00:00",
                    "model_id": "m1",
                    "prediction": 0.9,
                    "entity_id": "entity-1",
                    "label": 1,
                    "amount": 10.0,
                }
            ]
        )

    def query_params(self, sql: str, params: tuple) -> pd.DataFrame:
        self.query_param_calls.append((sql, params))
        if "COUNT(*) AS total_rows" in sql and "FROM catalog.schema.inference_logs s" in sql:
            return pd.DataFrame(
                [
                    {
                        "total_rows": 21,
                        "min_ts": "2026-01-01T00:00:00",
                        "max_ts": "2026-01-21T00:00:00",
                        "prediction_mean": 0.42,
                        "prediction_std": 0.11,
                        "label_row_count": 15,
                    }
                ]
            )
        if "GROUP BY CAST(s.`event_ts` AS DATE)" in sql:
            return pd.DataFrame(
                [
                    {"day_key": "2026-01-20", "row_count": 10},
                    {"day_key": "2026-01-21", "row_count": 11},
                ]
            )
        if "ROUND(AVG(CASE WHEN s.`amount` IS NULL" in sql:
            return pd.DataFrame([{"amount": 1.25, "segment": 0.0}])
        if (
            "FROM model_observability.control_plane.refresh_runs" in sql
            and "SELECT run_id, status, generation_id, published_at, error_message" in sql
        ):
            run_id = str(params[0]) if params else ""
            row = self._tracked_refresh_runs.get(run_id)
            if row is None:
                return pd.DataFrame(
                    columns=["run_id", "status", "generation_id", "published_at", "error_message"]
                )
            return pd.DataFrame([row])
        if (
            "FROM model_observability.control_plane.refresh_runs" in sql
            and "SELECT generation_id" in sql
        ):
            if not self.latest_published_generation:
                return pd.DataFrame(columns=["generation_id"])
            return pd.DataFrame([{"generation_id": self.latest_published_generation}])
        if "FROM model_observability.control_plane.monitor_runtime_state" in sql:
            if "AS lease_active" in sql and len(params) >= 2:
                now_iso = str(params[0])
                row = self._tracked_runtime_states.get(str(params[1]))
                if row is None:
                    return pd.DataFrame(columns=["owner_run_id", "owner_revision", "lease_active"])
                cur_exp = row.get("lease_expires_at")
                is_active = 1 if (cur_exp is not None and str(cur_exp) > now_iso) else 0
                return pd.DataFrame(
                    [
                        {
                            "owner_run_id": row.get("owner_run_id"),
                            "owner_revision": row.get("owner_revision"),
                            "lease_active": is_active,
                        }
                    ]
                )
            rows = [
                self._tracked_runtime_states[str(key)]
                for key in params
                if str(key) in self._tracked_runtime_states
            ]
            return pd.DataFrame(rows)
        if "FROM model_observability.control_plane.comparison_windows" in sql:
            return pd.DataFrame(self.comparison_window_rows)
        if (
            "SELECT 1 AS found" in sql
            and "FROM model_observability.control_plane.monitor_configs" in sql
        ):
            if params and params[0] == self.monitor_row["model_key"]:
                return pd.DataFrame([{"found": 1}])
            return pd.DataFrame(columns=["found"])
        if "FROM model_observability.control_plane.incidents" in sql and "status = 'open'" in sql:
            return pd.DataFrame(
                [
                    {
                        "model_key": params[0],
                        "feature_name": "amount",
                        "metric_name": "psi",
                        "severity": "critical",
                        "status": "open",
                        "metric_value": 0.34,
                        "window_end": "2026-01-20",
                        "observed_at": "2026-01-20T12:00:00+00:00",
                    }
                ]
            )
        if (
            "FROM model_observability.control_plane.drift_metrics" in sql
            and "SELECT DISTINCT" in sql
        ):
            return pd.DataFrame(self.drift_window_rows)
        if "SELECT * FROM" in sql and "monitor_configs" in sql:
            return pd.DataFrame([self.monitor_row])
        return pd.DataFrame(
            [
                {
                    "event_ts": "2026-01-20T00:00:00",
                    "model_id": params[0] if params else "m1",
                    "prediction": 0.9,
                    "entity_id": "entity-1",
                    "label": 1,
                    "amount": 10.0,
                }
            ]
        )

    def describe_table(self, table_name: str, *, cache: bool = True) -> pd.DataFrame:
        del cache
        if table_name in self.table_schemas:
            return pd.DataFrame(self.table_schemas[table_name])
        return pd.DataFrame(
            [
                {"col_name": "event_ts", "data_type": "timestamp"},
                {"col_name": "model_id", "data_type": "string"},
                {"col_name": "prediction", "data_type": "double"},
                {"col_name": "entity_id", "data_type": "string"},
                {"col_name": "amount", "data_type": "double"},
            ]
        )

    def get_columns(self, table_name: str) -> list[str]:
        if table_name == "catalog.schema.labels":
            return ["entity_id", "label", "label_timestamp"]
        return ["event_ts", "model_id", "prediction", "entity_id", "amount"]


def _monitor_config(
    *,
    with_external_labels: bool = False,
    days: int = 7,
    max_comparison_days: int = 90,
    model_id_value: str | None = "m1",
    labels_order_col: str | None = None,
) -> MonitorConfig:
    contract = build_contract(
        columns=["event_ts", "model_id", "prediction", "entity_id", "label", "amount", "segment"],
        timestamp_col="event_ts",
        model_id_col="model_id",
        prediction_col="prediction",
        label_col="label",
        entity_id_col="entity_id",
        feature_columns=["amount", "segment"],
        categorical_columns=["segment"],
        slice_columns=["segment"],
    )
    return MonitorConfig(
        model_key="payments_risk_v1",
        display_name="Payments Risk",
        source_table="catalog.schema.inference_logs",
        contract=contract,
        baseline=build_default_baseline(days, max_comparison_days=max_comparison_days),
        problem_type="classification",
        model_id_value=model_id_value,
        labels_table="catalog.schema.labels" if with_external_labels else None,
        labels_join_col="entity_id" if with_external_labels else None,
        labels_order_col=labels_order_col if with_external_labels else None,
        mlflow=MLflowLineage(
            experiment_name="fraud_monitoring",
            experiment_id="123",
            run_id="run-123",
            registered_model_name="fraud_model_v1",
            model_version="7",
        ),
        created_by="app",
    )


def test_upsert_monitor_config_keeps_full_feature_and_categorical_metadata() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.upsert_monitor_config(_monitor_config())

    insert_sql, insert_params = warehouse.executed_params[-1]
    assert "MERGE INTO model_observability.control_plane.monitor_configs AS target" in insert_sql
    assert "ARRAY('amount', 'segment')" in insert_sql
    assert "ARRAY('segment')" in insert_sql
    assert "ARRAY('f1', 'precision', 'recall')" in insert_sql
    assert "CAST(%s AS DATE) AS baseline_start" in insert_sql
    assert "CAST(%s AS STRING) AS threshold_overrides" in insert_sql
    assert insert_params[0] == "payments_risk_v1"
    assert insert_params[1] == "Payments Risk"
    assert insert_params[12] == "rolling"
    assert insert_params[14] is None
    assert insert_params[15] is None
    assert insert_params[21] == "f1"
    assert insert_params[22] == "quantile"
    assert insert_params[23] is None
    assert insert_params[24] == "6h"
    assert insert_params[25] == "disabled"
    assert insert_params[26] is True
    assert insert_params[27] == "{}"
    assert insert_params[28] == "fraud_monitoring"
    assert insert_params[32] == "7"


def test_upsert_monitor_config_persists_threshold_overrides() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )
    config = replace(
        _monitor_config(),
        threshold_overrides={
            "psi": {"warning": 0.15, "critical": 0.35},
            "null_rate": {"warning": 2.0, "critical": 8.0},
        },
    )

    repository.upsert_monitor_config(config)

    _, insert_params = warehouse.executed_params[-1]
    assert json.loads(insert_params[27]) == {
        "psi": {"warning": 0.15, "critical": 0.35},
        "null_rate": {"warning": 2.0, "critical": 8.0},
    }


def test_list_monitor_configs_parses_threshold_overrides() -> None:
    warehouse = FakeWarehouse()
    warehouse.monitor_row["threshold_overrides"] = json.dumps(
        {
            "psi": {"warning": 0.15, "critical": 0.35},
            "null_rate": {"warning": 2.0, "critical": 8.0},
        }
    )
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    config = repository.list_monitor_configs(status="active")[0]

    assert config.threshold_overrides == {
        "psi": {"warning": 0.15, "critical": 0.35},
        "null_rate": {"warning": 2.0, "critical": 8.0},
    }


def test_upsert_monitor_config_accepts_hyphenated_feature_names() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )
    contract = build_contract(
        columns=[
            "event_ts",
            "model_id",
            "prediction",
            "entity_id",
            "label",
            "amount",
            "us-central1",
        ],
        timestamp_col="event_ts",
        model_id_col="model_id",
        prediction_col="prediction",
        label_col="label",
        entity_id_col="entity_id",
        feature_columns=["amount", "us-central1"],
        slice_columns=["us-central1"],
    )
    config = replace(_monitor_config(), contract=contract)

    repository.upsert_monitor_config(config)

    insert_sql, _ = warehouse.executed_params[-1]
    assert "ARRAY('amount', 'us-central1')" in insert_sql
    assert "ARRAY('us-central1')" in insert_sql


def test_load_monitor_frame_uses_external_labels_join_and_model_filter() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    frame = repository.load_monitor_frame(
        _monitor_config(with_external_labels=True, labels_order_col="label_timestamp")
    )

    assert not frame.empty
    data_query, params = warehouse.query_param_calls[-1]
    assert "LEFT JOIN" in data_query
    assert "ROW_NUMBER() OVER" in data_query
    assert "s.`model_id` = %s" in data_query
    assert "l.`label` AS `label`" in data_query
    assert params == ("m1",)


def test_load_monitor_frame_keeps_source_label_when_no_external_labels_table() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    frame = repository.load_monitor_frame(_monitor_config(with_external_labels=False))

    assert not frame.empty
    assert "label" in frame.columns
    data_query, params = warehouse.query_param_calls[-1]
    assert "LEFT JOIN" not in data_query
    assert "s.`label` AS `label`" in data_query
    assert params == ("m1",)


def test_load_monitor_frame_sampling_caps_rows_per_day_and_total_rows() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    frame = repository.load_monitor_frame(
        _monitor_config(with_external_labels=False),
        start_date="2026-01-01",
        end_date="2026-01-21",
        feature_columns=("amount",),
        sample_rows_per_day=100,
        max_total_rows=500,
    )

    assert not frame.empty
    data_query, params = warehouse.query_param_calls[-1]
    assert "ROW_NUMBER() OVER" in data_query
    assert "model_landscape_sample_rank" in data_query
    assert "<= 100" in data_query
    assert "LIMIT 500" in data_query
    assert "CAST(%s AS DATE)" in data_query
    assert params == ("m1", "2026-01-01", "2026-01-21")


def test_get_daily_quality_profile_rows_limits_to_recent_dates() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.get_daily_quality_profile_rows("payments_risk_v1")

    data_query, params = warehouse.query_param_calls[-1]
    assert "recent_dates" in data_query
    assert "LIMIT 400" in data_query
    assert params == ("payments_risk_v1", "published-1")


def test_get_daily_label_metric_rows_limits_to_recent_dates() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.get_daily_label_metric_rows("payments_risk_v1")

    data_query, params = warehouse.query_param_calls[-1]
    assert "recent_dates" in data_query
    assert "LIMIT 400" in data_query
    assert params == ("payments_risk_v1", "published-1")


def test_load_monitor_frame_uses_shared_labels_join_when_entity_id_is_absent() -> None:
    class _SharedJoinWarehouse(FakeWarehouse):
        def describe_table(self, table_name: str) -> pd.DataFrame:
            del table_name
            return pd.DataFrame(
                [
                    {"col_name": "event_ts", "data_type": "timestamp"},
                    {"col_name": "model_id", "data_type": "string"},
                    {"col_name": "prediction", "data_type": "double"},
                    {"col_name": "transaction_id", "data_type": "string"},
                    {"col_name": "amount", "data_type": "double"},
                ]
            )

        def get_columns(self, table_name: str) -> list[str]:
            if table_name == "catalog.schema.labels":
                return ["transaction_id", "label", "label_timestamp"]
            return ["event_ts", "model_id", "prediction", "transaction_id", "amount"]

    warehouse = _SharedJoinWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )
    contract = build_contract(
        columns=["event_ts", "model_id", "prediction", "transaction_id", "label", "amount"],
        timestamp_col="event_ts",
        model_id_col="model_id",
        prediction_col="prediction",
        label_col="label",
        entity_id_col=None,
        feature_columns=["amount"],
    )
    config = MonitorConfig(
        model_key="payments_risk_v1",
        display_name="Payments Risk",
        source_table="catalog.schema.inference_logs",
        contract=contract,
        baseline=build_default_baseline(),
        problem_type="classification",
        model_id_value="m1",
        labels_table="catalog.schema.labels",
        labels_join_col="transaction_id",
        labels_order_col="label_timestamp",
    )

    frame = repository.load_monitor_frame(config)

    assert not frame.empty
    data_query, params = warehouse.query_param_calls[-1]
    assert "ON s.`transaction_id` = l.`transaction_id`" in data_query
    assert params == ("m1",)


def test_load_monitor_frame_sampling_keeps_external_label_join_column() -> None:
    class _SharedJoinWarehouse(FakeWarehouse):
        def get_columns(self, table_name: str) -> list[str]:
            if table_name == "catalog.schema.labels":
                return ["transaction_id", "label", "label_timestamp"]
            return ["event_ts", "model_id", "prediction", "transaction_id", "amount"]

    warehouse = _SharedJoinWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )
    contract = build_contract(
        columns=["event_ts", "model_id", "prediction", "transaction_id", "label", "amount"],
        timestamp_col="event_ts",
        model_id_col="model_id",
        prediction_col="prediction",
        label_col="label",
        entity_id_col=None,
        feature_columns=["amount"],
    )
    config = MonitorConfig(
        model_key="payments_risk_v1",
        display_name="Payments Risk",
        source_table="catalog.schema.inference_logs",
        contract=contract,
        baseline=build_default_baseline(),
        problem_type="classification",
        model_id_value="m1",
        labels_table="catalog.schema.labels",
        labels_join_col="transaction_id",
        labels_order_col="label_timestamp",
    )

    frame = repository.load_monitor_frame(
        config,
        feature_columns=("amount",),
        sample_rows_per_day=50,
        max_total_rows=200,
    )

    assert not frame.empty
    data_query, params = warehouse.query_param_calls[-1]
    assert "ROW_NUMBER() OVER" in data_query
    assert "SELECT `event_ts`, `prediction`, `model_id`, `amount`, `transaction_id`" in data_query
    assert "ON s.`transaction_id` = l.`transaction_id`" in data_query
    assert params == ("m1",)


def test_scan_source_table_returns_schema_and_preview() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    columns, preview, schema = repository.scan_source_table("catalog.schema.inference_logs")

    assert columns == ["event_ts", "model_id", "prediction", "entity_id", "amount"]
    assert not preview.empty
    assert schema[["col_name", "data_type"]].to_dict("records")[0] == {
        "col_name": "event_ts",
        "data_type": "timestamp",
    }


def test_list_monitor_configs_round_trips_mlflow_lineage() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    config = repository.list_monitor_configs()[0]

    assert config.mlflow.experiment_name is None
    repository.upsert_monitor_config(_monitor_config())
    config = repository.list_monitor_configs()[0]
    assert config.mlflow.experiment_name == "fraud_monitoring"
    assert config.mlflow.experiment_id == "123"
    assert config.mlflow.run_id == "run-123"
    assert config.mlflow.registered_model_name == "fraud_model_v1"
    assert config.mlflow.model_version == "7"


def test_list_monitor_configs_round_trips_fixed_baseline_dates() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.upsert_monitor_config(
        replace(
            _monitor_config(),
            baseline=build_fixed_baseline("2026-01-01", "2026-01-07"),
        )
    )

    config = repository.list_monitor_configs()[0]

    assert config.baseline.kind == "fixed"
    assert config.baseline.n_days == 7
    assert config.baseline.baseline_start == "2026-01-01"
    assert config.baseline.baseline_end == "2026-01-07"


def test_list_monitor_configs_recovers_when_filtered_status_query_returns_empty(caplog) -> None:
    class _FallbackWarehouse(FakeWarehouse):
        def query(self, sql: str, cache: bool = False) -> pd.DataFrame:
            if (
                "SELECT * FROM model_observability.control_plane.monitor_configs ORDER BY updated_at DESC"
                in sql
            ):
                return pd.DataFrame([self.monitor_row])
            return super().query(sql, cache=cache)

        def query_params(self, sql: str, params: tuple) -> pd.DataFrame:
            if (
                "SELECT * FROM model_observability.control_plane.monitor_configs WHERE status = %s"
                in sql
            ):
                return pd.DataFrame()
            return super().query_params(sql, params)

    warehouse = _FallbackWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    with caplog.at_level("WARNING"):
        configs = repository.list_monitor_configs(status="active")

    assert [config.model_key for config in configs] == ["payments_risk_v1"]
    assert any(
        "recovered 1 configs via unfiltered fallback" in message for message in caplog.messages
    )


def test_validate_monitor_source_requires_model_id_value_for_shared_tables() -> None:
    warehouse = FakeWarehouse()
    warehouse.distinct_model_ids = 3
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    try:
        repository.validate_monitor_source(_monitor_config(model_id_value=None))
    except ValueError as error:
        assert "Monitored Model ID Value" in str(error)
    else:
        raise AssertionError("expected validation failure")


def test_validate_monitor_source_allows_table_scoped_monitor_without_model_id_column() -> None:
    class _TableScopedWarehouse(FakeWarehouse):
        def describe_table(self, table_name: str) -> pd.DataFrame:
            del table_name
            return pd.DataFrame(
                [
                    {"col_name": "event_ts", "data_type": "timestamp"},
                    {"col_name": "prediction", "data_type": "double"},
                    {"col_name": "label", "data_type": "int"},
                    {"col_name": "amount", "data_type": "double"},
                ]
            )

        def get_columns(self, table_name: str) -> list[str]:
            del table_name
            return ["event_ts", "prediction", "label", "amount"]

    warehouse = _TableScopedWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )
    contract = build_contract(
        columns=["event_ts", "prediction", "label", "amount"],
        timestamp_col="event_ts",
        model_id_col=None,
        prediction_col="prediction",
        label_col="label",
        feature_columns=["amount"],
    )
    config = MonitorConfig(
        model_key="payments_risk_v1",
        display_name="Payments Risk",
        source_table="catalog.schema.inference_logs",
        contract=contract,
        baseline=build_default_baseline(),
        problem_type="classification",
        model_id_value=None,
    )

    repository.validate_monitor_source(config)

    assert not any("COUNT(DISTINCT" in sql for sql in warehouse.queries)


def test_validate_monitor_source_requires_label_order_column_when_join_keys_repeat() -> None:
    warehouse = FakeWarehouse()
    warehouse.duplicate_label_keys = 2
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    try:
        repository.validate_monitor_source(
            _monitor_config(with_external_labels=True, labels_order_col=None)
        )
    except ValueError as error:
        assert "External Labels Order Column" in str(error)
    else:
        raise AssertionError("expected validation failure")


def test_validate_monitor_source_allows_shared_labels_join_without_entity_id_column() -> None:
    class _SharedJoinWarehouse(FakeWarehouse):
        def get_columns(self, table_name: str) -> list[str]:
            if table_name == "catalog.schema.labels":
                return ["transaction_id", "label"]
            return ["event_ts", "model_id", "prediction", "transaction_id", "amount"]

    warehouse = _SharedJoinWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )
    contract = build_contract(
        columns=["event_ts", "model_id", "prediction", "transaction_id", "label", "amount"],
        timestamp_col="event_ts",
        model_id_col="model_id",
        prediction_col="prediction",
        label_col="label",
        entity_id_col=None,
        feature_columns=["amount"],
    )
    config = MonitorConfig(
        model_key="payments_risk_v1",
        display_name="Payments Risk",
        source_table="catalog.schema.inference_logs",
        contract=contract,
        baseline=build_default_baseline(),
        problem_type="classification",
        model_id_value="m1",
        labels_table="catalog.schema.labels",
        labels_join_col="transaction_id",
    )

    repository.validate_monitor_source(config)


def test_profile_labels_mapping_reports_match_counts_and_binary_values() -> None:
    warehouse = FakeWarehouse()
    warehouse.duplicate_label_keys = 2
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    result = repository.profile_labels_mapping(
        source_table="catalog.schema.inference_logs",
        source_join_col="entity_id",
        labels_table="catalog.schema.labels",
        labels_join_col="entity_id",
        label_col="label",
        labels_order_col="label_timestamp",
    )

    assert result["matched_rows"] == 7
    assert result["unmatched_rows"] == 3
    assert result["duplicate_join_keys"] == 2
    assert result["distinct_label_values"] == ("0", "1")
    assert result["binary_compatible"] is True


def test_get_source_profile_uses_sql_aggregates_instead_of_loading_rows() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    profile = repository.get_source_profile(
        _monitor_config(),
        start_date="2026-01-01",
        end_date="2026-01-21",
    )

    assert profile == {
        "total_rows": 21,
        "min_date": "2026-01-01",
        "max_date": "2026-01-21",
        "prediction_mean": 0.42,
        "prediction_std": 0.11,
        "daily_volume": {"2026-01-20": 10, "2026-01-21": 11},
        "null_rates": {"amount": 1.25, "segment": 0.0},
        "label_row_count": 15,
    }
    assert any("COUNT(*) AS total_rows" in sql for sql, _ in warehouse.query_param_calls)
    assert any(
        "GROUP BY CAST(s.`event_ts` AS DATE)" in sql for sql, _ in warehouse.query_param_calls
    )
    assert any(
        "ROUND(AVG(CASE WHEN s.`amount` IS NULL" in sql for sql, _ in warehouse.query_param_calls
    )


def test_get_source_profile_counts_external_labels_with_latest_label_join() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    profile = repository.get_source_profile(
        _monitor_config(with_external_labels=True, labels_order_col="label_timestamp"),
        start_date="2026-01-01",
        end_date="2026-01-21",
    )

    summary_sql = next(
        sql
        for sql, _ in warehouse.query_param_calls
        if "COUNT(*) AS total_rows" in sql and "FROM catalog.schema.inference_logs s" in sql
    )
    assert profile["label_row_count"] == 15
    assert "LEFT JOIN" in summary_sql
    assert "ROW_NUMBER() OVER" in summary_sql
    assert "ORDER BY `label_timestamp` DESC" in summary_sql
    assert (
        "SUM(CASE WHEN l.`label` IS NOT NULL THEN 1 ELSE 0 END) AS label_row_count" in summary_sql
    )


def test_ensure_control_plane_ignores_field_already_exists_during_migration() -> None:
    warehouse = FakeWarehouse()
    warehouse.alter_field_already_exists = True
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.ensure_control_plane()

    assert any("CREATE SCHEMA IF NOT EXISTS" in sql for sql in warehouse.executed)
    assert any("CREATE TABLE IF NOT EXISTS" in sql for sql in warehouse.executed)


def test_ensure_table_columns_skips_alter_when_column_already_exists() -> None:
    warehouse = FakeWarehouse()
    table_name = "model_observability.control_plane.refresh_runs"
    warehouse.table_schemas[table_name] = [
        {"col_name": "run_id", "data_type": "STRING"},
        {"col_name": "scope", "data_type": "STRING"},
        {"col_name": "generation_id", "data_type": "STRING"},
    ]
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository._ensure_table_columns(table_name, {"scope": "STRING", "generation_id": "STRING"})

    assert not any(
        "ALTER TABLE model_observability.control_plane.refresh_runs" in sql
        for sql in warehouse.executed
    )


def test_ensure_table_columns_is_idempotent_across_repeated_runs() -> None:
    warehouse = FakeWarehouse()
    table_name = "model_observability.control_plane.refresh_runs"
    warehouse.table_schemas[table_name] = [
        {"col_name": "run_id", "data_type": "STRING"},
    ]
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository._ensure_table_columns(table_name, {"scope": "STRING"})
    repository._ensure_table_columns(table_name, {"scope": "STRING"})

    alters = [
        sql
        for sql in warehouse.executed
        if "ALTER TABLE model_observability.control_plane.refresh_runs" in sql
    ]
    assert len(alters) == 1


def test_ensure_control_plane_skips_create_when_schema_and_tables_already_exist() -> None:
    warehouse = FakeWarehouse()
    warehouse.schema_exists = True
    warehouse.existing_tables = {
        "model_observability.control_plane.monitor_configs",
        "model_observability.control_plane.drift_metrics",
        "model_observability.control_plane.quality_metrics",
        "model_observability.control_plane.quality_history",
        "model_observability.control_plane.daily_quality_profiles",
        "model_observability.control_plane.daily_class_quality_profiles",
        "model_observability.control_plane.daily_feature_profiles",
        "model_observability.control_plane.daily_class_feature_profiles",
        "model_observability.control_plane.performance_metrics",
        "model_observability.control_plane.daily_performance_profiles",
        "model_observability.control_plane.daily_label_metrics",
        "model_observability.control_plane.performance_bin_specs",
        "model_observability.control_plane.incidents",
        "model_observability.control_plane.incident_history",
        "model_observability.control_plane.incident_actions",
        "model_observability.control_plane.refresh_runs",
        "model_observability.control_plane.comparison_windows",
        "model_observability.control_plane.monitor_runtime_state",
    }
    warehouse.fail_create_schema = True
    warehouse.fail_create_table = True
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.ensure_control_plane()

    assert not any("CREATE SCHEMA IF NOT EXISTS" in sql for sql in warehouse.executed)
    assert not any("CREATE TABLE IF NOT EXISTS" in sql for sql in warehouse.executed)
    assert any(
        "ALTER TABLE model_observability.control_plane.refresh_runs" in sql
        and "scope" in sql.lower()
        for sql in warehouse.executed
    )


def test_ensure_control_plane_adds_refresh_run_migration_columns() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.ensure_control_plane()

    assert any(
        "ALTER TABLE model_observability.control_plane.refresh_runs" in sql
        and "scope" in sql.lower()
        for sql in warehouse.executed
    )


def test_ensure_control_plane_backfills_legacy_published_refresh_run_metadata() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.ensure_control_plane()

    assert any(
        "UPDATE model_observability.control_plane.refresh_runs" in sql
        and "generation_id = CASE" in sql
        and "published_at = CASE" in sql
        and "status = 'completed'" in sql
        for sql in warehouse.executed
    )


def test_ensure_control_plane_adds_daily_performance_profile_migration_columns() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.ensure_control_plane()

    assert any(
        "ALTER TABLE model_observability.control_plane.daily_performance_profiles" in sql
        and "volume_pct" in sql.lower()
        for sql in warehouse.executed
    )


def test_ensure_control_plane_adds_window_id_to_drift_and_performance_metrics() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.ensure_control_plane()

    assert any(
        "ALTER TABLE model_observability.control_plane.drift_metrics" in sql
        and "window_id" in sql.lower()
        for sql in warehouse.executed
    )
    assert any(
        "ALTER TABLE model_observability.control_plane.performance_metrics" in sql
        and "window_id" in sql.lower()
        for sql in warehouse.executed
    )


def test_ensure_control_plane_adds_source_run_id_to_daily_and_window_tables() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.ensure_control_plane()

    expected_tables = (
        "daily_quality_profiles",
        "daily_class_quality_profiles",
        "daily_feature_profiles",
        "daily_class_feature_profiles",
        "daily_performance_profiles",
        "daily_label_metrics",
        "comparison_windows",
    )
    for table_name in expected_tables:
        assert any(
            f"ALTER TABLE model_observability.control_plane.{table_name}" in sql
            and "source_run_id" in sql.lower()
            for sql in warehouse.executed
        )


def test_get_existing_window_keys_falls_back_to_drift_metrics_when_comparison_windows_are_empty() -> (
    None
):
    warehouse = FakeWarehouse()
    warehouse.drift_window_rows = [
        {
            "baseline_start": "2026-01-01",
            "baseline_end": "2026-01-07",
            "window_start": "2026-01-08",
            "window_end": "2026-01-14",
        }
    ]
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    keys = repository.get_existing_window_keys("payments_risk_v1")

    assert keys == {("2026-01-01", "2026-01-07", "2026-01-08", "2026-01-14")}


def test_get_current_incident_state_reads_open_incidents_for_model() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    state = repository.get_current_incident_state("payments_risk_v1")

    assert state[("payments_risk_v1", "amount", "psi")]["severity"] == "critical"
    assert state[("payments_risk_v1", "amount", "psi")]["status"] == "open"


def test_append_refresh_result_replaces_window_scoped_incident_history_rows() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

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
                    "event_type": "opened",
                    "severity": "warning",
                    "status": "open",
                    "metric_value": 0.12,
                    "window_id": "window-1",
                    "window_start": "2026-01-08",
                    "window_end": "2026-01-14",
                    "baseline_start": "2026-01-01",
                    "baseline_end": "2026-01-07",
                    "observed_at": "2026-01-14T00:00:00+00:00",
                }
            ],
            quality_history_rows=[],
            window_rows=[],
        ),
        source_run_id="run-1",
    )

    assert any(
        "DELETE FROM model_observability.control_plane.incident_history" in sql
        for sql, _ in warehouse.executed_params
    )
    assert any(
        "INSERT INTO model_observability.control_plane.incident_history" in sql
        for sql, _ in warehouse.batch_calls
    )


def test_append_refresh_result_clears_open_incidents_on_recovery_history() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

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
                    "window_start": "2026-01-08",
                    "window_end": "2026-01-14",
                    "baseline_start": "2026-01-01",
                    "baseline_end": "2026-01-07",
                    "observed_at": "2026-01-14T00:00:00+00:00",
                }
            ],
            quality_history_rows=[],
            window_rows=[],
        ),
        source_run_id="run-1",
    )

    assert any(
        "DELETE FROM model_observability.control_plane.incidents" in sql
        for sql, _ in warehouse.executed_params
    )


def test_append_refresh_result_replaces_daily_profile_rows_by_profile_date() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.append_refresh_result(
        "payments_risk_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            incident_history_rows=[],
            quality_history_rows=[],
            window_rows=[],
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
            daily_class_quality_profile_rows=[
                {
                    "model_key": "payments_risk_v1",
                    "profile_date": "2026-01-20",
                    "class_basis": "actual",
                    "class_value": "positive",
                    "row_count": 70,
                    "prediction_mean": 0.63,
                    "prediction_std": 0.07,
                    "null_rates": '{"amount": 0.0}',
                    "label_row_count": 70,
                    "computed_at": "2026-01-20T00:00:00+00:00",
                }
            ],
            daily_feature_profile_rows=[
                {
                    "model_key": "payments_risk_v1",
                    "profile_date": "2026-01-20",
                    "feature_name": "amount",
                    "feature_kind": "numeric",
                    "row_count": 100,
                    "non_null_count": 100,
                    "null_pct": 0.0,
                    "mean": 12.0,
                    "std": 1.2,
                    "min_value": 10.0,
                    "max_value": 14.0,
                    "distribution_json": '{"edges":[10.0,14.0],"counts":[100]}',
                    "computed_at": "2026-01-20T00:00:00+00:00",
                }
            ],
            daily_class_feature_profile_rows=[
                {
                    "model_key": "payments_risk_v1",
                    "profile_date": "2026-01-20",
                    "class_basis": "actual",
                    "class_value": "positive",
                    "feature_name": "amount",
                    "feature_kind": "numeric",
                    "row_count": 70,
                    "non_null_count": 70,
                    "null_pct": 0.0,
                    "mean": 15.0,
                    "std": 1.0,
                    "min_value": 13.0,
                    "max_value": 17.0,
                    "distribution_json": '{"sample_values":[13.0,15.0,17.0]}',
                    "computed_at": "2026-01-20T00:00:00+00:00",
                }
            ],
            daily_performance_profile_rows=[
                {
                    "model_key": "payments_risk_v1",
                    "profile_date": "2026-01-20",
                    "feature_name": "amount",
                    "bin_label": "[0, 100)",
                    "metric_name": "f1",
                    "metric_value": 0.84,
                    "row_count": 60,
                    "volume_pct": 60.0,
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
        ),
        source_run_id="run-2",
    )

    assert any(
        "DELETE FROM model_observability.control_plane.daily_quality_profiles" in sql
        for sql, _ in warehouse.executed_params
    )
    assert any(
        "DELETE FROM model_observability.control_plane.daily_class_quality_profiles" in sql
        for sql, _ in warehouse.executed_params
    )
    assert any(
        "DELETE FROM model_observability.control_plane.daily_feature_profiles" in sql
        for sql, _ in warehouse.executed_params
    )
    assert any(
        "DELETE FROM model_observability.control_plane.daily_class_feature_profiles" in sql
        for sql, _ in warehouse.executed_params
    )
    assert any(
        "DELETE FROM model_observability.control_plane.daily_performance_profiles" in sql
        for sql, _ in warehouse.executed_params
    )
    assert any(
        "DELETE FROM model_observability.control_plane.daily_label_metrics" in sql
        for sql, _ in warehouse.executed_params
    )
    assert any(
        "INSERT INTO model_observability.control_plane.daily_quality_profiles" in sql
        for sql, _ in warehouse.batch_calls
    )
    assert any(
        "INSERT INTO model_observability.control_plane.daily_class_quality_profiles" in sql
        for sql, _ in warehouse.batch_calls
    )
    assert any(
        "INSERT INTO model_observability.control_plane.daily_feature_profiles" in sql
        for sql, _ in warehouse.batch_calls
    )
    assert any(
        "INSERT INTO model_observability.control_plane.daily_class_feature_profiles" in sql
        for sql, _ in warehouse.batch_calls
    )
    assert any(
        "INSERT INTO model_observability.control_plane.daily_performance_profiles" in sql
        for sql, _ in warehouse.batch_calls
    )
    assert any(
        "INSERT INTO model_observability.control_plane.daily_label_metrics" in sql
        for sql, _ in warehouse.batch_calls
    )
    performance_insert_rows = next(
        rows
        for sql, rows in warehouse.batch_calls
        if "INSERT INTO model_observability.control_plane.daily_performance_profiles" in sql
    )
    assert performance_insert_rows[0][7] == 60.0
    label_metric_insert_rows = next(
        rows
        for sql, rows in warehouse.batch_calls
        if "INSERT INTO model_observability.control_plane.daily_label_metrics" in sql
    )
    assert label_metric_insert_rows[0][10] == 0.7778


def test_append_refresh_result_rebuilds_quality_summary_from_persisted_daily_profiles() -> None:
    class _QualitySummaryWarehouse(FakeWarehouse):
        def query_params(self, sql: str, params: tuple) -> pd.DataFrame:
            if "FROM model_observability.control_plane.daily_quality_profiles" in sql:
                return pd.DataFrame(
                    [
                        {
                            "model_key": params[0],
                            "profile_date": "2026-01-19",
                            "row_count": 100,
                            "prediction_mean": 0.2,
                            "prediction_std": 0.1,
                            "null_rates": '{"amount": 0.0}',
                            "label_row_count": 90,
                            "computed_at": "2026-01-19T00:00:00+00:00",
                        },
                        {
                            "model_key": params[0],
                            "profile_date": "2026-01-20",
                            "row_count": 50,
                            "prediction_mean": 0.6,
                            "prediction_std": 0.2,
                            "null_rates": '{"amount": 20.0}',
                            "label_row_count": 40,
                            "computed_at": "2026-01-20T00:00:00+00:00",
                        },
                    ]
                )
            return super().query_params(sql, params)

    warehouse = _QualitySummaryWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.append_refresh_result(
        "payments_risk_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            incident_history_rows=[],
            quality_history_rows=[],
            window_rows=[],
            daily_quality_profile_rows=[
                {
                    "model_key": "payments_risk_v1",
                    "profile_date": "2026-01-20",
                    "row_count": 50,
                    "prediction_mean": 0.6,
                    "prediction_std": 0.2,
                    "null_rates": '{"amount": 20.0}',
                    "label_row_count": 40,
                    "computed_at": "2026-01-20T00:00:00+00:00",
                }
            ],
        ),
        source_run_id="run-quality",
    )

    quality_insert_rows = next(
        rows
        for sql, rows in warehouse.batch_calls
        if "INSERT INTO model_observability.control_plane.quality_metrics" in sql
    )
    payload = quality_insert_rows[0]
    assert payload[1] == 150
    assert payload[2] == "2026-01-19"
    assert payload[3] == "2026-01-20"
    assert round(float(payload[4]), 4) == 0.3333
    assert json.loads(payload[6]) == {"2026-01-19": 100, "2026-01-20": 50}
    assert json.loads(payload[7]) == {"amount": 6.67}


def test_append_refresh_result_persists_window_id_for_drift_and_performance_metrics() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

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
                    "window_start": "2026-01-08",
                    "window_end": "2026-01-14",
                    "baseline_start": "2026-01-01",
                    "baseline_end": "2026-01-07",
                    "ref_mean": 10.0,
                    "cur_mean": 12.0,
                    "ref_std": 1.0,
                    "cur_std": 1.2,
                    "ref_null_pct": 0.0,
                    "cur_null_pct": 0.0,
                    "ref_count": 100,
                    "cur_count": 100,
                    "computed_at": "2026-01-14T00:00:00+00:00",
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
                    "window_start": "2026-01-08",
                    "window_end": "2026-01-14",
                    "computed_at": "2026-01-14T00:00:00+00:00",
                }
            ],
            incident_rows=[],
            incident_history_rows=[],
            quality_history_rows=[],
            window_rows=[],
        ),
        source_run_id="run-window-id",
    )

    drift_insert_rows = next(
        rows
        for sql, rows in warehouse.batch_calls
        if "INSERT INTO model_observability.control_plane.drift_metrics" in sql
    )
    performance_insert_rows = next(
        rows
        for sql, rows in warehouse.batch_calls
        if "INSERT INTO model_observability.control_plane.performance_metrics" in sql
    )
    assert drift_insert_rows[0][1] == "window-1"
    assert performance_insert_rows[0][1] == "window-1"


def test_replace_performance_bin_specs_persists_canonical_edges() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.replace_performance_bin_specs("payments_risk_v1", {"amount": (0.0, 1.5, 3.0)})

    assert any(
        "DELETE FROM model_observability.control_plane.performance_bin_specs" in sql
        for sql, _ in warehouse.executed_params
    )
    insert_rows = next(
        rows
        for sql, rows in warehouse.batch_calls
        if "INSERT INTO model_observability.control_plane.performance_bin_specs" in sql
    )
    assert json.loads(insert_rows[0][2]) == [0.0, 1.5, 3.0]


def test_get_performance_bin_specs_parses_persisted_edges() -> None:
    class _BinSpecWarehouse(FakeWarehouse):
        def query_params(self, sql: str, params: tuple) -> pd.DataFrame:
            if "FROM model_observability.control_plane.performance_bin_specs" in sql:
                return pd.DataFrame(
                    [
                        {
                            "feature_name": "amount",
                            "edges_json": "[0.0, 1.5, 3.0]",
                        }
                    ]
                )
            return super().query_params(sql, params)

    warehouse = _BinSpecWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    assert repository.get_performance_bin_specs("payments_risk_v1") == {"amount": (0.0, 1.5, 3.0)}


def test_update_refresh_run_metadata_updates_range_and_row_counts() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.update_refresh_run_metadata(
        "run-1",
        data_min_date="2026-01-01",
        data_max_date="2026-01-21",
        range_start="2026-01-15",
        range_end="2026-01-21",
        rows_scanned=123,
        label_rows_scanned=45,
    )

    sql, params = warehouse.executed_params[-1]
    assert "UPDATE model_observability.control_plane.refresh_runs" in sql
    assert params == ("2026-01-01", "2026-01-21", "2026-01-15", "2026-01-21", 123, 45, "run-1")


def test_complete_refresh_run_can_publish_generation_metadata() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )
    repository.start_refresh_run(
        model_key="payments_risk_v1",
        requested_mode="auto",
        run_kind="backfill",
        scope="bootstrap",
        run_id="run-1",
    )

    confirmed = repository.complete_refresh_run(
        "run-1",
        status="completed",
        window_count=2,
        drift_row_count=10,
        quality_row_count=3,
        performance_row_count=4,
        incident_row_count=1,
        generation_id="generation-1",
        publish=True,
    )

    assert confirmed is True
    sql, params = warehouse.executed_params[-1]
    assert "generation_id = %s" in sql
    assert "published_at = CAST(%s AS TIMESTAMP)" in sql
    assert params[-3] == "generation-1"
    assert params[-2]
    assert params[-1] == "run-1"


def test_replace_all_refresh_results_stages_generation_without_deleting_existing_rows() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.replace_all_refresh_results(
        "payments_risk_v1",
        RefreshResult(
            drift_rows=[
                {
                    "model_key": "payments_risk_v1",
                    "window_id": "window-1",
                    "feature_name": "amount",
                    "metric_name": "psi",
                    "metric_value": 0.12,
                    "window_start": "2026-01-08",
                    "window_end": "2026-01-14",
                    "baseline_start": "2026-01-01",
                    "baseline_end": "2026-01-07",
                    "ref_mean": 1.0,
                    "cur_mean": 1.1,
                    "ref_std": 0.1,
                    "cur_std": 0.2,
                    "ref_null_pct": 0.0,
                    "cur_null_pct": 0.0,
                    "ref_count": 100,
                    "cur_count": 100,
                    "computed_at": "2026-01-14T00:00:00+00:00",
                }
            ],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            incident_history_rows=[],
            quality_history_rows=[],
            window_rows=[],
            daily_quality_profile_rows=[],
            daily_label_metric_rows=[
                {
                    "model_key": "payments_risk_v1",
                    "profile_date": "2026-01-14",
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
                    "computed_at": "2026-01-14T00:00:00+00:00",
                }
            ],
            performance_bin_specs={},
        ),
        source_run_id="generation-1",
    )

    assert not any(
        "DELETE FROM model_observability.control_plane.drift_metrics" in sql
        for sql, _ in warehouse.executed_params
    )
    drift_insert_rows = next(
        rows
        for sql, rows in warehouse.batch_calls
        if "INSERT INTO model_observability.control_plane.drift_metrics" in sql
    )
    assert drift_insert_rows[0][-1] == "generation-1"
    label_metric_insert_rows = next(
        rows
        for sql, rows in warehouse.batch_calls
        if "INSERT INTO model_observability.control_plane.daily_label_metrics" in sql
    )
    assert label_metric_insert_rows[0][-1] == "generation-1"


def test_ensure_control_plane_queues_performance_repair_when_daily_label_metrics_are_missing() -> (
    None
):
    class _BackfillWarehouse(FakeWarehouse):
        def query_params(self, sql: str, params: tuple) -> pd.DataFrame:
            if "has_performance_rows" in sql and "has_daily_label_rows" in sql:
                return pd.DataFrame([{"has_performance_rows": 1, "has_daily_label_rows": 0}])
            if "FROM model_observability.control_plane.monitor_runtime_state" in sql:
                return pd.DataFrame(columns=["model_key"])
            return super().query_params(sql, params)

    warehouse = _BackfillWarehouse()
    warehouse.monitor_row["performance_cadence_preset"] = "daily_7d_repair"
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.ensure_control_plane()

    runtime_inserts = [
        params
        for sql, params in warehouse.executed_params
        if "MERGE INTO model_observability.control_plane.monitor_runtime_state" in sql
    ]
    assert runtime_inserts
    latest = runtime_inserts[-1]
    assert latest[0] == "payments_risk_v1"
    assert latest[1] == "completed"
    assert latest[3] is None
    assert latest[5]
    assert latest[6] == ""
    assert "daily labeled facts" in latest[8]


def test_get_label_watermark_uses_label_signature_for_in_source_labels() -> None:
    class _LabelWatermarkWarehouse(FakeWarehouse):
        def get_columns(self, table_name: str) -> list[str]:
            del table_name
            return ["event_ts", "model_id", "prediction", "entity_id", "label", "amount"]

        def query_params(self, sql: str, params: tuple) -> pd.DataFrame:
            if "COUNT(*) AS label_count" in sql:
                return pd.DataFrame([{"watermark": "2026-01-21T00:00:00", "label_count": 5}])
            return super().query_params(sql, params)

    warehouse = _LabelWatermarkWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    watermark = repository.get_label_watermark(
        _monitor_config(with_external_labels=False),
        start_date="2026-01-15",
        end_date="2026-01-21",
    )

    assert watermark == "2026-01-21T00:00:00|5"


def test_archive_monitor_marks_monitor_inactive_without_purging_history() -> None:
    warehouse = FakeWarehouse()
    read_model = FakeReadModel()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
        read_model=read_model,
    )

    repository.archive_monitor("payments_risk_v1")

    assert any(
        "UPDATE model_observability.control_plane.monitor_configs" in sql
        and "status = 'inactive'" in sql
        for sql, _ in warehouse.executed_params
    )
    assert len(read_model.synced) == 1


def test_delete_monitor_purges_all_monitor_scoped_tables() -> None:
    warehouse = FakeWarehouse()
    read_model = FakeReadModel()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
        read_model=read_model,
    )

    repository.delete_monitor("payments_risk_v1")

    assert len(warehouse.executed_atomic_params) == 1
    atomic_sql, atomic_params = warehouse.executed_atomic_params[0]
    deleted_tables = {
        statement.split("DELETE FROM ", 1)[1].split(" WHERE", 1)[0]
        for statement in atomic_sql.splitlines()
        if statement.strip()
    }
    assert {
        "model_observability.control_plane.monitor_runtime_state",
        "model_observability.control_plane.refresh_runs",
        "model_observability.control_plane.comparison_windows",
        "model_observability.control_plane.drift_metrics",
        "model_observability.control_plane.quality_metrics",
        "model_observability.control_plane.quality_history",
        "model_observability.control_plane.daily_quality_profiles",
        "model_observability.control_plane.daily_feature_profiles",
        "model_observability.control_plane.performance_metrics",
        "model_observability.control_plane.daily_performance_profiles",
        "model_observability.control_plane.performance_bin_specs",
        "model_observability.control_plane.incidents",
        "model_observability.control_plane.incident_history",
        "model_observability.control_plane.monitor_configs",
    }.issubset(deleted_tables)
    assert atomic_params == ("payments_risk_v1",) * len(deleted_tables)
    assert len(read_model.synced) == 1


def test_archive_restore_and_delete_raise_key_error_for_unknown_monitor() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )

    with pytest.raises(KeyError):
        repository.archive_monitor("missing_model")
    with pytest.raises(KeyError):
        repository.restore_monitor("missing_model")
    with pytest.raises(KeyError):
        repository.delete_monitor("missing_model")


def test_delete_monitor_fails_closed_when_atomic_delete_is_unavailable() -> None:
    warehouse = FakeWarehouse()
    warehouse.fail_atomic_delete = True
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )

    with pytest.raises(RuntimeError, match="Atomic monitor delete failed"):
        repository.delete_monitor("payments_risk_v1")

    assert warehouse.executed_atomic_params == []


def test_delete_monitor_is_disabled_for_hive_metastore_control_plane() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("hive_metastore", "control_plane"),
    )

    with pytest.raises(PermanentDeleteUnsupportedError, match="Unity Catalog"):
        repository.delete_monitor("payments_risk_v1")

    assert warehouse.executed_atomic_params == []


def test_ensure_monitor_runtime_state_bootstraps_missing_state_from_published_generation() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )

    state = repository.ensure_monitor_runtime_state(_monitor_config())

    assert state.bootstrap_status == "completed"
    assert state.next_drift_due_at is not None


def test_ensure_monitor_runtime_state_upgrades_stale_pending_when_bootstrap_completed() -> None:
    runtime_row = pd.DataFrame(
        [
            {
                "model_key": "payments_risk_v1",
                "bootstrap_status": "pending",
                "last_drift_refresh_at": None,
                "last_performance_refresh_at": None,
                "next_drift_due_at": None,
                "next_performance_due_at": None,
                "last_label_watermark": "",
                "last_run_status": "",
                "last_run_error": "",
                "last_run_started_at": None,
                "last_run_completed_at": None,
                "backoff_until": None,
                "consecutive_failures": 0,
            }
        ]
    )

    class _RuntimeWarehouse(FakeWarehouse):
        def query_params(self, sql: str, params: tuple) -> pd.DataFrame:
            if "FROM model_observability.control_plane.monitor_runtime_state" in sql:
                return runtime_row.copy()
            return super().query_params(sql, params)

    repository = ControlPlaneRepository(
        warehouse=_RuntimeWarehouse(),
        table_names=TableNames("model_observability", "control_plane"),
    )

    state = repository.ensure_monitor_runtime_state(_monitor_config())

    assert state.bootstrap_status == "completed"
    runtime_upserts = [
        params
        for sql, params in repository._warehouse.executed_params
        if "MERGE INTO model_observability.control_plane.monitor_runtime_state" in sql
    ]
    assert runtime_upserts
    assert runtime_upserts[-1][1] == "completed"


def test_ensure_control_plane_show_probes_do_not_use_escape_clause() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )

    repository.ensure_control_plane()

    show_queries = [
        sql
        for sql in warehouse.queries
        if sql.startswith("SHOW SCHEMAS") or sql.startswith("SHOW TABLES")
    ]
    assert show_queries
    assert all("ESCAPE" not in sql for sql in show_queries)


class StubRepository:
    def __init__(self) -> None:
        self.config = _monitor_config(days=7)
        self.replaced: list[str] = []
        self.appended: list[str] = []
        self.started_runs: list[dict[str, str | None]] = []
        self.completed_runs: list[dict[str, str | int]] = []

    def ensure_control_plane(self) -> None:
        return None

    def list_monitor_configs(self, status: str = "active") -> list[MonitorConfig]:
        assert status == "active"
        return [self.config]

    def load_monitor_frame(self, config: MonitorConfig) -> pd.DataFrame:
        assert config.model_key == self.config.model_key
        start = datetime(2026, 1, 1)
        return pd.DataFrame(
            {
                "event_ts": [start + timedelta(days=index) for index in range(5)],
                "model_id": ["m1"] * 5,
                "prediction": [0.1 * index for index in range(5)],
                "label": [0, 1, 0, 1, 0],
                "entity_id": [f"entity-{index}" for index in range(5)],
                "amount": [10.0 + index for index in range(5)],
                "segment": [float(index % 2) for index in range(5)],
            }
        )

    def get_existing_window_keys(self, model_key: str) -> set[tuple[str, str, str, str]]:
        assert model_key == self.config.model_key
        return set()

    def get_current_incident_state(
        self, model_key: str
    ) -> dict[tuple[str, str, str], dict[str, object]]:
        assert model_key == self.config.model_key
        return {}

    def start_refresh_run(
        self,
        *,
        model_key: str,
        requested_mode: str,
        run_kind: str,
        data_min_date: str | None = None,
        data_max_date: str | None = None,
    ) -> str:
        self.started_runs.append(
            {
                "model_key": model_key,
                "requested_mode": requested_mode,
                "run_kind": run_kind,
                "data_min_date": data_min_date,
                "data_max_date": data_max_date,
            }
        )
        return f"run-{len(self.started_runs)}"

    def complete_refresh_run(self, run_id: str, **kwargs) -> None:
        payload = {"run_id": run_id}
        payload.update(kwargs)
        self.completed_runs.append(payload)

    def replace_all_refresh_results(
        self, model_key: str, result, source_run_id: str | None = None
    ) -> None:
        del result
        del source_run_id
        self.replaced.append(model_key)

    def append_refresh_result(
        self, model_key: str, result, source_run_id: str | None = None
    ) -> None:
        del result
        del source_run_id
        self.appended.append(model_key)


def _runtime_state(model_key: str, **overrides: object):
    payload: dict[str, object] = {
        "model_key": model_key,
        "bootstrap_status": "pending",
        "last_drift_refresh_at": None,
        "last_performance_refresh_at": None,
        "next_drift_due_at": None,
        "next_performance_due_at": None,
        "last_label_watermark": None,
        "last_run_status": None,
        "last_run_error": None,
        "last_run_started_at": None,
        "last_run_completed_at": None,
        "backoff_until": None,
        "consecutive_failures": 0,
    }
    payload.update(overrides)
    return type("State", (), payload)()


class BootstrapSelectionSkipRepository(StubRepository):
    def __init__(self) -> None:
        super().__init__()
        self.runtime_states: dict[str, object] = {}
        self.running_bootstraps: set[str] = set()

    def get_monitor_runtime_state(self, model_key: str):
        return self.runtime_states.get(model_key)

    def get_latest_refresh_run(
        self, model_key: str, scope: str, statuses: tuple[str, ...] | None = None
    ):
        if (
            scope == "bootstrap"
            and statuses == ("running",)
            and model_key in self.running_bootstraps
        ):
            return {"run_id": f"running-{model_key}"}
        return None


def test_run_refresh_cycle_skips_replacing_results_when_not_enough_data() -> None:
    repository = StubRepository()

    counts = run_refresh_cycle(repository)

    assert counts.models == 0
    assert counts.drift_rows == 0
    assert counts.quality_rows == 0
    assert counts.performance_rows == 0
    assert counts.incident_rows == 0
    assert repository.replaced == []
    assert repository.appended == []
    assert repository.started_runs[0]["run_kind"] == "backfill"
    assert repository.completed_runs[0]["status"] == "skipped"


def test_run_refresh_cycle_bootstrap_logs_skip_reason_for_backoff(capsys, monkeypatch) -> None:
    deadline = "2026-06-01T12:00:00+00:00"
    monkeypatch.setattr(
        refresh_runner_module,
        "_utc_now",
        lambda: pd.Timestamp("2026-06-01T11:59:59+00:00"),
    )
    repository = BootstrapSelectionSkipRepository()
    repository.runtime_states[repository.config.model_key] = _runtime_state(
        repository.config.model_key,
        backoff_until=deadline,
        last_run_status="failed",
        consecutive_failures=1,
    )

    counts = run_refresh_cycle(repository, mode="auto", scope="bootstrap")

    captured = capsys.readouterr()
    assert counts.models == 0
    assert repository.started_runs == []
    assert "requested_scope=bootstrap" in captured.out
    assert f"model_key={repository.config.model_key}" in captured.out
    assert "reason=recent_failure_backoff" in captured.out
    assert "stage=bootstrap candidates=0 selected=0" in captured.out


@pytest.mark.parametrize(
    ("now_iso", "should_select"),
    [
        ("2026-06-01T11:59:59+00:00", False),  # before backoff deadline
        ("2026-06-01T12:00:00+00:00", True),  # exactly at backoff deadline
        ("2026-06-01T12:00:01+00:00", True),  # after backoff deadline
    ],
)
def test_run_refresh_cycle_bootstrap_backoff_deadline_boundaries(
    capsys, monkeypatch, now_iso: str, should_select: bool
) -> None:
    monkeypatch.setattr(
        refresh_runner_module,
        "_utc_now",
        lambda: pd.Timestamp(now_iso),
    )
    repository = BootstrapSelectionSkipRepository()
    repository.runtime_states[repository.config.model_key] = _runtime_state(
        repository.config.model_key,
        backoff_until="2026-06-01T12:00:00+00:00",
        last_run_status="failed",
        consecutive_failures=1,
    )

    run_refresh_cycle(repository, mode="auto", scope="bootstrap")

    captured = capsys.readouterr()
    if should_select:
        assert len(repository.started_runs) == 1
        assert "reason=pending_bootstrap" in captured.out
        assert "stage=bootstrap candidates=1 selected=1" in captured.out
    else:
        assert repository.started_runs == []
        assert "reason=recent_failure_backoff" in captured.out
        assert "stage=bootstrap candidates=0 selected=0" in captured.out


class MultiWindowRepository(StubRepository):
    def __init__(self) -> None:
        super().__init__()
        self.existing_window_keys: set[tuple[str, str, str, str]] = set()

    def load_monitor_frame(self, config: MonitorConfig) -> pd.DataFrame:
        assert config.model_key == self.config.model_key
        start = datetime(2026, 1, 1)
        rows: list[dict[str, object]] = []
        for day in range(21):
            regime = 0 if day < 7 else 1 if day < 14 else 2
            for offset in range(2):
                rows.append(
                    {
                        "event_ts": start + timedelta(days=day, hours=offset),
                        "model_id": "m1",
                        "prediction": [0.15, 0.35, 0.55, 0.85][
                            regime + offset if regime < 2 else 2 + offset
                        ],
                        "label": 0 if regime < 2 else 1,
                        "entity_id": f"entity-{day}-{offset}",
                        "amount": float((day * 2) + offset + (regime * 4)),
                        "segment": float(offset),
                    }
                )
        return pd.DataFrame(rows)

    def get_existing_window_keys(self, model_key: str) -> set[tuple[str, str, str, str]]:
        assert model_key == self.config.model_key
        return set(self.existing_window_keys)


class BoundedWindowRepository(MultiWindowRepository):
    def __init__(self) -> None:
        super().__init__()
        self.window_load_calls: list[dict[str, object]] = []

    def get_source_date_range(self, config: MonitorConfig) -> tuple[str | None, str | None]:
        assert config.model_key == self.config.model_key
        return "2026-01-01", "2026-01-21"

    def get_source_profile(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, object]:
        assert config.model_key == self.config.model_key
        return {
            "total_rows": 420,
            "min_date": start_date or "2026-01-01",
            "max_date": end_date or "2026-01-21",
            "prediction_mean": 0.42,
            "prediction_std": 0.11,
            "daily_volume": {"2026-01-20": 20, "2026-01-21": 20},
            "null_rates": {"amount": 0.0, "segment": 0.0},
            "label_row_count": 210,
        }

    def load_monitor_frame(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        feature_columns: tuple[str, ...] | None = None,
        sample_rows_per_day: int | None = None,
        max_total_rows: int | None = None,
    ) -> pd.DataFrame:
        self.window_load_calls.append(
            {
                "start_date": start_date,
                "end_date": end_date,
                "feature_columns": feature_columns,
                "sample_rows_per_day": sample_rows_per_day,
                "max_total_rows": max_total_rows,
            }
        )
        frame = super().load_monitor_frame(config)
        if start_date:
            frame = frame[
                pd.to_datetime(frame["event_ts"]).dt.date >= pd.Timestamp(start_date).date()
            ]
        if end_date:
            frame = frame[
                pd.to_datetime(frame["event_ts"]).dt.date <= pd.Timestamp(end_date).date()
            ]
        selected = ["event_ts", "model_id", "prediction", "label", "entity_id"]
        selected.extend(list(feature_columns or ()))
        deduped = list(dict.fromkeys(selected))
        return frame[deduped].reset_index(drop=True)


def test_run_refresh_cycle_auto_backfills_when_no_existing_windows() -> None:
    repository = MultiWindowRepository()

    counts = run_refresh_cycle(repository, mode="auto")

    assert counts.models == 1
    assert counts.drift_rows == 8 * 2 * 3
    assert counts.quality_rows == 1
    assert counts.performance_rows > 0
    assert repository.replaced == [repository.config.model_key]
    assert repository.appended == []
    assert repository.started_runs[0]["run_kind"] == "backfill"
    assert repository.completed_runs[0]["status"] == "completed"
    assert repository.completed_runs[0]["window_count"] == 8


def test_run_refresh_cycle_auto_appends_only_new_windows_when_history_exists() -> None:
    repository = MultiWindowRepository()
    repository.existing_window_keys = {
        ("2026-01-01", "2026-01-07", "2026-01-08", "2026-01-14"),
        ("2026-01-02", "2026-01-08", "2026-01-09", "2026-01-15"),
        ("2026-01-03", "2026-01-09", "2026-01-10", "2026-01-16"),
        ("2026-01-04", "2026-01-10", "2026-01-11", "2026-01-17"),
        ("2026-01-05", "2026-01-11", "2026-01-12", "2026-01-18"),
        ("2026-01-06", "2026-01-12", "2026-01-13", "2026-01-19"),
        ("2026-01-07", "2026-01-13", "2026-01-14", "2026-01-20"),
    }

    counts = run_refresh_cycle(repository, mode="auto")

    assert counts.models == 1
    assert counts.drift_rows == 2 * 3
    assert counts.quality_rows == 1
    assert repository.replaced == []
    assert repository.appended == [repository.config.model_key]
    assert repository.started_runs[0]["run_kind"] == "incremental"
    assert repository.completed_runs[0]["status"] == "completed"
    assert repository.completed_runs[0]["window_count"] == 1


def test_run_refresh_cycle_uses_bounded_window_loads_with_sampling_caps() -> None:
    repository = BoundedWindowRepository()

    counts = run_refresh_cycle(repository, mode="auto")

    assert counts.models == 1
    assert repository.window_load_calls
    assert len(repository.window_load_calls) == 1
    assert all(call["start_date"] for call in repository.window_load_calls)
    assert all(call["end_date"] for call in repository.window_load_calls)
    assert all(
        call["feature_columns"] == repository.config.contract.feature_columns
        for call in repository.window_load_calls
    )
    assert all(call["sample_rows_per_day"] is not None for call in repository.window_load_calls)
    assert all(call["max_total_rows"] is not None for call in repository.window_load_calls)


class PerformanceRepairRepository(BoundedWindowRepository):
    def __init__(self) -> None:
        super().__init__()
        self.config = replace(self.config, performance_cadence_preset="daily_7d_repair")

    def get_monitor_runtime_state(self, model_key: str):
        assert model_key == self.config.model_key
        return type(
            "State",
            (),
            {
                "model_key": model_key,
                "bootstrap_status": "completed",
                "last_drift_refresh_at": "2026-01-20T00:00:00+00:00",
                "last_performance_refresh_at": "2026-01-20T00:00:00+00:00",
                "next_drift_due_at": "2026-01-20T00:00:00+00:00",
                "next_performance_due_at": "2026-01-20T00:00:00+00:00",
                "last_label_watermark": None,
                "last_run_status": "completed",
                "last_run_error": None,
                "last_run_started_at": "2026-01-20T00:00:00+00:00",
                "last_run_completed_at": "2026-01-20T00:00:00+00:00",
                "backoff_until": None,
                "consecutive_failures": 0,
            },
        )()


def test_run_refresh_cycle_performance_repair_extends_range_for_baseline_lookback() -> None:
    repository = PerformanceRepairRepository()

    counts = run_refresh_cycle(repository, mode="auto", scope="performance_repair")

    assert counts.models == 1
    assert len(repository.window_load_calls) == 1
    assert repository.window_load_calls[0]["start_date"] == "2026-01-02"
    assert repository.window_load_calls[0]["end_date"] == "2026-01-21"


class SparkProfileRepository(BoundedWindowRepository):
    def __init__(self) -> None:
        super().__init__()
        self.spark_profile_calls: list[dict[str, object]] = []
        self.spark_derivation_calls: list[dict[str, object]] = []

    def build_daily_profiles(
        self,
        config: MonitorConfig,
        *,
        start_date: str,
        end_date: str,
        computed_at: str,
        include_drift_quality: bool,
        include_performance: bool,
        existing_bin_specs: dict[str, tuple[float, ...]] | None = None,
    ) -> SparkDailyProfiles:
        self.spark_profile_calls.append(
            {
                "model_key": config.model_key,
                "start_date": start_date,
                "end_date": end_date,
                "computed_at": computed_at,
                "include_drift_quality": include_drift_quality,
                "include_performance": include_performance,
                "existing_bin_specs": existing_bin_specs or {},
            }
        )
        range_frame = super().load_monitor_frame(
            config,
            start_date=start_date,
            end_date=end_date,
            feature_columns=config.contract.feature_columns,
            sample_rows_per_day=settings.refresh_sample_rows_per_day,
            max_total_rows=settings.refresh_max_rows_per_window,
        )
        return SparkDailyProfiles(
            daily_quality_profile_rows=build_daily_quality_profile_rows(
                config=config,
                inference_df=range_frame,
                computed_at=computed_at,
            ),
            daily_class_quality_profile_rows=[],
            daily_feature_profile_rows=build_daily_feature_profile_rows(
                config=config,
                inference_df=range_frame,
                computed_at=computed_at,
            ),
            daily_class_feature_profile_rows=[],
            daily_performance_profile_rows=[],
            daily_label_metric_rows=[],
            performance_bin_specs=existing_bin_specs or {},
        )

    def derive_refresh_result_from_daily_profile_rows(
        self,
        *,
        config: MonitorConfig,
        metadata_list: list[dict[str, str]],
        current_daily_quality_profile_rows: list[dict[str, object]],
        current_daily_class_quality_profile_rows: list[dict[str, object]],
        current_daily_feature_profile_rows: list[dict[str, object]],
        current_daily_class_feature_profile_rows: list[dict[str, object]],
        current_daily_performance_profile_rows: list[dict[str, object]],
        current_daily_label_metric_rows: list[dict[str, object]],
        derivation_start: str,
        derivation_end: str,
        computed_at: str,
        prior_open_incidents: dict[tuple[str, str, str], dict[str, object]] | None = None,
        include_drift_quality: bool = True,
        include_performance: bool = True,
    ) -> RefreshResult:
        del prior_open_incidents
        self.spark_derivation_calls.append(
            {
                "model_key": config.model_key,
                "window_count": len(metadata_list),
                "quality_rows": len(current_daily_quality_profile_rows),
                "class_quality_rows": len(current_daily_class_quality_profile_rows),
                "feature_rows": len(current_daily_feature_profile_rows),
                "class_feature_rows": len(current_daily_class_feature_profile_rows),
                "performance_rows": len(current_daily_performance_profile_rows),
                "label_metric_rows": len(current_daily_label_metric_rows),
                "derivation_start": derivation_start,
                "derivation_end": derivation_end,
                "computed_at": computed_at,
                "include_drift_quality": include_drift_quality,
                "include_performance": include_performance,
            }
        )
        metadata = metadata_list[-1]
        return RefreshResult(
            drift_rows=[
                {
                    "model_key": config.model_key,
                    "feature_name": "amount",
                    "metric_name": "psi",
                    "metric_value": 0.2,
                    "window_id": metadata["window_id"],
                    "window_start": metadata["window_start"],
                    "window_end": metadata["window_end"],
                    "baseline_start": metadata["baseline_start"],
                    "baseline_end": metadata["baseline_end"],
                    "ref_mean": 10.0,
                    "cur_mean": 12.0,
                    "ref_std": 1.0,
                    "cur_std": 1.5,
                    "ref_null_pct": 0.0,
                    "cur_null_pct": 0.0,
                    "ref_count": 10,
                    "cur_count": 10,
                    "computed_at": computed_at,
                }
            ],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            incident_history_rows=[],
            quality_history_rows=[
                {
                    "model_key": config.model_key,
                    "window_id": metadata["window_id"],
                    "window_start": metadata["window_start"],
                    "window_end": metadata["window_end"],
                    "baseline_start": metadata["baseline_start"],
                    "baseline_end": metadata["baseline_end"],
                    "row_count": 20,
                    "prediction_mean": 0.4,
                    "prediction_std": 0.1,
                    "null_rates": json.dumps({"amount": 0.0, "segment": 0.0}),
                    "computed_at": computed_at,
                }
            ],
            window_rows=[
                {
                    "window_id": metadata["window_id"],
                    "model_key": config.model_key,
                    "window_grain": metadata["window_grain"],
                    "window_start": metadata["window_start"],
                    "window_end": metadata["window_end"],
                    "baseline_start": metadata["baseline_start"],
                    "baseline_end": metadata["baseline_end"],
                    "baseline_kind": metadata["baseline_kind"],
                    "created_at": computed_at,
                }
            ],
            daily_quality_profile_rows=[dict(row) for row in current_daily_quality_profile_rows],
            daily_class_quality_profile_rows=[
                dict(row) for row in current_daily_class_quality_profile_rows
            ],
            daily_feature_profile_rows=[dict(row) for row in current_daily_feature_profile_rows],
            daily_class_feature_profile_rows=[
                dict(row) for row in current_daily_class_feature_profile_rows
            ],
            daily_performance_profile_rows=[
                dict(row) for row in current_daily_performance_profile_rows
            ],
            daily_label_metric_rows=[dict(row) for row in current_daily_label_metric_rows],
        )

    def get_daily_quality_profile_rows(self, *args, **kwargs):
        raise AssertionError(
            "Spark derivation path should not load persisted daily quality rows through pandas"
        )

    def get_daily_feature_profile_rows(self, *args, **kwargs):
        raise AssertionError(
            "Spark derivation path should not load persisted daily feature rows through pandas"
        )

    def get_daily_performance_profile_rows(self, *args, **kwargs):
        raise AssertionError(
            "Spark derivation path should not load persisted daily performance rows through pandas"
        )

    def load_monitor_frame(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        feature_columns: tuple[str, ...] | None = None,
        sample_rows_per_day: int | None = None,
        max_total_rows: int | None = None,
    ) -> pd.DataFrame:
        raise AssertionError("Spark-backed refresh path should not load pandas source frames")


def test_run_refresh_cycle_prefers_repository_spark_profiles_over_pandas_window_loads() -> None:
    repository = SparkProfileRepository()

    counts = run_refresh_cycle(repository, mode="auto")

    assert counts.models == 1
    assert len(repository.spark_profile_calls) == 1
    assert len(repository.spark_derivation_calls) == 1
    assert repository.spark_profile_calls[0]["start_date"] == "2025-10-11"
    assert repository.spark_profile_calls[0]["end_date"] == "2026-01-21"
    assert repository.spark_derivation_calls[0]["derivation_start"] == "2025-10-11"
    assert repository.spark_derivation_calls[0]["derivation_end"] == "2026-01-21"


class LabelSignaturePerformanceRepairRepository(PerformanceRepairRepository):
    def __init__(self) -> None:
        super().__init__()
        self._runtime_state = type(
            "State",
            (),
            {
                "model_key": self.config.model_key,
                "bootstrap_status": "completed",
                "last_drift_refresh_at": "2026-01-20T00:00:00+00:00",
                "last_performance_refresh_at": "2026-01-20T00:00:00+00:00",
                "next_drift_due_at": "2026-01-20T00:00:00+00:00",
                "next_performance_due_at": "2026-01-20T00:00:00+00:00",
                "last_label_watermark": "2026-01-21T00:00:00|4",
                "last_run_status": "completed",
                "last_run_error": None,
                "last_run_started_at": "2026-01-20T00:00:00+00:00",
                "last_run_completed_at": "2026-01-20T00:00:00+00:00",
                "backoff_until": None,
                "consecutive_failures": 0,
            },
        )()

    def get_monitor_runtime_state(self, model_key: str):
        assert model_key == self.config.model_key
        return self._runtime_state

    def get_label_watermark(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> str | None:
        assert config.model_key == self.config.model_key
        assert start_date is not None
        assert end_date is not None
        return "2026-01-21T00:00:00|5"


def test_run_refresh_cycle_performance_repair_uses_label_signature_not_only_max_timestamp() -> None:
    repository = LabelSignaturePerformanceRepairRepository()

    counts = run_refresh_cycle(repository, mode="auto", scope="performance_repair")

    assert counts.models == 1
    assert repository.completed_runs[-1]["status"] == "completed"


class StableWatermarkMissingFactsRepository(PerformanceRepairRepository):
    def __init__(self, *, has_daily_label_rows: bool) -> None:
        super().__init__()
        self._has_daily_label_rows = has_daily_label_rows
        self._runtime_state = type(
            "State",
            (),
            {
                "model_key": self.config.model_key,
                "bootstrap_status": "completed",
                "last_drift_refresh_at": "2026-01-20T00:00:00+00:00",
                "last_performance_refresh_at": "2026-01-20T00:00:00+00:00",
                "next_drift_due_at": "2026-01-20T00:00:00+00:00",
                "next_performance_due_at": "2026-01-20T00:00:00+00:00",
                "last_label_watermark": "2026-01-21T00:00:00|4",
                "last_run_status": "completed",
                "last_run_error": None,
                "last_run_started_at": "2026-01-20T00:00:00+00:00",
                "last_run_completed_at": "2026-01-20T00:00:00+00:00",
                "backoff_until": None,
                "consecutive_failures": 0,
            },
        )()

    def get_monitor_runtime_state(self, model_key: str):
        assert model_key == self.config.model_key
        return self._runtime_state

    def get_label_watermark(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> str | None:
        assert config.model_key == self.config.model_key
        assert start_date is not None
        assert end_date is not None
        return "2026-01-21T00:00:00|4"

    def has_daily_label_metric_rows(self, model_key: str) -> bool:
        assert model_key == self.config.model_key
        return self._has_daily_label_rows

    def needs_daily_label_metric_backfill(self, model_key: str) -> bool:
        assert model_key == self.config.model_key
        return not self._has_daily_label_rows


def test_run_refresh_cycle_performance_repair_forces_recompute_when_daily_label_metrics_are_missing() -> (
    None
):
    repository = StableWatermarkMissingFactsRepository(has_daily_label_rows=False)

    counts = run_refresh_cycle(repository, mode="auto", scope="performance_repair")

    assert counts.models == 1
    assert repository.completed_runs[-1]["status"] == "completed"
    assert repository.window_load_calls


def test_run_refresh_cycle_performance_repair_still_skips_when_watermark_is_stable_and_daily_label_metrics_exist() -> (
    None
):
    repository = StableWatermarkMissingFactsRepository(has_daily_label_rows=True)

    counts = run_refresh_cycle(repository, mode="auto", scope="performance_repair")

    assert counts.models == 0
    assert repository.completed_runs[-1]["status"] == "skipped"
    assert repository.window_load_calls == []


class StableWatermarkBrokenFactsProbeRepository(StableWatermarkMissingFactsRepository):
    def __init__(self) -> None:
        super().__init__(has_daily_label_rows=True)

    def has_daily_label_metric_rows(self, model_key: str) -> bool:
        assert model_key == self.config.model_key
        raise RuntimeError("published daily label metric probe failed")


def test_run_refresh_cycle_performance_repair_recomputes_when_daily_label_metric_probe_errors() -> (
    None
):
    repository = StableWatermarkBrokenFactsProbeRepository()

    counts = run_refresh_cycle(repository, mode="auto", scope="performance_repair")

    assert counts.models == 1
    assert repository.completed_runs[-1]["status"] == "completed"
    assert repository.window_load_calls


class RefreshMetadataRepository(BoundedWindowRepository):
    def __init__(self) -> None:
        super().__init__()
        self.metadata_updates: list[dict[str, object]] = []

    def update_refresh_run_metadata(self, run_id: str, **kwargs) -> None:
        payload = {"run_id": run_id}
        payload.update(kwargs)
        self.metadata_updates.append(payload)


def test_run_refresh_cycle_updates_refresh_run_metadata_after_profile_discovery() -> None:
    repository = RefreshMetadataRepository()

    counts = run_refresh_cycle(repository, mode="auto")

    assert counts.models == 1
    assert repository.metadata_updates
    update = repository.metadata_updates[0]
    assert update["data_min_date"] == "2026-01-01"
    assert update["data_max_date"] == "2026-01-21"
    assert update["range_start"] == "2025-10-11"
    assert update["range_end"] == "2026-01-21"
    assert update["rows_scanned"] == 420
    assert update["label_rows_scanned"] == 210


class PersistedDailyFactRepository(BoundedWindowRepository):
    def __init__(self) -> None:
        super().__init__()
        self.persisted_quality_calls: list[tuple[str | None, str | None]] = []
        self.persisted_feature_calls: list[tuple[str | None, str | None]] = []
        self.persisted_performance_calls: list[tuple[str | None, str | None]] = []
        self.config = replace(self.config, performance_cadence_preset="daily_7d_repair")
        start = datetime(2026, 1, 8)
        baseline_rows: list[dict[str, object]] = []
        current_rows: list[dict[str, object]] = []
        for day in range(14):
            target = baseline_rows if day < 7 else current_rows
            for offset in range(2):
                target.append(
                    {
                        "event_ts": start + timedelta(days=day, hours=offset),
                        "model_id": "m1",
                        "prediction": [0.2, 0.3, 0.7, 0.8][(0 if day < 7 else 2) + offset],
                        "label": 0 if day < 7 else 1,
                        "entity_id": f"entity-{day}-{offset}",
                        "amount": float((day * 3) + offset),
                        "segment": float(offset),
                    }
                )
        self._baseline_frame = pd.DataFrame(baseline_rows)
        self._current_frame = pd.DataFrame(current_rows)
        computed_at = "2026-01-22T00:00:00Z"
        self._persisted_quality_rows = build_daily_quality_profile_rows(
            config=self.config,
            inference_df=self._baseline_frame,
            computed_at=computed_at,
        )
        self._persisted_feature_rows = build_daily_feature_profile_rows(
            config=self.config,
            inference_df=self._baseline_frame,
            computed_at=computed_at,
        )
        self._persisted_performance_rows = build_daily_performance_profile_rows(
            config=self.config,
            inference_df=pd.concat([self._baseline_frame, self._current_frame], ignore_index=True),
            computed_at=computed_at,
        )

    def get_monitor_runtime_state(self, model_key: str):
        assert model_key == self.config.model_key
        return type(
            "State",
            (),
            {
                "model_key": model_key,
                "bootstrap_status": "completed",
                "last_drift_refresh_at": "2026-01-15T00:00:00+00:00",
                "last_performance_refresh_at": "2026-01-15T00:00:00+00:00",
                "next_drift_due_at": "2026-01-20T00:00:00+00:00",
                "next_performance_due_at": "2026-01-20T00:00:00+00:00",
                "last_label_watermark": None,
                "last_run_status": "completed",
                "last_run_error": None,
                "last_run_started_at": "2026-01-15T00:00:00+00:00",
                "last_run_completed_at": "2026-01-15T00:00:00+00:00",
                "backoff_until": None,
                "consecutive_failures": 0,
            },
        )()

    def get_source_profile(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, object]:
        assert config.model_key == self.config.model_key
        return {
            "total_rows": 140,
            "min_date": "2026-01-08",
            "max_date": "2026-01-21",
            "prediction_mean": 0.52,
            "prediction_std": 0.18,
            "daily_volume": {"2026-01-15": 2, "2026-01-21": 2},
            "null_rates": {"amount": 0.0, "segment": 0.0},
            "label_row_count": 14,
        }

    def load_monitor_frame(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        feature_columns: tuple[str, ...] | None = None,
        sample_rows_per_day: int | None = None,
        max_total_rows: int | None = None,
    ) -> pd.DataFrame:
        self.window_load_calls.append(
            {
                "start_date": start_date,
                "end_date": end_date,
                "feature_columns": feature_columns,
                "sample_rows_per_day": sample_rows_per_day,
                "max_total_rows": max_total_rows,
            }
        )
        frame = self._current_frame.copy()
        selected = ["event_ts", "model_id", "prediction", "label", "entity_id"]
        selected.extend(list(feature_columns or ()))
        deduped = list(dict.fromkeys(selected))
        return frame[deduped].reset_index(drop=True)

    def get_daily_quality_profile_rows(
        self,
        model_key: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, object]]:
        assert model_key == self.config.model_key
        self.persisted_quality_calls.append((start_date, end_date))
        return list(self._persisted_quality_rows)

    def get_daily_feature_profile_rows(
        self,
        model_key: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, object]]:
        assert model_key == self.config.model_key
        self.persisted_feature_calls.append((start_date, end_date))
        return list(self._persisted_feature_rows)

    def get_daily_performance_profile_rows(
        self,
        model_key: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, object]]:
        assert model_key == self.config.model_key
        self.persisted_performance_calls.append((start_date, end_date))
        return [
            row
            for row in self._persisted_performance_rows
            if str(row.get("profile_date") or "") <= "2026-01-14"
        ]


def test_run_refresh_cycle_reuses_persisted_daily_profiles_for_incremental_derivation() -> None:
    repository = PersistedDailyFactRepository()

    counts = run_refresh_cycle(repository, mode="auto", scope="drift_quality")

    assert counts.models == 1
    assert counts.drift_rows > 0
    assert len(repository.window_load_calls) == 1
    assert repository.persisted_quality_calls == [("2026-01-08", "2026-01-21")]
    assert repository.persisted_feature_calls == [("2026-01-08", "2026-01-21")]


class ParallelSchedulerRepository(BoundedWindowRepository):
    def __init__(self) -> None:
        super().__init__()
        self.configs = [
            replace(
                self.config,
                model_key="payments_risk_v1",
                model_id_value="m1",
                performance_cadence_preset="daily_7d_repair",
            ),
            replace(
                self.config,
                model_key="payments_risk_v2",
                display_name="Payments Risk 2",
                model_id_value="m2",
                performance_cadence_preset="daily_7d_repair",
            ),
            replace(
                self.config,
                model_key="payments_risk_v3",
                display_name="Payments Risk 3",
                model_id_value="m3",
                performance_cadence_preset="daily_7d_repair",
            ),
        ]
        self.fork_calls = 0
        self.sync_calls = 0
        self._active_start_calls = 0
        self.max_parallel_start_calls = 0
        self._start_lock = Lock()

    def list_monitor_configs(self, status: str = "active") -> list[MonitorConfig]:
        assert status == "active"
        return self.configs

    def get_source_date_range(self, config: MonitorConfig) -> tuple[str | None, str | None]:
        assert any(candidate.model_key == config.model_key for candidate in self.configs)
        return "2026-01-01", "2026-01-21"

    def get_source_profile(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, object]:
        assert any(candidate.model_key == config.model_key for candidate in self.configs)
        return {
            "total_rows": 420,
            "min_date": start_date or "2026-01-01",
            "max_date": end_date or "2026-01-21",
            "prediction_mean": 0.42,
            "prediction_std": 0.11,
            "daily_volume": {"2026-01-20": 20, "2026-01-21": 20},
            "null_rates": {"amount": 0.0, "segment": 0.0},
            "label_row_count": 210,
        }

    def load_monitor_frame(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        feature_columns: tuple[str, ...] | None = None,
        sample_rows_per_day: int | None = None,
        max_total_rows: int | None = None,
    ) -> pd.DataFrame:
        self.window_load_calls.append(
            {
                "start_date": start_date,
                "end_date": end_date,
                "feature_columns": feature_columns,
                "sample_rows_per_day": sample_rows_per_day,
                "max_total_rows": max_total_rows,
            }
        )
        start = datetime(2026, 1, 1)
        rows: list[dict[str, object]] = []
        for day in range(21):
            regime = 0 if day < 7 else 1 if day < 14 else 2
            for offset in range(2):
                rows.append(
                    {
                        "event_ts": start + timedelta(days=day, hours=offset),
                        "model_id": config.model_id_value or config.model_key,
                        "prediction": [0.15, 0.35, 0.55, 0.85][
                            regime + offset if regime < 2 else 2 + offset
                        ],
                        "label": 0 if regime < 2 else 1,
                        "entity_id": f"{config.model_key}-entity-{day}-{offset}",
                        "amount": float((day * 2) + offset + (regime * 4)),
                        "segment": float(offset),
                    }
                )
        frame = pd.DataFrame(rows)
        if start_date:
            frame = frame[
                pd.to_datetime(frame["event_ts"]).dt.date >= pd.Timestamp(start_date).date()
            ]
        if end_date:
            frame = frame[
                pd.to_datetime(frame["event_ts"]).dt.date <= pd.Timestamp(end_date).date()
            ]
        selected = ["event_ts", "model_id", "prediction", "label", "entity_id"]
        selected.extend(list(feature_columns or ()))
        deduped = list(dict.fromkeys(selected))
        return frame[deduped].reset_index(drop=True)

    def get_monitor_runtime_state(self, model_key: str):
        return type(
            "State",
            (),
            {
                "model_key": model_key,
                "bootstrap_status": "completed",
                "last_drift_refresh_at": "2026-01-20T00:00:00+00:00",
                "last_performance_refresh_at": "2026-01-20T00:00:00+00:00",
                "next_drift_due_at": "2026-01-20T00:00:00+00:00",
                "next_performance_due_at": "2026-01-20T00:00:00+00:00",
                "last_label_watermark": None,
                "last_run_status": "completed",
                "last_run_error": None,
            },
        )()

    def get_existing_window_keys(self, model_key: str) -> set[tuple[str, str, str, str]]:
        del model_key
        return set()

    def get_current_incident_state(
        self, model_key: str
    ) -> dict[tuple[str, str, str], dict[str, object]]:
        assert any(candidate.model_key == model_key for candidate in self.configs)
        return {}

    def start_refresh_run(
        self,
        *,
        model_key: str,
        requested_mode: str,
        run_kind: str,
        scope: str = "bootstrap",
        data_min_date: str | None = None,
        data_max_date: str | None = None,
        **_: object,
    ) -> str:
        with self._start_lock:
            self._active_start_calls += 1
            self.max_parallel_start_calls = max(
                self.max_parallel_start_calls, self._active_start_calls
            )
        time.sleep(0.05)
        with self._start_lock:
            self._active_start_calls -= 1
        self.started_runs.append(
            {
                "model_key": model_key,
                "requested_mode": requested_mode,
                "run_kind": run_kind,
                "scope": scope,
                "data_min_date": data_min_date,
                "data_max_date": data_max_date,
            }
        )
        return f"run-{len(self.started_runs)}"

    def fork_for_worker(self):
        self.fork_calls += 1
        return self

    def _sync_read_model(self) -> None:
        self.sync_calls += 1


class SparkSerialSchedulerRepository(ParallelSchedulerRepository):
    def recommended_max_parallel_refresh_workers(self) -> int:
        return 1


class ParallelBootstrapSelectionRepository(ParallelSchedulerRepository):
    def get_monitor_runtime_state(self, model_key: str):
        return _runtime_state(model_key)

    def get_latest_refresh_run(
        self, model_key: str, scope: str, statuses: tuple[str, ...] | None = None
    ):
        del model_key, scope, statuses
        return None


def test_run_refresh_cycle_scheduler_parallelizes_across_monitors_with_one_scope_each() -> None:
    repository = ParallelSchedulerRepository()
    original = settings.max_parallel_refresh_workers
    object.__setattr__(settings, "max_parallel_refresh_workers", 2)
    try:
        counts = run_refresh_cycle(repository, mode="auto", scope="scheduler")
    finally:
        object.__setattr__(settings, "max_parallel_refresh_workers", original)

    assert counts.models == 3
    assert repository.fork_calls == 3
    assert repository.max_parallel_start_calls == 2
    assert repository.sync_calls == 1
    assert len(repository.started_runs) == 3
    assert {run["model_key"] for run in repository.started_runs} == {
        "payments_risk_v1",
        "payments_risk_v2",
        "payments_risk_v3",
    }
    assert {run["scope"] for run in repository.started_runs} == {"drift_quality"}


def test_run_refresh_cycle_bootstrap_clamps_non_positive_bootstrap_limit(capsys) -> None:
    repository = ParallelBootstrapSelectionRepository()
    original = settings.max_bootstraps_per_run
    object.__setattr__(settings, "max_bootstraps_per_run", 0)
    try:
        counts = run_refresh_cycle(repository, mode="auto", scope="bootstrap")
    finally:
        object.__setattr__(settings, "max_bootstraps_per_run", original)

    captured = capsys.readouterr()
    assert len(repository.started_runs) == 1
    assert counts.models == 1
    assert "reason=non_positive_limit_clamped" in captured.out
    assert "configured_limit=0 effective_limit=1" in captured.out
    assert "reason=max_bootstraps_per_run_reached" in captured.out


def test_run_refresh_cycle_scheduler_isolates_unexpected_worker_failure_in_parallel(
    monkeypatch,
) -> None:
    repository = ParallelSchedulerRepository()
    original_worker_cap = settings.max_parallel_refresh_workers
    original_execute_target = refresh_runner_module._execute_target

    def _patched_execute_target(repository_arg, target, *, requested_mode: str):
        del repository_arg
        del requested_mode
        if target.config.model_key == "payments_risk_v2":
            raise RuntimeError("boom")
        return MonitorRefreshResult(
            model_key=target.config.model_key,
            scope=target.scope,
            status="completed",
            counts=RefreshCounts(
                models=1, drift_rows=1, quality_rows=0, performance_rows=0, incident_rows=0
            ),
        )

    monkeypatch.setattr(refresh_runner_module, "_execute_target", _patched_execute_target)
    object.__setattr__(settings, "max_parallel_refresh_workers", 2)
    try:
        counts = run_refresh_cycle(repository, mode="auto", scope="scheduler")
    finally:
        object.__setattr__(settings, "max_parallel_refresh_workers", original_worker_cap)
        monkeypatch.setattr(refresh_runner_module, "_execute_target", original_execute_target)

    assert counts.models == 2
    assert len(counts.results) == 3
    failure = next(result for result in counts.results if result.model_key == "payments_risk_v2")
    assert failure.status == "failed"
    assert failure.error == "boom"


def test_run_refresh_cycle_scheduler_isolates_unexpected_worker_failure_in_serial(
    monkeypatch,
) -> None:
    repository = ParallelSchedulerRepository()
    original_worker_cap = settings.max_parallel_refresh_workers
    original_execute_target = refresh_runner_module._execute_target

    def _patched_execute_target(repository_arg, target, *, requested_mode: str):
        del repository_arg
        del requested_mode
        if target.config.model_key == "payments_risk_v1":
            raise RuntimeError("serial boom")
        return MonitorRefreshResult(
            model_key=target.config.model_key,
            scope=target.scope,
            status="completed",
            counts=RefreshCounts(
                models=1, drift_rows=1, quality_rows=0, performance_rows=0, incident_rows=0
            ),
        )

    monkeypatch.setattr(refresh_runner_module, "_execute_target", _patched_execute_target)
    object.__setattr__(settings, "max_parallel_refresh_workers", 1)
    try:
        counts = run_refresh_cycle(repository, mode="auto", scope="scheduler")
    finally:
        object.__setattr__(settings, "max_parallel_refresh_workers", original_worker_cap)
        monkeypatch.setattr(refresh_runner_module, "_execute_target", original_execute_target)

    assert counts.models == 2
    assert len(counts.results) == 3
    failure = next(result for result in counts.results if result.model_key == "payments_risk_v1")
    assert failure.status == "failed"


def test_run_refresh_cycle_clamps_parallelism_when_repository_requests_serial_workers() -> None:
    repository = SparkSerialSchedulerRepository()
    original = settings.max_parallel_refresh_workers
    object.__setattr__(settings, "max_parallel_refresh_workers", 3)
    try:
        counts = run_refresh_cycle(repository, mode="auto", scope="scheduler")
    finally:
        object.__setattr__(settings, "max_parallel_refresh_workers", original)

    assert counts.models == 3
    assert repository.fork_calls == 0
    assert repository.max_parallel_start_calls == 1


class FailingSourceRangeRepository(StubRepository):
    def get_source_date_range(self, config: MonitorConfig) -> tuple[str | None, str | None]:
        assert config.model_key == self.config.model_key
        raise ValueError("source lookup failed")


def test_run_refresh_cycle_records_failed_run_when_source_range_lookup_errors() -> None:
    repository = FailingSourceRangeRepository()

    counts = run_refresh_cycle(repository, mode="auto")

    assert counts.models == 0
    assert repository.started_runs
    assert repository.completed_runs[-1]["status"] == "failed"
    assert "source lookup failed" in str(repository.completed_runs[-1]["error_message"])


class StaleRunningRepository(StubRepository):
    def __init__(self) -> None:
        super().__init__()
        self.runtime_state = type(
            "State",
            (),
            {
                "model_key": self.config.model_key,
                "bootstrap_status": "completed",
                "last_drift_refresh_at": "2026-01-20T00:00:00+00:00",
                "last_performance_refresh_at": None,
                "next_drift_due_at": "2026-01-20T00:00:00+00:00",
                "next_performance_due_at": None,
                "last_label_watermark": None,
                "last_run_status": "running",
                "last_run_error": None,
                "last_run_started_at": "2026-01-20T00:00:00+00:00",
                "last_run_completed_at": None,
                "backoff_until": None,
                "consecutive_failures": 0,
            },
        )()
        self.stale_runs = [{"run_id": "stale-run-1", "model_key": self.config.model_key}]
        self.upserted_states: list[object] = []

    def get_monitor_runtime_state(self, model_key: str):
        assert model_key == self.config.model_key
        return self.runtime_state

    def upsert_monitor_runtime_state(self, state) -> None:
        self.runtime_state = state
        self.upserted_states.append(state)

    def get_stale_running_refresh_runs(self, started_before: str) -> list[dict[str, object]]:
        assert started_before
        return list(self.stale_runs)

    def get_latest_refresh_run(
        self, model_key: str, scope: str, statuses: tuple[str, ...] | None = None
    ):
        del model_key, scope, statuses
        return None


def test_run_refresh_cycle_reconciles_stale_running_runs_before_target_selection() -> None:
    repository = StaleRunningRepository()

    counts = run_refresh_cycle(repository, mode="auto")

    assert counts.models == 0
    assert repository.completed_runs[0]["run_id"] == "stale-run-1"
    assert repository.completed_runs[0]["status"] == "failed"
    assert "stale-run timeout" in str(repository.completed_runs[0]["error_message"]).lower()
    assert repository.runtime_state.last_run_status == "failed"
    assert repository.runtime_state.backoff_until is not None


class FakeReadModel:
    def __init__(self) -> None:
        self.configured = True
        self.ensured = 0
        self.synced: list[dict] = []

    def ensure_schema(self) -> None:
        self.ensured += 1

    def replace_dashboard_projection(self, *, configs, summary, incidents) -> None:
        self.ensure_schema()
        self.synced.append(
            {
                "configs": configs,
                "summary": summary,
                "incidents": incidents,
            }
        )

    def get_monitor_summary(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "model_key": "payments_risk_v1",
                    "display_name": "Payments Risk",
                    "max_psi": 0.51,
                    "feature_count": 2,
                    "latest_window_end": "2026-01-21",
                    "total_rows": 140,
                    "latest_data_date": "2026-01-21",
                    "last_refresh_at": "2026-01-21T12:00:00+00:00",
                    "open_incident_count": 2,
                }
            ]
        )

    def get_open_incidents(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "model_key": "payments_risk_v1",
                    "feature_name": "amount",
                    "metric_name": "psi",
                    "severity": "critical",
                    "metric_value": 0.51,
                    "window_end": "2026-01-21",
                    "observed_at": "2026-01-21T12:00:00+00:00",
                }
            ]
        )


class EmptyReadModel(FakeReadModel):
    def get_monitor_summary(self) -> pd.DataFrame:
        return pd.DataFrame()

    def get_open_incidents(self) -> pd.DataFrame:
        return pd.DataFrame()


def test_upsert_monitor_config_syncs_lakebase_projection() -> None:
    warehouse = FakeWarehouse()
    read_model = FakeReadModel()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
        read_model=read_model,
    )

    repository.upsert_monitor_config(_monitor_config())

    assert read_model.ensured >= 1
    assert len(read_model.synced) == 1
    assert read_model.synced[0]["configs"][0].model_key == "payments_risk_v1"
    assert read_model.synced[0]["summary"].iloc[0]["max_psi"] == 0.34


def test_summary_and_incidents_prefer_lakebase_projection_when_available() -> None:
    warehouse = FakeWarehouse()
    read_model = FakeReadModel()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
        read_model=read_model,
    )

    summary = repository.get_monitor_summary()
    incidents = repository.get_open_incidents()

    assert summary.iloc[0]["max_psi"] == 0.51
    assert incidents.iloc[0]["severity"] == "critical"


def test_summary_and_incidents_fall_back_to_warehouse_when_lakebase_projection_is_empty() -> None:
    warehouse = FakeWarehouse()
    read_model = EmptyReadModel()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
        read_model=read_model,
    )

    summary = repository.get_monitor_summary()
    incidents = repository.get_open_incidents()

    assert summary.iloc[0]["max_psi"] == 0.34
    assert incidents.iloc[0]["severity"] == "critical"


def test_schema_permission_denied_is_raised_not_treated_as_missing() -> None:
    class _DeniedWarehouse(FakeWarehouse):
        def query(self, sql: str, cache: bool = False) -> pd.DataFrame:
            if sql.startswith("SHOW SCHEMAS IN"):
                raise Exception(
                    "[PERMISSION_DENIED] User does not have USE CATALOG on model_observability"
                )
            return super().query(sql, cache=cache)

    warehouse = _DeniedWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    with pytest.raises(Exception, match="PERMISSION_DENIED"):
        repository.ensure_control_plane()

    assert not any("CREATE SCHEMA IF NOT EXISTS" in sql for sql in warehouse.executed)


def test_table_permission_denied_is_raised_not_treated_as_missing() -> None:
    class _DeniedWarehouse(FakeWarehouse):
        def query(self, sql: str, cache: bool = False) -> pd.DataFrame:
            if sql.startswith("SHOW TABLES IN"):
                raise Exception(
                    "[PERMISSION_DENIED] User does not have USE SCHEMA on control_plane"
                )
            return super().query(sql, cache=cache)

    warehouse = _DeniedWarehouse()
    warehouse.schema_exists = True
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    with pytest.raises(Exception, match="PERMISSION_DENIED"):
        repository.ensure_control_plane()

    assert not any("CREATE TABLE IF NOT EXISTS" in sql for sql in warehouse.executed)


def test_missing_schema_error_on_show_tables_is_treated_as_missing() -> None:
    class _MissingSchemaWarehouse(FakeWarehouse):
        def query(self, sql: str, cache: bool = False) -> pd.DataFrame:
            if sql.startswith("SHOW TABLES IN") and not self.existing_tables:
                raise Exception("[SCHEMA_NOT_FOUND] The schema `control_plane` cannot be found")
            return super().query(sql, cache=cache)

    warehouse = _MissingSchemaWarehouse()
    warehouse.schema_exists = True
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.ensure_control_plane()

    assert any("CREATE TABLE IF NOT EXISTS" in sql for sql in warehouse.executed)


def test_existing_window_keys_raise_when_comparison_windows_unreadable(monkeypatch) -> None:
    class _BrokenWarehouse(FakeWarehouse):
        def query_params(self, sql: str, params: tuple) -> pd.DataFrame:
            if "comparison_windows" in sql and "SELECT DISTINCT" in sql:
                raise Exception(
                    "[PERMISSION_DENIED] User does not have SELECT on comparison_windows"
                )
            return super().query_params(sql, params)

    repository = ControlPlaneRepository(
        warehouse=_BrokenWarehouse(), table_names=TableNames("model_observability", "control_plane")
    )
    monkeypatch.setattr(repository, "get_latest_published_generation_id", lambda model_key: "gen-1")

    with pytest.raises(Exception, match="PERMISSION_DENIED"):
        repository.get_existing_window_keys("model-a")


def test_record_incident_action_inserts_one_row() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    action_id = repository.record_incident_action(
        model_key="fraud",
        feature_name="amount",
        metric_name="psi",
        episode_window_end="2026-01-21",
        action="assign",
        actor="a@x.com",
        assignee=" b@x.com ",
    )

    inserts = [
        (sql, params)
        for sql, params in warehouse.executed_params
        if "INSERT INTO model_observability.control_plane.incident_actions" in sql
    ]
    assert len(inserts) == 1
    assert inserts[0][1] == (
        action_id,
        "fraud",
        "amount",
        "psi",
        "2026-01-21",
        "assign",
        "b@x.com",
        "",
        "a@x.com",
    )


def test_record_incident_action_creates_missing_table_then_inserts() -> None:
    class _NoActionsTable(FakeWarehouse):
        def __init__(self) -> None:
            super().__init__()
            self.created = False

        def execute(self, sql: str) -> None:
            if (
                "CREATE TABLE IF NOT EXISTS model_observability.control_plane.incident_actions"
                in sql
            ):
                self.created = True
            super().execute(sql)

        def execute_params(self, sql: str, params: tuple) -> None:
            if "incident_actions" in sql and not self.created:
                raise Exception("[TABLE_OR_VIEW_NOT_FOUND] incident_actions cannot be found")
            super().execute_params(sql, params)

    warehouse = _NoActionsTable()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.record_incident_action(
        model_key="fraud",
        feature_name="amount",
        metric_name="psi",
        episode_window_end="2026-01-21",
        action="acknowledge",
        actor="a@x.com",
    )

    assert warehouse.created
    assert sum("incident_actions" in sql for sql, _ in warehouse.executed_params) == 1


def test_record_incident_action_rejects_invalid_action() -> None:
    repository = ControlPlaneRepository(
        warehouse=FakeWarehouse(), table_names=TableNames("model_observability", "control_plane")
    )

    with pytest.raises(ValueError, match="Enter an assignee"):
        repository.record_incident_action(
            model_key="fraud",
            feature_name="amount",
            metric_name="psi",
            episode_window_end="2026-01-21",
            action="assign",
            actor="a@x.com",
        )


def test_get_incident_actions_returns_empty_when_table_missing() -> None:
    class _NoActionsTable(FakeWarehouse):
        def query(self, sql: str, cache: bool = False) -> pd.DataFrame:
            if "FROM model_observability.control_plane.incident_actions" in sql:
                raise Exception("[TABLE_OR_VIEW_NOT_FOUND] incident_actions cannot be found")
            return super().query(sql, cache=cache)

    repository = ControlPlaneRepository(
        warehouse=_NoActionsTable(), table_names=TableNames("model_observability", "control_plane")
    )

    assert repository.get_incident_actions() == []


def test_delete_monitor_removes_incident_actions(monkeypatch) -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("main", "control_plane")
    )
    monkeypatch.setattr(repository, "_monitor_exists", lambda model_key: True)

    repository.delete_monitor("fraud")

    assert any(
        "DELETE FROM main.control_plane.incident_actions WHERE model_key = %s" in sql
        for sql, _ in warehouse.executed_atomic_params
    )


def test_unacknowledged_incidents_view_is_not_part_of_base_setup() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.ensure_control_plane()

    assert not any("CREATE OR REPLACE VIEW" in sql for sql in warehouse.executed)


def test_ensure_unacknowledged_incidents_view_scopes_acks_to_episode() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.ensure_unacknowledged_incidents_view()

    views = [
        sql
        for sql in warehouse.executed
        if "CREATE OR REPLACE VIEW model_observability.control_plane.unacknowledged_incidents"
        in sql
    ]
    assert len(views) == 1
    assert "model_observability.control_plane.incident_actions" in views[0]
    assert "a.episode_window_end = COALESCE(e.episode_window_end, o.window_end)" in views[0]
    assert "a.action IS NULL OR a.action = 'unacknowledge'" in views[0]


def test_upsert_monitor_config_accepts_config_without_mlflow_lineage() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )
    config = MonitorConfig(
        model_key="rul_predictor_v1",
        display_name="RUL predictor",
        source_table="catalog.schema.maintenance_inference",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            feature_columns=("vibration_mm_s",),
        ),
        problem_type="regression",
        mlflow=None,  # type: ignore[arg-type]
    )

    repository.upsert_monitor_config(config)

    assert config.mlflow == MLflowLineage()
    assert any("monitor_configs" in sql for sql, _ in warehouse.executed_params)


@pytest.mark.parametrize("catalog_exists", [True, False])
def test_ensure_control_plane_creates_catalog_only_when_missing(catalog_exists: bool) -> None:
    # A full metastore rejects CREATE CATALOG IF NOT EXISTS even for an existing
    # catalog, so the statement must only run when the catalog is missing.
    warehouse = FakeWarehouse()
    warehouse.catalog_exists = catalog_exists
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.ensure_control_plane(create_catalog=True)

    created = any("CREATE CATALOG" in sql for sql in warehouse.executed)
    assert created is not catalog_exists


def test_show_pattern_literal_escapes_sql_wildcards_without_regex_backslashes() -> None:
    from model_landscape.services.control_plane import _show_pattern_literal

    assert _show_pattern_literal("model_observability") == "model_observability"
    assert _show_pattern_literal("my-catalog") == "my-catalog"
    assert _show_pattern_literal("my.table") == "my.table"
    assert _show_pattern_literal("a'b") == "a''b"
    assert _show_pattern_literal("a*b|c") == r"a\*b\|c"
    assert _show_pattern_literal(r"a\b") == r"a\\b"
    for bad in ("", "line1\nline2", "null\x00byte"):
        with pytest.raises(ValueError, match="Invalid SHOW LIKE pattern"):
            _show_pattern_literal(bad)


def test_ensure_control_plane_quotes_hyphenated_catalog_and_schema() -> None:
    class _MissingHyphenatedWarehouse(FakeWarehouse):
        def query(self, sql: str, cache: bool = False) -> pd.DataFrame:
            if sql.startswith(("SHOW CATALOGS", "SHOW SCHEMAS", "SHOW TABLES")):
                self.queries.append(sql)
                return pd.DataFrame()
            return super().query(sql, cache=cache)

    warehouse = _MissingHyphenatedWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("prod-ml-catalog", "model-obs")
    )

    repository.ensure_control_plane(create_catalog=True)

    assert "SHOW CATALOGS LIKE 'prod-ml-catalog'" in warehouse.queries
    assert "CREATE CATALOG IF NOT EXISTS `prod-ml-catalog`" in warehouse.executed
    assert "SHOW SCHEMAS IN `prod-ml-catalog` LIKE 'model-obs'" in warehouse.queries
    assert "CREATE SCHEMA IF NOT EXISTS `prod-ml-catalog`.`model-obs`" in warehouse.executed
    assert any(
        sql == "SHOW TABLES IN `prod-ml-catalog`.`model-obs` LIKE 'monitor_configs'"
        for sql in warehouse.queries
    )
    assert any(
        "CREATE TABLE IF NOT EXISTS `prod-ml-catalog`.`model-obs`.monitor_configs" in sql
        for sql in warehouse.executed
    )


def test_monitor_config_and_repository_reject_invalid_source_and_labels_tables() -> None:
    contract = InferenceContract(timestamp_col="event_ts", prediction_col="prediction")
    with pytest.raises(ValueError, match="Invalid SQL"):
        MonitorConfig(
            model_key="bad_source",
            display_name="Bad Source",
            source_table="main.demo.inference; DROP TABLE x --",
            contract=contract,
        )
    with pytest.raises(ValueError, match="Invalid SQL"):
        MonitorConfig(
            model_key="bad_labels",
            display_name="Bad Labels",
            source_table="main.demo.inference",
            labels_table="main.demo.labels; DROP TABLE x --",
            contract=contract,
        )

    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )
    forged_source = type(
        "ForgedConfig",
        (),
        {
            "source_table": "main.demo.inference; DROP TABLE x --",
            "labels_table": None,
            "labels_order_col": None,
            "contract": contract,
        },
    )()
    with pytest.raises(ValueError, match="Invalid SQL"):
        repository.upsert_monitor_config(forged_source)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid SQL"):
        repository.get_label_watermark(forged_source)  # type: ignore[arg-type]

    forged_labels = type(
        "ForgedLabelsConfig",
        (),
        {
            "source_table": "main.demo.inference",
            "labels_table": "main.demo.labels; DROP TABLE x --",
            "labels_order_col": "label_ts",
            "contract": contract,
        },
    )()
    with pytest.raises(ValueError, match="Invalid SQL"):
        repository.upsert_monitor_config(forged_labels)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid SQL"):
        repository.get_label_watermark(forged_labels)  # type: ignore[arg-type]

    empty_source = MonitorConfig(
        model_key="empty_source",
        display_name="Empty Source",
        source_table="",
        contract=contract,
    )
    with pytest.raises(ValueError, match="Invalid SQL"):
        repository.upsert_monitor_config(empty_source)
    with pytest.raises(ValueError, match="Invalid SQL"):
        repository.validate_monitor_source(empty_source)
    with pytest.raises(ValueError, match="Invalid SQL"):
        repository.get_label_watermark(empty_source)


def test_validate_monitor_source_always_runs_zero_row_select_on_source_and_labels() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.validate_monitor_source(
        _monitor_config(
            with_external_labels=True,
            model_id_value="m1",
            labels_order_col="label_timestamp",
        )
    )

    assert any("FROM catalog.schema.inference_logs WHERE 1=0" in sql for sql in warehouse.queries)
    assert any("FROM catalog.schema.labels WHERE 1=0" in sql for sql in warehouse.queries)


def test_real_warehouse_describe_table_and_control_plane_handle_hyphenated_tables() -> None:
    from model_landscape.services.warehouse import WarehouseConnection

    executed_queries: list[str] = []

    class _StubWarehouse(WarehouseConnection):
        def __init__(self) -> None:
            self._conn = None
            self._cache = {}
            self._init_runtime_state()

        def query(self, sql: str, cache: bool = False) -> pd.DataFrame:
            del cache
            executed_queries.append(sql)
            if sql.startswith("DESCRIBE TABLE"):
                return pd.DataFrame(
                    [
                        {"col_name": "event_ts", "data_type": "timestamp"},
                        {"col_name": "prediction", "data_type": "double"},
                        {"col_name": "entity_id", "data_type": "string"},
                        {"col_name": "label", "data_type": "int"},
                        {"col_name": "label_ts", "data_type": "timestamp"},
                        {"col_name": "amount", "data_type": "double"},
                        {"col_name": "source_run_id", "data_type": "string"},
                    ]
                )
            return pd.DataFrame()

        def query_params(self, sql: str, params: tuple) -> pd.DataFrame:
            del params
            executed_queries.append(sql)
            return pd.DataFrame()

        def execute(self, sql: str) -> None:
            executed_queries.append(sql)

        def execute_params(self, sql: str, params: tuple) -> None:
            del params
            executed_queries.append(sql)

    warehouse = _StubWarehouse()
    table_names = TableNames("prod-ml-catalog", "model-obs")
    repository = ControlPlaneRepository(warehouse=warehouse, table_names=table_names)

    # Control-plane describe/migration/copy must work through real WarehouseConnection.describe_table.
    cp_cols = repository._get_table_columns(table_names.monitor_configs, cache=False)
    assert "source_run_id" in cp_cols
    assert "DESCRIBE TABLE `prod-ml-catalog`.`model-obs`.monitor_configs" in executed_queries

    repository._copy_generation_rows(
        table_names.drift_metrics,
        model_key="m1",
        from_generation_id="gen-1",
        to_generation_id="gen-2",
    )
    assert "DESCRIBE TABLE `prod-ml-catalog`.`model-obs`.drift_metrics" in executed_queries

    # Hyphenated source & labels tables must be quoted in all read/profile queries.
    config = MonitorConfig(
        model_key="hyphen_model",
        display_name="Hyphen Model",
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
    repository.scan_source_table(config.source_table)
    repository.sample_bounded_rows(config.source_table, ["amount"])
    repository.sample_distinct_values(config.source_table, "entity_id")
    repository.profile_labels_mapping(
        source_table=config.source_table,
        source_join_col="entity_id",
        labels_table=config.labels_table or "",
        labels_join_col="entity_id",
        label_col="label",
        labels_order_col="label_ts",
    )
    repository.load_monitor_frame(config)
    repository.get_source_daily_label_metric_rows(config)
    repository.get_source_daily_quality_profile_rows(
        config, class_basis="actual", class_value="positive"
    )
    repository.get_source_profile(config)
    repository.get_source_date_range(config)

    quoted_source = "`prod-cat`.`ml-schema`.`inference-logs`"
    quoted_labels = "`prod-cat`.`ml-schema`.`ext-labels`"
    assert f"DESCRIBE TABLE {quoted_source}" in executed_queries
    assert f"DESCRIBE TABLE {quoted_labels}" in executed_queries
    assert all("prod-cat.ml-schema.inference-logs" not in sql for sql in executed_queries)
    assert all("prod-cat.ml-schema.ext-labels" not in sql for sql in executed_queries)


def test_append_refresh_result_incident_and_class_profile_delete_semantics() -> None:
    # Latest-window false-alarm clear deletes incident_history for window_rows and clears incidents.
    warehouse = FakeWarehouse()
    warehouse.comparison_window_rows = [
        {
            "baseline_start": "2026-01-01",
            "baseline_end": "2026-01-02",
            "window_start": "2026-01-03",
            "window_end": "2026-01-04",
        }
    ]
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )
    repository.append_refresh_result(
        "payments_risk_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            incident_history_rows=[],
            window_rows=[
                {
                    "window_id": "w-2026-01-04",
                    "model_key": "payments_risk_v1",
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
                    "model_key": "payments_risk_v1",
                    "profile_date": "2026-01-04",
                    "row_count": 100,
                    "prediction_mean": 0.5,
                    "prediction_std": 0.1,
                    "null_rates": "{}",
                    "label_row_count": 100,
                    "computed_at": "2026-01-04T21:00:00+00:00",
                }
            ],
        ),
        source_run_id="run-clear",
    )

    assert any(
        "DELETE FROM model_observability.control_plane.incident_history" in sql
        and params[-1] == "w-2026-01-04"
        for sql, params in warehouse.executed_params
    )
    assert any(
        "DELETE FROM model_observability.control_plane.incidents" in sql
        for sql, _ in warehouse.executed_params
    )
    class_quality_deletes = [
        sql
        for sql, _ in warehouse.executed_params
        if "DELETE FROM model_observability.control_plane.daily_class_quality_profiles" in sql
    ]
    assert class_quality_deletes
    assert all("class_basis" not in sql for sql in class_quality_deletes)

    # Pure interior-gap heal (window_end < persisted latest) must NOT clear incidents.
    gap_warehouse = FakeWarehouse()
    gap_warehouse.comparison_window_rows = [
        {
            "baseline_start": "2026-01-07",
            "baseline_end": "2026-01-08",
            "window_start": "2026-01-09",
            "window_end": "2026-01-10",
        }
    ]
    gap_repo = ControlPlaneRepository(
        warehouse=gap_warehouse, table_names=TableNames("model_observability", "control_plane")
    )
    gap_repo.append_refresh_result(
        "payments_risk_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            incident_history_rows=[],
            window_rows=[
                {
                    "window_id": "w-2026-01-06",
                    "model_key": "payments_risk_v1",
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
        source_run_id="run-gap",
    )

    assert not any(
        "DELETE FROM model_observability.control_plane.incidents" in sql
        for sql, _ in gap_warehouse.executed_params
    )


def _assert_valid_sql_params(sql: str, params: tuple) -> None:
    from model_landscape.services.warehouse import WarehouseConnection

    warehouse = WarehouseConnection.__new__(WarehouseConnection)
    resolved_sql, resolved_params = warehouse._resolve_params(sql, params)
    assert len(resolved_params) == len(params)
    assert "%s" not in resolved_sql


def test_upsert_monitor_runtime_state_uses_atomic_merge_without_delete() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.upsert_monitor_runtime_state(
        MonitorRuntimeState(
            model_key="payments_risk_v1",
            bootstrap_status="completed",
            last_drift_refresh_at="2026-01-20T00:00:00+00:00",
            next_drift_due_at="2026-01-20T06:00:00+00:00",
            last_label_watermark="2026-01-20T00:00:00|10",
            last_run_status="completed",
            consecutive_failures=0,
        )
    )

    assert len(warehouse.executed_params) == 1
    sql, params = warehouse.executed_params[0]
    _assert_valid_sql_params(sql, params)
    assert "MERGE INTO model_observability.control_plane.monitor_runtime_state AS target" in sql
    assert "WHEN MATCHED THEN UPDATE SET" in sql
    assert "WHEN NOT MATCHED THEN INSERT" in sql
    assert not any(
        "DELETE FROM model_observability.control_plane.monitor_runtime_state" in stmt
        for stmt, _ in warehouse.executed_params
    )
    assert params[0] == "payments_risk_v1"
    assert params[1] == "completed"
    assert params[6] == "2026-01-20T00:00:00|10"


def test_prune_published_generations_preserves_running_and_newer_published_runs() -> None:
    class _PruneWarehouse(FakeWarehouse):
        def query_params(self, sql: str, params: tuple) -> pd.DataFrame:
            self.query_param_calls.append((sql, params))
            if "SELECT generation_id" in sql and "refresh_runs" in sql:
                return pd.DataFrame(
                    [
                        {
                            "generation_id": "gen-latest",
                            "published_at": "2026-01-21T00:05:00+00:00",
                        },
                        {
                            "generation_id": "gen-prev",
                            "published_at": "2026-01-20T00:05:00+00:00",
                        },
                    ]
                )
            if "SELECT DISTINCT run_id" in sql and "status = 'running'" in sql:
                return pd.DataFrame([{"run_id": "run-in-flight"}])
            return super().query_params(sql, params)

    warehouse = _PruneWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.prune_published_generations("payments_risk_v1", keep=0)

    gen_queries = [
        (sql, params)
        for sql, params in warehouse.query_param_calls
        if "SELECT generation_id" in sql
    ]
    assert gen_queries
    assert "LIMIT 1" in gen_queries[0][0]
    assert "CAST(published_at AS STRING) AS published_at" in gen_queries[0][0]
    for sql, params in warehouse.query_param_calls:
        _assert_valid_sql_params(sql, params)

    delete_calls = [
        (sql, params)
        for sql, params in warehouse.executed_params
        if "DELETE FROM model_observability.control_plane." in sql
    ]
    assert len(delete_calls) == len(
        repository._generation_scoped_tables(include_quality_metrics=True)
    )
    for sql, params in delete_calls:
        _assert_valid_sql_params(sql, params)
        assert "active_runs.status = 'running'" in sql
        assert "active_runs.run_id = _t.source_run_id" in sql
        assert "= COALESCE(_t.source_run_id" not in sql
        assert "newer_published.published_at >= CAST(%s AS TIMESTAMP)" in sql
        assert "newer_published.generation_id = _t.source_run_id" in sql
        assert "gen-latest" in params
        assert "gen-prev" not in params
        assert "run-in-flight" in params
        assert "2026-01-21T00:05:00+00:00" in params

    warehouse.executed_params.clear()
    repository.prune_published_generations("payments_risk_v1", keep=2)
    keep2_sql, keep2_params = warehouse.executed_params[0]
    _assert_valid_sql_params(keep2_sql, keep2_params)
    assert "gen-latest" in keep2_params
    assert "gen-prev" in keep2_params
    assert "2026-01-20T00:05:00+00:00" in keep2_params


def test_staged_writes_do_not_sync_read_model_until_complete_refresh_run_publishes() -> None:
    warehouse = FakeWarehouse()
    read_model = FakeReadModel()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
        read_model=read_model,
    )
    empty_result = RefreshResult(
        drift_rows=[],
        quality_rows=[],
        performance_rows=[],
        incident_rows=[],
    )
    failed_run_id = repository.start_refresh_run(
        model_key="payments_risk_v1",
        requested_mode="auto",
        run_kind="backfill",
        scope="bootstrap",
        run_id="gen-failed",
    )
    published_run_id = repository.start_refresh_run(
        model_key="payments_risk_v1",
        requested_mode="auto",
        run_kind="backfill",
        scope="bootstrap",
        run_id="gen-staged",
    )

    repository.replace_all_refresh_results(
        "payments_risk_v1", empty_result, source_run_id=published_run_id
    )
    repository.append_refresh_result(
        "payments_risk_v1", empty_result, source_run_id=published_run_id
    )
    assert read_model.synced == []

    failed_confirmed = repository.complete_refresh_run(
        failed_run_id,
        status="failed",
        error_message="boom",
    )
    assert failed_confirmed is True
    assert read_model.synced == []

    # Publishing an already-failed run must not confirm or sync.
    assert (
        repository.complete_refresh_run(
            failed_run_id,
            status="completed",
            generation_id=failed_run_id,
            publish=True,
        )
        is False
    )
    assert read_model.synced == []

    assert (
        repository.complete_refresh_run(
            published_run_id,
            status="completed",
            generation_id=published_run_id,
            publish=True,
        )
        is True
    )
    assert len(read_model.synced) == 1

    # Direct non-staged legacy call (source_run_id=None) still syncs immediately.
    repository.replace_refresh_result("payments_risk_v1", empty_result)
    assert len(read_model.synced) == 2


def test_complete_refresh_run_isolates_read_model_sync_failure() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )
    sync_attempts = 0

    def _boom() -> None:
        nonlocal sync_attempts
        sync_attempts += 1
        raise RuntimeError("lakebase connection reset")

    repository._sync_read_model = _boom  # type: ignore[method-assign]
    repository.start_refresh_run(
        model_key="payments_risk_v1",
        requested_mode="auto",
        run_kind="backfill",
        scope="bootstrap",
        run_id="run-1",
    )

    confirmed = repository.complete_refresh_run(
        "run-1",
        status="completed",
        generation_id="run-1",
        publish=True,
    )

    assert confirmed is True
    assert sync_attempts == 1
    sql, params = warehouse.executed_params[-1]
    _assert_valid_sql_params(sql, params)
    assert "UPDATE model_observability.control_plane.refresh_runs" in sql
    assert "AND status = 'running'" in sql
    assert params[0] == "completed"
    assert params[-1] == "run-1"


def test_has_running_refresh_run_checks_all_scopes() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    assert repository.has_running_refresh_run("payments_risk_v1") is True
    sql, params = warehouse.query_param_calls[-1]
    _assert_valid_sql_params(sql, params)
    assert "scope = %s" not in sql
    assert "status IN (%s)" in sql
    assert params == ("payments_risk_v1", "running")


def test_refresh_runs_ddl_and_migrations_include_stage_timing_columns() -> None:
    from model_landscape.services.schema import ddl, refresh_run_migration_columns

    timing_columns = (
        "source_metadata_ms",
        "daily_profiles_ms",
        "derivation_ms",
        "persistence_ms",
        "total_duration_ms",
    )
    migrations = refresh_run_migration_columns()
    refresh_runs_ddl = ddl(TableNames("model_observability", "control_plane"))["refresh_runs"]

    for column in timing_columns:
        assert migrations[column] == "BIGINT"
        assert f"{column} BIGINT" in refresh_runs_ddl

    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    repository.ensure_control_plane()

    for column in timing_columns:
        assert any(
            "ALTER TABLE model_observability.control_plane.refresh_runs" in sql
            and f"ADD COLUMNS ({column} BIGINT)" in sql
            for sql in warehouse.executed
        )


def test_complete_refresh_run_persists_stage_timings_and_normalizes_reads() -> None:
    class _RecentRunsWarehouse(FakeWarehouse):
        def query_params(self, sql: str, params: tuple) -> pd.DataFrame:
            if "SELECT *" in sql and "FROM model_observability.control_plane.refresh_runs" in sql:
                return pd.DataFrame(
                    [
                        {
                            "run_id": "run-timed",
                            "model_key": params[0],
                            "scope": "bootstrap",
                            "status": "completed",
                            "started_at": "2026-01-21T10:00:00+00:00",
                            "completed_at": "2026-01-21T10:00:06+00:00",
                            "source_metadata_ms": 1200.0,
                            "daily_profiles_ms": 3400.0,
                            "derivation_ms": 800.0,
                            "persistence_ms": 600.0,
                            "total_duration_ms": 6000.0,
                        },
                        {
                            "run_id": "run-legacy",
                            "model_key": params[0],
                            "scope": "drift_quality",
                            "status": "completed",
                            "started_at": "2026-01-20T10:00:00+00:00",
                            "completed_at": "2026-01-20T10:01:00+00:00",
                            "source_metadata_ms": float("nan"),
                            "daily_profiles_ms": float("nan"),
                            "derivation_ms": float("nan"),
                            "persistence_ms": float("nan"),
                            "total_duration_ms": float("nan"),
                        },
                    ]
                )
            return super().query_params(sql, params)

    warehouse = _RecentRunsWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    run_id = repository.start_refresh_run(
        model_key="payments_risk_v1",
        requested_mode="auto",
        run_kind="backfill",
        scope="bootstrap",
    )
    start_sql, start_params = warehouse.executed_params[-1]
    _assert_valid_sql_params(start_sql, start_params)
    assert "source_metadata_ms" in start_sql
    assert "total_duration_ms" in start_sql

    repository.complete_refresh_run(
        run_id,
        status="completed",
        window_count=3,
        drift_row_count=12,
        quality_row_count=1,
        performance_row_count=4,
        incident_row_count=0,
        generation_id=run_id,
        publish=True,
        source_metadata_ms=1200,
        daily_profiles_ms=3400,
        derivation_ms=800,
        persistence_ms=600,
        total_duration_ms=6000,
    )
    complete_sql, complete_params = warehouse.executed_params[-1]
    _assert_valid_sql_params(complete_sql, complete_params)
    assert "source_metadata_ms = CAST(%s AS BIGINT)" in complete_sql
    assert "daily_profiles_ms = CAST(%s AS BIGINT)" in complete_sql
    assert "derivation_ms = CAST(%s AS BIGINT)" in complete_sql
    assert "persistence_ms = CAST(%s AS BIGINT)" in complete_sql
    assert "total_duration_ms = CAST(%s AS BIGINT)" in complete_sql
    assert complete_params[7:12] == (1200, 3400, 800, 600, 6000)

    recent_runs = repository.get_recent_refresh_runs("payments_risk_v1", limit=10)
    assert len(recent_runs) == 2
    assert recent_runs[0]["source_metadata_ms"] == 1200
    assert isinstance(recent_runs[0]["source_metadata_ms"], int)
    assert recent_runs[0]["daily_profiles_ms"] == 3400
    assert recent_runs[0]["derivation_ms"] == 800
    assert recent_runs[0]["persistence_ms"] == 600
    assert recent_runs[0]["total_duration_ms"] == 6000
    assert recent_runs[1]["source_metadata_ms"] is None
    assert recent_runs[1]["total_duration_ms"] is None

    # Nullable Arrow/Int64 pd.NA, pd.NaT, np.bool_, and explicit 0 values must normalize safely.
    import numpy as np

    from model_landscape.services.control_plane import _as_optional_int, _normalize_refresh_run_row

    assert _as_optional_int(pd.NA) is None
    assert _as_optional_int(pd.NaT) is None
    assert _as_optional_int(np.bool_(True)) is None
    assert _as_optional_int(True) is None
    assert _as_optional_int(0) == 0
    assert _as_optional_int("  ") is None
    normalized = _normalize_refresh_run_row(
        {
            "source_metadata_ms": 0,
            "daily_profiles_ms": pd.NA,
            "derivation_ms": pd.NaT,
            "persistence_ms": np.bool_(False),
            "total_duration_ms": 42,
        }
    )
    assert normalized == {
        "source_metadata_ms": 0,
        "daily_profiles_ms": None,
        "derivation_ms": None,
        "persistence_ms": None,
        "total_duration_ms": 42,
    }

    # Explicit 0 stage timings must persist as 0 rather than NULL.
    repository.complete_refresh_run(
        run_id,
        status="completed",
        source_metadata_ms=0,
        daily_profiles_ms=None,
        derivation_ms=0,
        persistence_ms=0,
        total_duration_ms=0,
    )
    zero_sql, zero_params = warehouse.executed_params[-1]
    _assert_valid_sql_params(zero_sql, zero_params)
    assert zero_params[7:12] == (0, None, 0, 0, 0)


def test_refresh_runner_persists_stage_timings_through_control_plane_to_diagnostics(
    monkeypatch,
) -> None:
    from model_landscape.services.refresh_diagnostics import build_refresh_diagnostics

    start = datetime(2026, 1, 1)
    source_rows: list[dict[str, object]] = []
    for day in range(16):
        for offset in range(2):
            source_rows.append(
                {
                    "event_ts": start + timedelta(days=day, hours=offset),
                    "model_id": "m1",
                    "prediction": 0.2 if day < 8 else 0.8,
                    "label": 0 if day < 8 else 1,
                    "entity_id": f"entity-{day}-{offset}",
                    "amount": float(10 + day + offset),
                    "segment": "a" if offset == 0 else "b",
                }
            )
    source_frame = pd.DataFrame(source_rows)

    class _TimingPersistenceWarehouse(FakeWarehouse):
        def __init__(self) -> None:
            super().__init__()
            self.refresh_runs: dict[str, dict[str, object]] = {}
            self.run_order: list[str] = []

        def execute_params(self, sql: str, params: tuple) -> None:
            _assert_valid_sql_params(sql, params)
            super().execute_params(sql, params)
            if "INSERT INTO model_observability.control_plane.refresh_runs" in sql:
                run_id = str(params[0])
                self.refresh_runs[run_id] = {
                    "run_id": run_id,
                    "model_key": params[1],
                    "scope": params[4],
                    "status": params[5],
                    "started_at": params[6],
                    "completed_at": None,
                    "rows_scanned": params[17],
                    "label_rows_scanned": params[18],
                    "source_metadata_ms": None,
                    "daily_profiles_ms": None,
                    "derivation_ms": None,
                    "persistence_ms": None,
                    "total_duration_ms": None,
                    "error_message": "",
                    "generation_id": "",
                    "published_at": None,
                }
                self.run_order.append(run_id)
            elif "UPDATE model_observability.control_plane.refresh_runs" in sql:
                if "source_metadata_ms = CAST(%s AS BIGINT)" in sql:
                    run_id = str(params[15])
                    row = self.refresh_runs[run_id]
                    row["status"] = params[0]
                    row["completed_at"] = params[1]
                    row["source_metadata_ms"] = params[7]
                    row["daily_profiles_ms"] = params[8]
                    row["derivation_ms"] = params[9]
                    row["persistence_ms"] = params[10]
                    row["total_duration_ms"] = params[11]
                    row["error_message"] = params[12]
                    row["generation_id"] = params[13]
                    row["published_at"] = params[14]
                elif "data_min_date = CAST(%s AS DATE)" in sql:
                    run_id = str(params[6])
                    row = self.refresh_runs[run_id]
                    row["rows_scanned"] = params[4]
                    row["label_rows_scanned"] = params[5]

        def _route_source_query(self, sql: str) -> pd.DataFrame | None:
            if "COUNT(*) AS total_rows" in sql and "FROM catalog.schema.inference_logs s" in sql:
                return pd.DataFrame(
                    [
                        {
                            "total_rows": len(source_frame),
                            "min_ts": "2026-01-01T00:00:00",
                            "max_ts": "2026-01-16T00:00:00",
                            "prediction_mean": 0.5,
                            "prediction_std": 0.3,
                            "label_row_count": len(source_frame),
                        }
                    ]
                )
            if "CAST(MIN(" in sql and "FROM catalog.schema.inference_logs" in sql:
                return pd.DataFrame(
                    [{"min_ts": "2026-01-01T00:00:00", "max_ts": "2026-01-16T00:00:00"}]
                )
            if "model_landscape_sample_rank" in sql:
                return source_frame.copy()
            return None

        def query(self, sql: str, cache: bool = False) -> pd.DataFrame:
            routed = self._route_source_query(sql)
            if routed is not None:
                return routed
            return super().query(sql, cache=cache)

        def query_params(self, sql: str, params: tuple) -> pd.DataFrame:
            _assert_valid_sql_params(sql, params)
            if "FROM model_observability.control_plane.refresh_runs" in sql:
                if "status = 'running'" in sql and "completed_at IS NULL" in sql:
                    return pd.DataFrame()
                if "SELECT DISTINCT run_id" in sql and "status = 'running'" in sql:
                    return pd.DataFrame(columns=["run_id"])
                if "status IN (%s)" in sql:
                    running = [
                        self.refresh_runs[run_id]
                        for run_id in reversed(self.run_order)
                        if self.refresh_runs[run_id]["status"] == "running"
                    ]
                    return pd.DataFrame(running)
                if "SELECT generation_id" in sql:
                    published = [
                        {
                            "generation_id": self.refresh_runs[run_id]["generation_id"],
                            "published_at": self.refresh_runs[run_id]["published_at"],
                        }
                        for run_id in reversed(self.run_order)
                        if self.refresh_runs[run_id]["published_at"]
                    ]
                    return pd.DataFrame(published, columns=["generation_id", "published_at"])
                return pd.DataFrame(
                    [self.refresh_runs[run_id] for run_id in reversed(self.run_order)]
                )
            if "FROM model_observability.control_plane.daily_quality_profiles" in sql:
                return pd.DataFrame()
            routed = self._route_source_query(sql)
            if routed is not None:
                return routed
            return super().query_params(sql, params)

    ticks = iter(
        [
            0.0,
            0.5,
            4.5,
            5.5,
            6.0,
            10.0,
            10.5,
            14.5,
            15.5,
            16.0,
            20.0,
            20.5,
            24.5,
            25.5,
            26.0,
        ]
    )
    monkeypatch.setattr(refresh_runner_module, "_monotonic", lambda: next(ticks))
    warehouse = _TimingPersistenceWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )

    for _ in range(3):
        batch = run_refresh_cycle(repository, model_key="payments_risk_v1", scope="bootstrap")
        assert batch.succeeded_models == 1

    recent_runs = repository.get_recent_refresh_runs("payments_risk_v1", limit=10)
    assert len(recent_runs) == 3
    for run in recent_runs:
        assert run["source_metadata_ms"] == 500
        assert run["daily_profiles_ms"] == 4000
        assert run["derivation_ms"] == 1000
        assert run["persistence_ms"] == 500
        assert run["total_duration_ms"] == 6000

    diagnostics = build_refresh_diagnostics(recent_runs)
    assert diagnostics["state"] == "ready"
    assert diagnostics["summary"]["success_rate_pct"] == 100.0
    assert diagnostics["summary"]["median_duration_ms"] == 6000
    assert diagnostics["summary"]["dominant_bottleneck"] == "Daily Profiles Bound"
    assert diagnostics["recent_runs"][0]["bottleneck_category"] == "daily_profiles_bound"


class _SQLiteWarehouse(FakeWarehouse):
    """Real SQLite-backed warehouse test double for refresh_runs and monitor_runtime_state."""

    def __init__(self, *, allow_duplicate_runtime_rows: bool = False) -> None:
        super().__init__()
        self._lock = Lock()
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.execute(
            """
            CREATE TABLE refresh_runs (
                run_id TEXT PRIMARY KEY,
                model_key TEXT,
                requested_mode TEXT,
                run_kind TEXT,
                scope TEXT,
                status TEXT,
                started_at TEXT,
                scheduled_at TEXT,
                completed_at TEXT,
                window_count INTEGER,
                data_min_date TEXT,
                data_max_date TEXT,
                range_start TEXT,
                range_end TEXT,
                drift_row_count INTEGER,
                quality_row_count INTEGER,
                performance_row_count INTEGER,
                incident_row_count INTEGER,
                rows_scanned INTEGER,
                label_rows_scanned INTEGER,
                source_metadata_ms INTEGER,
                daily_profiles_ms INTEGER,
                derivation_ms INTEGER,
                persistence_ms INTEGER,
                total_duration_ms INTEGER,
                error_message TEXT,
                generation_id TEXT,
                published_at TEXT
            )
            """
        )
        key_constraint = "" if allow_duplicate_runtime_rows else " PRIMARY KEY"
        self.conn.execute(
            f"""
            CREATE TABLE monitor_runtime_state (
                model_key TEXT{key_constraint},
                bootstrap_status TEXT,
                last_drift_refresh_at TEXT,
                last_performance_refresh_at TEXT,
                next_drift_due_at TEXT,
                next_performance_due_at TEXT,
                last_label_watermark TEXT,
                last_run_status TEXT,
                last_run_error TEXT,
                last_run_started_at TEXT,
                last_run_completed_at TEXT,
                backoff_until TEXT,
                consecutive_failures INTEGER,
                owner_run_id TEXT,
                owner_revision INTEGER,
                lease_expires_at TEXT
            )
            """
        )
        self.conn.commit()

    def _translate_to_sqlite(self, sql: str) -> str:
        translated = sql.replace("model_observability.control_plane.", "")
        translated = re.sub(r"CAST\(\s*NULL\s+AS\s+[A-Z]+\s*\)", "NULL", translated)
        translated = re.sub(r"CAST\(\s*%s\s+AS\s+(?:TIMESTAMP|DATE)\s*\)", "?", translated)
        translated = re.sub(r"CAST\(\s*%s\s+AS\s+BIGINT\s*\)", "CAST(? AS INTEGER)", translated)
        translated = re.sub(r"CAST\(\s*%s\s+AS\s+STRING\s*\)", "CAST(? AS TEXT)", translated)
        return translated.replace("%s", "?")

    def execute_params(self, sql: str, params: tuple) -> None:
        _assert_valid_sql_params(sql, params)
        self.executed_params.append((sql, params))
        if "model_observability.control_plane.refresh_runs" in sql:
            sqlite_sql = self._translate_to_sqlite(sql)
            with self._lock:
                self.conn.execute(sqlite_sql, params)
                self.conn.commit()
            return
        if "model_observability.control_plane.monitor_runtime_state" in sql:
            with self._lock:
                if "MERGE INTO" in sql:
                    if "COALESCE(target.owner_revision, 0) + 1" in sql:
                        model_key, run_id, expires_iso, now_iso = params
                        exists = self.conn.execute(
                            "SELECT 1 FROM monitor_runtime_state WHERE model_key = ?",
                            (model_key,),
                        ).fetchone()
                        if exists is not None:
                            self.conn.execute(
                                """
                                UPDATE monitor_runtime_state
                                SET
                                    owner_run_id = ?,
                                    owner_revision = COALESCE(owner_revision, 0) + 1,
                                    lease_expires_at = ?
                                WHERE model_key = ?
                                  AND (
                                      owner_run_id IS NULL
                                      OR owner_run_id = ''
                                      OR owner_run_id = ?
                                      OR lease_expires_at IS NULL
                                      OR lease_expires_at <= ?
                                  )
                                """,
                                (run_id, expires_iso, model_key, run_id, now_iso),
                            )
                        else:
                            self.conn.execute(
                                """
                                INSERT INTO monitor_runtime_state (
                                    model_key,
                                    bootstrap_status,
                                    consecutive_failures,
                                    owner_run_id,
                                    owner_revision,
                                    lease_expires_at
                                ) VALUES (?, 'pending', 0, ?, 1, ?)
                                """,
                                (model_key, run_id, expires_iso),
                            )
                    else:
                        exists = self.conn.execute(
                            "SELECT 1 FROM monitor_runtime_state WHERE model_key = ?",
                            (params[0],),
                        ).fetchone()
                        if exists is not None:
                            self.conn.execute(
                                """
                                UPDATE monitor_runtime_state
                                SET
                                    bootstrap_status = ?,
                                    last_drift_refresh_at = ?,
                                    last_performance_refresh_at = ?,
                                    next_drift_due_at = ?,
                                    next_performance_due_at = ?,
                                    last_label_watermark = ?,
                                    last_run_status = ?,
                                    last_run_error = ?,
                                    last_run_started_at = ?,
                                    last_run_completed_at = ?,
                                    backoff_until = ?,
                                    consecutive_failures = ?
                                WHERE model_key = ?
                                """,
                                (*params[1:13], params[0]),
                            )
                        else:
                            self.conn.execute(
                                """
                                INSERT INTO monitor_runtime_state (
                                    model_key, bootstrap_status,
                                    last_drift_refresh_at, last_performance_refresh_at,
                                    next_drift_due_at, next_performance_due_at,
                                    last_label_watermark, last_run_status, last_run_error,
                                    last_run_started_at, last_run_completed_at,
                                    backoff_until, consecutive_failures
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                params[:13],
                            )
                else:
                    sqlite_sql = self._translate_to_sqlite(sql)
                    self.conn.execute(sqlite_sql, params)
                self.conn.commit()
            return
        super().execute_params(sql, params)

    def query_params(self, sql: str, params: tuple) -> pd.DataFrame:
        _assert_valid_sql_params(sql, params)
        self.query_param_calls.append((sql, params))
        if (
            "FROM model_observability.control_plane.refresh_runs" in sql
            or "FROM model_observability.control_plane.monitor_runtime_state" in sql
        ):
            sqlite_sql = self._translate_to_sqlite(sql)
            with self._lock:
                cursor = self.conn.execute(sqlite_sql, params)
                columns = [desc[0] for desc in cursor.description] if cursor.description else []
                rows = cursor.fetchall()
            return pd.DataFrame(rows, columns=columns)
        return super().query_params(sql, params)


def test_complete_refresh_run_sqlite_verified_publication_and_race_outcomes() -> None:
    warehouse = _SQLiteWarehouse()
    read_model = FakeReadModel()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
        read_model=read_model,
    )

    # 1. Normal publication on a running row succeeds and syncs read model.
    run_ok = repository.start_refresh_run(
        model_key="payments_risk_v1",
        requested_mode="auto",
        run_kind="backfill",
        scope="bootstrap",
        run_id="run-ok",
    )
    assert (
        repository.complete_refresh_run(
            run_ok,
            status="completed",
            generation_id="gen-ok",
            publish=True,
        )
        is True
    )
    assert len(read_model.synced) == 1
    persisted_ok = warehouse.conn.execute(
        "SELECT status, generation_id, published_at FROM refresh_runs WHERE run_id = ?",
        (run_ok,),
    ).fetchone()
    assert persisted_ok is not None
    assert persisted_ok[0] == "completed"
    assert persisted_ok[1] == "gen-ok"
    assert persisted_ok[2]

    # 2. Lost confirmation / idempotent retry on same generation still confirms True.
    assert (
        repository.complete_refresh_run(
            run_ok,
            status="completed",
            generation_id="gen-ok",
            publish=True,
        )
        is True
    )
    assert len(read_model.synced) == 2

    # 3. Conflicting generation already published returns False and does not sync.
    assert (
        repository.complete_refresh_run(
            run_ok,
            status="completed",
            generation_id="gen-other",
            publish=True,
        )
        is False
    )
    assert len(read_model.synced) == 2

    # 4. Run already marked failed affects 0 rows on publish -> returns False and does not sync.
    run_failed = repository.start_refresh_run(
        model_key="payments_risk_v1",
        requested_mode="auto",
        run_kind="backfill",
        scope="bootstrap",
        run_id="run-already-failed",
    )
    assert (
        repository.complete_refresh_run(
            run_failed,
            status="failed",
            error_message="Marked failed after exceeding stale-run timeout.",
        )
        is True
    )
    assert (
        repository.complete_refresh_run(
            run_failed,
            status="completed",
            generation_id="gen-late",
            publish=True,
        )
        is False
    )
    assert len(read_model.synced) == 2
    persisted_failed = warehouse.conn.execute(
        "SELECT status, generation_id, published_at FROM refresh_runs WHERE run_id = ?",
        (run_failed,),
    ).fetchone()
    assert persisted_failed == ("failed", "", None)

    # 5. Missing run_id returns False and does not sync.
    assert (
        repository.complete_refresh_run(
            "run-missing",
            status="completed",
            generation_id="gen-missing",
            publish=True,
        )
        is False
    )
    assert len(read_model.synced) == 2


def test_stale_run_reconciliation_sqlite_loses_race_against_completed_run() -> None:
    from model_landscape.services.refresh_runner import _reconcile_stale_running_runs

    warehouse = _SQLiteWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )
    now = pd.Timestamp("2026-01-20T12:00:00+00:00")
    started_at = "2026-01-20T04:00:00+00:00"
    run_id = repository.start_refresh_run(
        model_key="payments_risk_v1",
        requested_mode="auto",
        run_kind="incremental",
        scope="drift_quality",
        run_id="run-raced",
    )
    warehouse.conn.execute(
        "UPDATE refresh_runs SET started_at = ? WHERE run_id = ?",
        (started_at, run_id),
    )
    warehouse.conn.commit()
    repository.upsert_monitor_runtime_state(
        MonitorRuntimeState(
            model_key="payments_risk_v1",
            bootstrap_status="completed",
            last_run_status="running",
            last_run_started_at=started_at,
            consecutive_failures=0,
        )
    )

    # Capture stale rows while still running, then complete the run before reconciliation finishes.
    stale_rows = repository.get_stale_running_refresh_runs("2026-01-20T11:00:00+00:00")
    assert [row["run_id"] for row in stale_rows] == [run_id]

    assert (
        repository.complete_refresh_run(
            run_id,
            status="completed",
            generation_id=run_id,
            publish=True,
        )
        is True
    )
    repository.upsert_monitor_runtime_state(
        MonitorRuntimeState(
            model_key="payments_risk_v1",
            bootstrap_status="completed",
            last_run_status="completed",
            last_run_started_at=started_at,
            last_run_completed_at="2026-01-20T11:59:59+00:00",
            consecutive_failures=0,
        )
    )

    # Reconciling with the previously fetched stale snapshot must see complete_refresh_run -> False
    # and leave both refresh_runs and monitor_runtime_state intact.
    def _stale_snapshot(_started_before: str) -> list[dict[str, object]]:
        return list(stale_rows)

    repository.get_stale_running_refresh_runs = _stale_snapshot  # type: ignore[method-assign]
    _reconcile_stale_running_runs(repository, now)

    persisted_run = warehouse.conn.execute(
        "SELECT status, generation_id, published_at FROM refresh_runs WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    assert persisted_run is not None
    assert persisted_run[0] == "completed"
    assert persisted_run[1] == run_id
    assert persisted_run[2]
    runtime_state = repository.get_monitor_runtime_state("payments_risk_v1")
    assert runtime_state is not None
    assert runtime_state.last_run_status == "completed"
    assert runtime_state.consecutive_failures == 0
    assert runtime_state.backoff_until is None


def test_monitor_runtime_state_ddl_and_migrations_include_lease_columns() -> None:
    from model_landscape.services.schema import ddl, runtime_state_migration_columns

    expected_lease_columns = {
        "owner_run_id": "STRING",
        "owner_revision": "BIGINT",
        "lease_expires_at": "TIMESTAMP",
    }
    migrations = runtime_state_migration_columns()
    runtime_ddl = ddl(TableNames("model_observability", "control_plane"))["monitor_runtime_state"]
    for column, data_type in expected_lease_columns.items():
        assert migrations[column] == data_type
        assert f"{column} {data_type}" in runtime_ddl

    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse, table_names=TableNames("model_observability", "control_plane")
    )
    repository.ensure_control_plane()

    for column, data_type in expected_lease_columns.items():
        assert any(
            "ALTER TABLE model_observability.control_plane.monitor_runtime_state" in sql
            and f"ADD COLUMNS ({column} {data_type})" in sql
            for sql in warehouse.executed
        )


def test_refresh_lease_lifecycle_expiry_takeover_and_runtime_state_fencing_sqlite() -> None:
    warehouse = _SQLiteWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )
    t0 = "2026-01-20T12:00:00+00:00"
    t_mid = "2026-01-20T12:00:30+00:00"
    t_expired = "2026-01-20T12:02:00+00:00"
    t_after = "2026-01-20T12:02:30+00:00"

    # Worker 1 acquires lease on a model with no existing monitor_runtime_state row.
    rev1 = repository.acquire_refresh_lease(
        model_key="payments_risk_v1",
        run_id="run-1",
        lease_seconds=60,
        now=t0,
    )
    assert rev1 == 1
    assert (
        repository.verify_refresh_lease(
            model_key="payments_risk_v1",
            run_id="run-1",
            owner_revision=1,
            now=t_mid,
        )
        is True
    )

    # Worker 2 cannot steal an active, unexpired lease.
    assert (
        repository.acquire_refresh_lease(
            model_key="payments_risk_v1",
            run_id="run-2",
            lease_seconds=60,
            now=t_mid,
        )
        is None
    )

    # Worker 1's fenced runtime-state upsert succeeds and preserves lease columns.
    repository.upsert_monitor_runtime_state(
        MonitorRuntimeState(
            model_key="payments_risk_v1",
            bootstrap_status="pending",
            last_run_status="running",
            last_run_started_at=t0,
        ),
        expected_owner_run_id="run-1",
        expected_owner_revision=1,
    )
    assert (
        repository.verify_refresh_lease(
            model_key="payments_risk_v1",
            run_id="run-1",
            owner_revision=1,
            now=t_mid,
        )
        is True
    )

    # Once lease expires, Worker 1 fails verification and Worker 2 takes over at revision 2.
    assert (
        repository.verify_refresh_lease(
            model_key="payments_risk_v1",
            run_id="run-1",
            owner_revision=1,
            now=t_expired,
        )
        is False
    )
    rev2 = repository.acquire_refresh_lease(
        model_key="payments_risk_v1",
        run_id="run-2",
        lease_seconds=60,
        now=t_expired,
    )
    assert rev2 == 2
    assert (
        repository.verify_refresh_lease(
            model_key="payments_risk_v1",
            run_id="run-2",
            owner_revision=2,
            now=t_after,
        )
        is True
    )
    assert (
        repository.verify_refresh_lease(
            model_key="payments_risk_v1",
            run_id="run-1",
            owner_revision=1,
            now=t_after,
        )
        is False
    )

    # Worker 2 writes its state; stale Worker 1 cannot clobber runtime state or release lease.
    repository.upsert_monitor_runtime_state(
        MonitorRuntimeState(
            model_key="payments_risk_v1",
            bootstrap_status="completed",
            last_run_status="completed",
            last_run_started_at=t_expired,
            last_run_completed_at=t_after,
            consecutive_failures=0,
        ),
        expected_owner_run_id="run-2",
        expected_owner_revision=2,
    )
    repository.upsert_monitor_runtime_state(
        MonitorRuntimeState(
            model_key="payments_risk_v1",
            bootstrap_status="pending",
            last_run_status="failed",
            last_run_error="stale worker 1 failure",
            consecutive_failures=1,
        ),
        expected_owner_run_id="run-1",
        expected_owner_revision=1,
    )
    repository.release_refresh_lease(
        model_key="payments_risk_v1",
        run_id="run-1",
        owner_revision=1,
    )
    assert (
        repository.verify_refresh_lease(
            model_key="payments_risk_v1",
            run_id="run-2",
            owner_revision=2,
            now=t_after,
        )
        is True
    )
    state_after_stale = repository.get_monitor_runtime_state("payments_risk_v1")
    assert state_after_stale is not None
    assert state_after_stale.last_run_status == "completed"
    assert state_after_stale.bootstrap_status == "completed"

    # Worker 2 releases its lease cleanly; release bumps revision to 3 so prior workers stay fenced.
    repository.release_refresh_lease(
        model_key="payments_risk_v1",
        run_id="run-2",
        owner_revision=2,
    )
    assert (
        repository.verify_refresh_lease(
            model_key="payments_risk_v1",
            run_id="run-2",
            owner_revision=2,
            now=t_after,
        )
        is False
    )
    repository.upsert_monitor_runtime_state(
        MonitorRuntimeState(
            model_key="payments_risk_v1",
            bootstrap_status="pending",
            last_run_status="failed",
            last_run_error="late post-release clobber attempt",
            consecutive_failures=1,
        ),
        expected_owner_run_id="run-1",
        expected_owner_revision=1,
    )
    state_after_release = repository.get_monitor_runtime_state("payments_risk_v1")
    assert state_after_release is not None
    assert state_after_release.last_run_status == "completed"

    # Next Worker 3 acquires lease at revision 4 (strictly monotonic past released revision 3).
    rev3 = repository.acquire_refresh_lease(
        model_key="payments_risk_v1",
        run_id="run-3",
        lease_seconds=60,
        now=t_after,
    )
    assert rev3 == 4


def test_stale_run_cleanup_bumps_revision_and_fences_late_worker_runtime_state() -> None:
    from model_landscape.services.refresh_runner import _reconcile_stale_running_runs

    warehouse = _SQLiteWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )
    started_at = "2026-01-20T04:00:00+00:00"
    now = pd.Timestamp("2026-01-20T12:00:00+00:00")

    rev1 = repository.acquire_refresh_lease(
        model_key="payments_risk_v1",
        run_id="run-1",
        lease_seconds=3600,
        now=started_at,
    )
    assert rev1 == 1
    repository.start_refresh_run(
        model_key="payments_risk_v1",
        requested_mode="auto",
        run_kind="incremental",
        scope="drift_quality",
        run_id="run-1",
    )
    warehouse.conn.execute(
        "UPDATE refresh_runs SET started_at = ? WHERE run_id = ?",
        (started_at, "run-1"),
    )
    warehouse.conn.commit()
    repository.upsert_monitor_runtime_state(
        MonitorRuntimeState(
            model_key="payments_risk_v1",
            bootstrap_status="completed",
            last_run_status="running",
            last_run_started_at=started_at,
            consecutive_failures=0,
        ),
        expected_owner_run_id="run-1",
        expected_owner_revision=1,
    )

    _reconcile_stale_running_runs(repository, now)

    lease_row = warehouse.conn.execute(
        "SELECT owner_run_id, owner_revision, lease_expires_at "
        "FROM monitor_runtime_state WHERE model_key = ?",
        ("payments_risk_v1",),
    ).fetchone()
    assert lease_row == ("", 2, None)

    state_after_cleanup = repository.get_monitor_runtime_state("payments_risk_v1")
    assert state_after_cleanup is not None
    assert state_after_cleanup.last_run_status == "failed"
    assert state_after_cleanup.backoff_until is not None

    # Late run-1 with stale revision 1 must be strictly rejected and must not clobber backoff.
    repository.upsert_monitor_runtime_state(
        MonitorRuntimeState(
            model_key="payments_risk_v1",
            bootstrap_status="completed",
            last_run_status="completed",
            last_run_started_at=started_at,
            last_run_completed_at=now.isoformat(),
            backoff_until=None,
            consecutive_failures=0,
        ),
        expected_owner_run_id="run-1",
        expected_owner_revision=1,
    )
    preserved_state = repository.get_monitor_runtime_state("payments_risk_v1")
    assert preserved_state is not None
    assert preserved_state.last_run_status == "failed"
    assert preserved_state.backoff_until == state_after_cleanup.backoff_until

    # Fenced upsert must never resurrect a deleted monitor row.
    warehouse.conn.execute(
        "DELETE FROM monitor_runtime_state WHERE model_key = ?",
        ("payments_risk_v1",),
    )
    warehouse.conn.commit()
    repository.upsert_monitor_runtime_state(
        MonitorRuntimeState(
            model_key="payments_risk_v1",
            bootstrap_status="completed",
            last_run_status="completed",
        ),
        expected_owner_run_id="run-1",
        expected_owner_revision=1,
    )
    assert repository.get_monitor_runtime_state("payments_risk_v1") is None


def test_acquire_refresh_lease_retries_transient_concurrent_write_and_handles_duplicate_rows(
    monkeypatch,
) -> None:
    from model_landscape.services import control_plane as control_plane_module

    sleep_calls: list[float] = []
    monkeypatch.setattr(control_plane_module.time, "sleep", sleep_calls.append)

    # 1. Transient Delta concurrent-write conflicts retry and succeed on attempt 3.
    class _TransientConflictWarehouse(_SQLiteWarehouse):
        def __init__(self) -> None:
            super().__init__()
            self.merge_attempts = 0

        def execute_params(self, sql: str, params: tuple) -> None:
            if "MERGE INTO" in sql and "monitor_runtime_state" in sql:
                self.merge_attempts += 1
                if self.merge_attempts < 3:
                    raise RuntimeError(
                        "[DELTA_CONCURRENT_APPEND] ConcurrentAppendException: concurrent file"
                    )
            super().execute_params(sql, params)

    transient_wh = _TransientConflictWarehouse()
    transient_repo = ControlPlaneRepository(
        warehouse=transient_wh,
        table_names=TableNames("model_observability", "control_plane"),
    )
    rev = transient_repo.acquire_refresh_lease(
        model_key="payments_risk_v1",
        run_id="run-retry-ok",
        lease_seconds=60,
        now="2026-01-20T12:00:00+00:00",
    )
    assert rev == 1
    assert transient_wh.merge_attempts == 3
    assert len(sleep_calls) == 2

    # 2. Exhausted concurrent-write retries return None cleanly.
    class _AlwaysConflictWarehouse(FakeWarehouse):
        def __init__(self) -> None:
            super().__init__()
            self.merge_attempts = 0

        def execute_params(self, sql: str, params: tuple) -> None:
            if "MERGE INTO" in sql and "monitor_runtime_state" in sql:
                self.merge_attempts += 1
                raise RuntimeError("ConcurrentModificationException: persistent contention")
            super().execute_params(sql, params)

    conflict_wh = _AlwaysConflictWarehouse()
    conflict_repo = ControlPlaneRepository(
        warehouse=conflict_wh,
        table_names=TableNames("model_observability", "control_plane"),
    )
    assert (
        conflict_repo.acquire_refresh_lease(
            model_key="payments_risk_v1",
            run_id="run-conflict",
            lease_seconds=60,
            now="2026-01-20T12:00:00+00:00",
        )
        is None
    )
    assert conflict_wh.merge_attempts == 3

    # 3. Duplicate rows owned solely by run_id acquire cleanly at max(revision) without starving.
    dup_wh = _SQLiteWarehouse(allow_duplicate_runtime_rows=True)
    dup_wh.conn.executemany(
        """
        INSERT INTO monitor_runtime_state (
            model_key, bootstrap_status, consecutive_failures,
            owner_run_id, owner_revision, lease_expires_at
        ) VALUES (?, 'completed', 0, '', ?, NULL)
        """,
        [("payments_risk_v1", 1), ("payments_risk_v1", 4)],
    )
    dup_wh.conn.commit()
    dup_repo = ControlPlaneRepository(
        warehouse=dup_wh,
        table_names=TableNames("model_observability", "control_plane"),
    )
    dup_rev = dup_repo.acquire_refresh_lease(
        model_key="payments_risk_v1",
        run_id="run-dup-owner",
        lease_seconds=60,
        now="2026-01-20T12:00:00+00:00",
    )
    assert dup_rev == 5
    assert (
        dup_repo.verify_refresh_lease(
            model_key="payments_risk_v1",
            run_id="run-dup-owner",
            owner_revision=5,
            now="2026-01-20T12:00:30+00:00",
        )
        is True
    )
    dup_repo.release_refresh_lease(
        model_key="payments_risk_v1",
        run_id="run-dup-owner",
        owner_revision=5,
    )
    remaining_owners = dup_wh.conn.execute(
        "SELECT owner_run_id FROM monitor_runtime_state WHERE model_key = ?",
        ("payments_risk_v1",),
    ).fetchall()
    assert remaining_owners == [("",), ("",)]

    # 4. Duplicate rows with conflicting active owner release run_id's row and return None.
    split_wh = _SQLiteWarehouse(allow_duplicate_runtime_rows=True)
    split_wh.conn.executemany(
        """
        INSERT INTO monitor_runtime_state (
            model_key, bootstrap_status, consecutive_failures,
            owner_run_id, owner_revision, lease_expires_at
        ) VALUES (?, 'completed', 0, ?, ?, ?)
        """,
        [
            ("payments_risk_v1", "run-other", 3, "2026-01-20T12:30:00.000000+00:00"),
            ("payments_risk_v1", "", 1, None),
        ],
    )
    split_wh.conn.commit()
    split_repo = ControlPlaneRepository(
        warehouse=split_wh,
        table_names=TableNames("model_observability", "control_plane"),
    )
    assert (
        split_repo.acquire_refresh_lease(
            model_key="payments_risk_v1",
            run_id="run-contender",
            lease_seconds=60,
            now="2026-01-20T12:00:00+00:00",
        )
        is None
    )
    split_owners = sorted(
        row[0]
        for row in split_wh.conn.execute(
            "SELECT owner_run_id FROM monitor_runtime_state WHERE model_key = ?",
            ("payments_risk_v1",),
        ).fetchall()
    )
    assert split_owners == ["", "run-other"]


def test_as_text_and_row_to_runtime_state_handle_nat_na_and_nan() -> None:
    from model_landscape.services.control_plane import _as_text

    assert _as_text(None) == ""
    assert _as_text(pd.NaT) == ""
    assert _as_text(pd.NA) == ""
    assert _as_text(float("nan")) == ""
    assert _as_text(["a", "b"]) == "['a', 'b']"

    repository = ControlPlaneRepository(
        warehouse=FakeWarehouse(),
        table_names=TableNames("model_observability", "control_plane"),
    )
    state = repository._row_to_runtime_state(
        pd.Series(
            {
                "model_key": "payments_risk_v1",
                "bootstrap_status": pd.NA,
                "last_drift_refresh_at": pd.NaT,
                "last_performance_refresh_at": pd.NaT,
                "next_drift_due_at": float("nan"),
                "next_performance_due_at": pd.NaT,
                "last_label_watermark": pd.NA,
                "last_run_status": float("nan"),
                "last_run_error": pd.NA,
                "last_run_started_at": pd.NaT,
                "last_run_completed_at": pd.NaT,
                "backoff_until": pd.NaT,
                "consecutive_failures": pd.NA,
            }
        )
    )
    assert state.model_key == "payments_risk_v1"
    assert state.bootstrap_status == "pending"
    assert state.last_drift_refresh_at is None
    assert state.last_performance_refresh_at is None
    assert state.next_drift_due_at is None
    assert state.next_performance_due_at is None
    assert state.last_label_watermark is None
    assert state.last_run_status is None
    assert state.last_run_error is None
    assert state.last_run_started_at is None
    assert state.last_run_completed_at is None
    assert state.backoff_until is None
    assert state.consecutive_failures == 0


def test_verify_refresh_lease_rejects_null_expiry_and_evaluates_expiry_in_sql() -> None:
    warehouse = _SQLiteWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )
    rev = repository.acquire_refresh_lease(
        model_key="payments_risk_v1",
        run_id="run-1",
        lease_seconds=60,
        now="2026-01-20T12:00:00+00:00",
    )
    assert rev == 1
    assert (
        repository.verify_refresh_lease(
            model_key="payments_risk_v1",
            run_id="run-1",
            owner_revision=1,
            now="2026-01-20T12:00:30+00:00",
        )
        is True
    )
    verify_sql, _ = warehouse.query_param_calls[-1]
    assert "AS lease_active" in verify_sql
    assert "lease_expires_at IS NOT NULL" in verify_sql
    assert "lease_expires_at > CAST(%s AS TIMESTAMP)" in verify_sql

    # Exact expiry boundary and past expiry must return False.
    assert (
        repository.verify_refresh_lease(
            model_key="payments_risk_v1",
            run_id="run-1",
            owner_revision=1,
            now="2026-01-20T12:01:00+00:00",
        )
        is False
    )

    # NULL lease_expires_at must be rejected consistently with acquire_refresh_lease.
    warehouse.conn.execute(
        "UPDATE monitor_runtime_state SET lease_expires_at = NULL WHERE model_key = ?",
        ("payments_risk_v1",),
    )
    warehouse.conn.commit()
    assert (
        repository.verify_refresh_lease(
            model_key="payments_risk_v1",
            run_id="run-1",
            owner_revision=1,
            now="2026-01-20T12:00:10+00:00",
        )
        is False
    )


def test_complete_refresh_run_rejects_empty_generation_id_on_publish() -> None:
    warehouse = _SQLiteWarehouse()
    read_model = FakeReadModel()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
        read_model=read_model,
    )
    run_id = repository.start_refresh_run(
        model_key="payments_risk_v1",
        requested_mode="auto",
        run_kind="backfill",
        scope="bootstrap",
        run_id="run-empty-gen",
    )

    for bad_generation in ("", "   ", None):
        assert (
            repository.complete_refresh_run(
                run_id,
                status="completed",
                generation_id=bad_generation,
                publish=True,
            )
            is False
        )

    assert read_model.synced == []
    persisted = warehouse.conn.execute(
        "SELECT status, generation_id, published_at FROM refresh_runs WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    assert persisted == ("running", "", None)


def test_comparison_windows_ddl_and_migrations_include_source_observed_at() -> None:
    from model_landscape.services.schema import comparison_window_migration_columns, ddl

    migrations = comparison_window_migration_columns()
    windows_ddl = ddl(TableNames("model_observability", "control_plane"))["comparison_windows"]
    assert migrations["source_observed_at"] == "TIMESTAMP"
    assert "source_observed_at TIMESTAMP" in windows_ddl

    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )
    repository.ensure_control_plane()

    assert any(
        "ALTER TABLE model_observability.control_plane.comparison_windows" in sql
        and "ADD COLUMNS (source_observed_at TIMESTAMP)" in sql
        for sql in warehouse.executed
    )


def test_window_observations_persist_and_read_source_observed_at_with_created_at_fallback() -> None:
    warehouse = FakeWarehouse()
    warehouse.comparison_window_rows = [
        {
            "baseline_start": "2026-01-01",
            "baseline_end": "2026-01-02",
            "window_start": "2026-01-03",
            "window_end": "2026-01-04",
            "source_observed_at": "2026-01-06T00:05:00+00:00",
            "created_at": "2026-01-06T00:09:00+00:00",
        },
        {
            "baseline_start": "2026-01-02",
            "baseline_end": "2026-01-03",
            "window_start": "2026-01-04",
            "window_end": "2026-01-05",
            "source_observed_at": None,
            "created_at": "2026-01-07T00:10:00+00:00",
        },
        {
            "baseline_start": "2026-01-03",
            "baseline_end": "2026-01-04",
            "window_start": "2026-01-05",
            "window_end": "2026-01-06",
            "source_observed_at": None,
            "created_at": None,
        },
    ]
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )

    repository._insert_window_rows(
        [
            {
                "window_id": "w-1",
                "model_key": "payments_risk_v1",
                "window_grain": "daily",
                "window_start": "2026-01-03",
                "window_end": "2026-01-04",
                "baseline_start": "2026-01-01",
                "baseline_end": "2026-01-02",
                "baseline_kind": "rolling",
                "created_at": "2026-01-06T00:09:00+00:00",
                "source_observed_at": "2026-01-06T00:05:00+00:00",
            },
            {
                "window_id": "w-2",
                "model_key": "payments_risk_v1",
                "window_grain": "daily",
                "window_start": "2026-01-04",
                "window_end": "2026-01-05",
                "baseline_start": "2026-01-02",
                "baseline_end": "2026-01-03",
                "baseline_kind": "rolling",
                "created_at": "2026-01-07T00:10:00+00:00",
            },
        ],
        source_run_id="run-obs",
    )

    insert_sql, insert_rows = warehouse.batch_calls[-1]
    assert "source_observed_at" in insert_sql
    assert insert_rows[0][9] == "2026-01-06T00:05:00+00:00"
    assert insert_rows[0][10] == "run-obs"
    assert insert_rows[1][9] is None

    observations = repository.get_existing_window_observations("payments_risk_v1")
    assert observations == {
        ("2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"): "2026-01-06T00:05:00+00:00",
        ("2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05"): "2026-01-07T00:10:00+00:00",
        ("2026-01-03", "2026-01-04", "2026-01-05", "2026-01-06"): None,
    }
    obs_sql, obs_params = warehouse.query_param_calls[-1]
    _assert_valid_sql_params(obs_sql, obs_params)
    assert "CAST(source_observed_at AS STRING) AS source_observed_at" in obs_sql
    assert "CAST(created_at AS STRING) AS created_at" in obs_sql


def test_append_refresh_result_respects_explicit_incident_replacement_scope() -> None:
    # Pure interior gap heal: incident_history_replace_window_ids=() and
    # replace_current_incidents=False must leave both incident tables untouched.
    gap_warehouse = FakeWarehouse()
    gap_repo = ControlPlaneRepository(
        warehouse=gap_warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )
    gap_repo.append_refresh_result(
        "payments_risk_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            incident_history_rows=[],
            window_rows=[
                {
                    "window_id": "w-2026-01-09",
                    "model_key": "payments_risk_v1",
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
        source_run_id="run-gap-only",
    )

    assert not any(
        "DELETE FROM model_observability.control_plane.incident_history" in sql
        for sql, _ in gap_warehouse.executed_params
    )
    assert not any(
        "DELETE FROM model_observability.control_plane.incidents" in sql
        for sql, _ in gap_warehouse.executed_params
    )
    assert any(
        "DELETE FROM model_observability.control_plane.comparison_windows" in sql
        and params[-1] == "w-2026-01-09"
        for sql, params in gap_warehouse.executed_params
    )

    # Mixed gap + provisional rescore: only provisional window history is replaced, and
    # current incidents are replaced (supporting false-alarm clearing).
    mixed_warehouse = FakeWarehouse()
    mixed_repo = ControlPlaneRepository(
        warehouse=mixed_warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )
    mixed_repo.append_refresh_result(
        "payments_risk_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            incident_history_rows=[],
            window_rows=[
                {
                    "window_id": "w-2026-01-06",
                    "model_key": "payments_risk_v1",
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
                    "model_key": "payments_risk_v1",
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
        source_run_id="run-mixed",
    )

    history_deleted_ids = [
        params[-1]
        for sql, params in mixed_warehouse.executed_params
        if "DELETE FROM model_observability.control_plane.incident_history" in sql
    ]
    assert history_deleted_ids == ["w-2026-01-10"]
    assert any(
        "DELETE FROM model_observability.control_plane.incidents" in sql
        for sql, _ in mixed_warehouse.executed_params
    )


def test_list_monitor_configs_isolates_corrupt_rows_and_keeps_valid_and_hyphenated_tables(
    caplog,
) -> None:
    base_row = FakeWarehouse().monitor_row
    valid_row = {**base_row, "model_key": "ok", "source_table": "c.s.good_table"}
    corrupt_row = {**base_row, "model_key": "corrupt", "source_table": "c.s.bad;x"}
    hyphen_row = {**base_row, "model_key": "legacy", "source_table": "c.s.my-table"}

    class _MixedConfigWarehouse(FakeWarehouse):
        def __init__(self, *, empty_filtered: bool = False) -> None:
            super().__init__()
            self._empty_filtered = empty_filtered

        def query_params(self, sql: str, params: tuple) -> pd.DataFrame:
            if "SELECT * FROM" in sql and "monitor_configs" in sql:
                if self._empty_filtered:
                    return pd.DataFrame()
                return pd.DataFrame([valid_row, corrupt_row, hyphen_row])
            return super().query_params(sql, params)

        def query(self, sql: str, cache: bool = False) -> pd.DataFrame:
            if "SELECT * FROM" in sql and "monitor_configs" in sql:
                return pd.DataFrame([valid_row, corrupt_row, hyphen_row])
            return super().query(sql, cache=cache)

    primary_repo = ControlPlaneRepository(
        warehouse=_MixedConfigWarehouse(empty_filtered=False),
        table_names=TableNames("model_observability", "control_plane"),
    )
    with caplog.at_level("WARNING", logger="model_landscape.services.control_plane"):
        primary_configs = primary_repo.list_monitor_configs(status="active")

    assert [config.model_key for config in primary_configs] == ["ok", "legacy"]
    assert primary_configs[1].source_table == "c.s.my-table"
    assert any(
        "Skipping invalid monitor_configs row" in message and "corrupt" in message
        for message in caplog.messages
    )

    caplog.clear()
    fallback_repo = ControlPlaneRepository(
        warehouse=_MixedConfigWarehouse(empty_filtered=True),
        table_names=TableNames("model_observability", "control_plane"),
    )
    with caplog.at_level("WARNING", logger="model_landscape.services.control_plane"):
        fallback_configs = fallback_repo.list_monitor_configs(status="active")

    assert [config.model_key for config in fallback_configs] == ["ok", "legacy"]
    assert any(
        "Skipping invalid monitor_configs row" in message and "corrupt" in message
        for message in caplog.messages
    )


def test_get_existing_window_timestamps_aggregates_latest_observed_and_earliest_created() -> None:
    warehouse = FakeWarehouse()
    warehouse.comparison_window_rows = [
        {
            "baseline_start": "2026-01-01",
            "baseline_end": "2026-01-02",
            "window_start": "2026-01-03",
            "window_end": "2026-01-04",
            "source_observed_at": "2026-01-06T06:00:00+00:00",
            "created_at": "2026-01-06T06:00:00+00:00",
        },
        {
            "baseline_start": "2026-01-01",
            "baseline_end": "2026-01-02",
            "window_start": "2026-01-03",
            "window_end": "2026-01-04",
            "source_observed_at": "2026-01-07T06:00:00+00:00",
            "created_at": "2026-01-06T02:00:00+00:00",
        },
        {
            "baseline_start": "2026-01-02",
            "baseline_end": "2026-01-03",
            "window_start": "2026-01-04",
            "window_end": "2026-01-05",
            "source_observed_at": None,
            "created_at": "2026-01-07T04:00:00+00:00",
        },
    ]
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )

    timestamps = repository.get_existing_window_timestamps("payments_risk_v1")
    key_1 = ("2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04")
    key_2 = ("2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05")
    assert timestamps == {
        key_1: ("2026-01-07T06:00:00+00:00", "2026-01-06T02:00:00+00:00"),
        key_2: ("2026-01-07T04:00:00+00:00", "2026-01-07T04:00:00+00:00"),
    }
    assert repository.get_existing_window_observations("payments_risk_v1") == {
        key_1: "2026-01-07T06:00:00+00:00",
        key_2: "2026-01-07T04:00:00+00:00",
    }


def test_append_refresh_result_preserves_earliest_window_created_at_across_rescores() -> None:
    warehouse = FakeWarehouse()
    warehouse.comparison_window_rows = [
        {
            "window_id": "w-existing-by-id",
            "baseline_start": "2026-01-01",
            "baseline_end": "2026-01-02",
            "window_start": "2026-01-03",
            "window_end": "2026-01-04",
            "created_at": "2026-01-06T02:00:00+00:00",
        },
        {
            "window_id": "",
            "baseline_start": "2026-01-02",
            "baseline_end": "2026-01-03",
            "window_start": "2026-01-04",
            "window_end": "2026-01-05",
            "created_at": "2026-01-07T03:00:00+00:00",
        },
    ]
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )

    repository.append_refresh_result(
        "payments_risk_v1",
        RefreshResult(
            drift_rows=[],
            quality_rows=[],
            performance_rows=[],
            incident_rows=[],
            window_rows=[
                {
                    "window_id": "w-existing-by-id",
                    "model_key": "payments_risk_v1",
                    "window_grain": "daily",
                    "window_start": "2026-01-03",
                    "window_end": "2026-01-04",
                    "baseline_start": "2026-01-01",
                    "baseline_end": "2026-01-02",
                    "baseline_kind": "rolling",
                    "created_at": "2026-01-06T18:00:00+00:00",
                    "source_observed_at": "2026-01-06T18:00:00+00:00",
                },
                {
                    "window_id": "w-existing-by-key",
                    "model_key": "payments_risk_v1",
                    "window_grain": "daily",
                    "window_start": "2026-01-04",
                    "window_end": "2026-01-05",
                    "baseline_start": "2026-01-02",
                    "baseline_end": "2026-01-03",
                    "baseline_kind": "rolling",
                    "created_at": "2026-01-07T18:00:00+00:00",
                    "source_observed_at": "2026-01-07T18:00:00+00:00",
                },
                {
                    "window_id": "w-brand-new",
                    "model_key": "payments_risk_v1",
                    "window_grain": "daily",
                    "window_start": "2026-01-05",
                    "window_end": "2026-01-06",
                    "baseline_start": "2026-01-03",
                    "baseline_end": "2026-01-04",
                    "baseline_kind": "rolling",
                    "created_at": "2026-01-08T06:00:00+00:00",
                    "source_observed_at": "2026-01-08T06:00:00+00:00",
                },
            ],
        ),
        source_run_id="run-rescore",
    )

    inserted_rows = next(
        rows
        for sql, rows in warehouse.batch_calls
        if "INSERT INTO model_observability.control_plane.comparison_windows" in sql
    )
    by_window_id = {row[0]: row for row in inserted_rows}
    # Index 8 is created_at, index 9 is source_observed_at.
    assert by_window_id["w-existing-by-id"][8] == "2026-01-06T02:00:00+00:00"
    assert by_window_id["w-existing-by-id"][9] == "2026-01-06T18:00:00+00:00"
    assert by_window_id["w-existing-by-key"][8] == "2026-01-07T03:00:00+00:00"
    assert by_window_id["w-existing-by-key"][9] == "2026-01-07T18:00:00+00:00"
    assert by_window_id["w-brand-new"][8] == "2026-01-08T06:00:00+00:00"
    assert by_window_id["w-brand-new"][9] == "2026-01-08T06:00:00+00:00"


def test_insert_window_rows_sanitizes_blank_and_na_timestamps() -> None:
    warehouse = FakeWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
    )

    repository._insert_window_rows(
        [
            {
                "window_id": "w-blank",
                "model_key": "payments_risk_v1",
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
                "model_key": "payments_risk_v1",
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
                "model_key": "payments_risk_v1",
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
        source_run_id="run-sanitize",
    )

    inserted_rows = next(
        rows
        for sql, rows in warehouse.batch_calls
        if "INSERT INTO model_observability.control_plane.comparison_windows" in sql
    )
    by_window_id = {row[0]: row for row in inserted_rows}
    for window_id in ("w-blank", "w-nat", "w-na"):
        created_at = by_window_id[window_id][8]
        source_observed_at = by_window_id[window_id][9]
        assert isinstance(created_at, str)
        assert created_at.strip() != ""
        assert created_at not in {"NaT", "<NA>"}
        assert not pd.isna(pd.to_datetime(created_at, errors="coerce", utc=True))
        assert source_observed_at is None
