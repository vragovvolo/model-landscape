from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable
from datetime import UTC, timedelta
from typing import Any
from uuid import uuid4

import pandas as pd

from model_landscape.config import settings
from model_landscape.domain.models import (
    BaselinePolicy,
    InferenceContract,
    MLflowLineage,
    MonitorConfig,
    MonitorRuntimeState,
    RefreshResult,
)
from model_landscape.services.class_filters import NEGATIVE_CLASS_TOKENS, POSITIVE_CLASS_TOKENS
from model_landscape.services.incident_triage import validate_action as validate_incident_action
from model_landscape.services.lakebase import LakebaseConnection, LakebaseReadModel
from model_landscape.services.schema import (
    comparison_window_migration_columns,
    daily_class_feature_profile_migration_columns,
    daily_class_quality_profile_migration_columns,
    daily_feature_profile_migration_columns,
    daily_label_metric_migration_columns,
    daily_performance_profile_migration_columns,
    daily_quality_profile_migration_columns,
    ddl,
    drift_metric_migration_columns,
    incident_history_migration_columns,
    incident_migration_columns,
    monitor_config_migration_columns,
    performance_bin_spec_migration_columns,
    performance_metric_migration_columns,
    quality_history_migration_columns,
    quality_metric_migration_columns,
    refresh_run_migration_columns,
    runtime_state_migration_columns,
    unacknowledged_incidents_view_ddl,
)
from model_landscape.services.sql_utils import (
    array_literal,
    parse_string_array,
    quote_column,
    quote_table,
    validate_identifier,
    validate_single_identifier,
)
from model_landscape.services.table_names import TableNames
from model_landscape.services.warehouse import WarehouseConnection, get_warehouse

logger = logging.getLogger(__name__)

_MAX_DAILY_HISTORY_DAYS = 400
_LEASE_ACQUIRE_MAX_ATTEMPTS = 3
_LEASE_ACQUIRE_RETRY_BASE_SECONDS = 0.05
_REFRESH_RUN_TIMING_COLUMNS: tuple[str, ...] = (
    "source_metadata_ms",
    "daily_profiles_ms",
    "derivation_ms",
    "persistence_ms",
    "total_duration_ms",
)


class PermanentDeleteUnsupportedError(RuntimeError):
    """Raised when the configured control-plane tables cannot safely support permanent delete."""


def _as_text(value: Any) -> str:
    if value is None or value is pd.NA or value is pd.NaT:
        return ""
    try:
        if pd.api.types.is_scalar(value) and bool(pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if not text:
        return default
    return text in {"1", "true", "yes", "on"}


def _as_float(value: Any) -> float | None:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return None
    return float(numeric)


def _as_optional_non_negative_int(value: int | None) -> int | None:
    if value is None:
        return None
    return max(0, int(value))


def _as_optional_int(value: Any) -> int | None:
    if value is None or value is pd.NA or value is pd.NaT or pd.api.types.is_bool(value):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    numeric = _as_float(value)
    if numeric is None or not math.isfinite(numeric):
        return None
    return int(round(numeric))


def _is_non_empty_timestamp(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return False
    try:
        if pd.api.types.is_scalar(value) and bool(pd.isna(value)):
            return False
    except (TypeError, ValueError):
        pass
    return bool(str(value).strip())


def _parse_utc_timestamp(value: Any) -> pd.Timestamp | None:
    if not _is_non_empty_timestamp(value):
        return None
    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed)


def _pick_latest_timestamp(existing: str | None, candidate: str | None) -> str | None:
    if candidate is None:
        return existing
    if existing is None:
        return candidate
    existing_ts = _parse_utc_timestamp(existing)
    candidate_ts = _parse_utc_timestamp(candidate)
    if existing_ts is None:
        return candidate if candidate_ts is not None else existing
    if candidate_ts is None:
        return existing
    return candidate if candidate_ts > existing_ts else existing


def _pick_earliest_timestamp(existing: str | None, candidate: str | None) -> str | None:
    if candidate is None:
        return existing
    if existing is None:
        return candidate
    existing_ts = _parse_utc_timestamp(existing)
    candidate_ts = _parse_utc_timestamp(candidate)
    if existing_ts is None:
        return candidate if candidate_ts is not None else existing
    if candidate_ts is None:
        return existing
    return candidate if candidate_ts < existing_ts else existing


def _preserve_window_created_at_rows(
    rows: list[dict[str, Any]],
    *,
    existing_by_id: dict[str, str],
    existing_by_key: dict[tuple[str, str, str, str], str],
) -> list[dict[str, Any]]:
    if not rows or (not existing_by_id and not existing_by_key):
        return [dict(row) for row in rows]
    preserved_rows: list[dict[str, Any]] = []
    for row in rows:
        payload = dict(row)
        window_id = _as_text(payload.get("window_id")).strip()
        window_key = (
            _as_text(payload.get("baseline_start")),
            _as_text(payload.get("baseline_end")),
            _as_text(payload.get("window_start")),
            _as_text(payload.get("window_end")),
        )
        persisted_created = _pick_earliest_timestamp(
            existing_by_id.get(window_id) if window_id else None,
            existing_by_key.get(window_key),
        )
        if persisted_created is not None:
            incoming_created = _as_text(payload.get("created_at")).strip() or None
            earliest = _pick_earliest_timestamp(incoming_created, persisted_created)
            if earliest is not None:
                payload["created_at"] = earliest
        preserved_rows.append(payload)
    return preserved_rows


def _normalize_refresh_run_row(row: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(row)
    for column in _REFRESH_RUN_TIMING_COLUMNS:
        if column in normalized:
            normalized[column] = _as_optional_int(normalized[column])
    return normalized


def _sql_binary_indicator(expression: str) -> str:
    positive_tokens = ", ".join(f"'{token}'" for token in sorted(POSITIVE_CLASS_TOKENS))
    negative_tokens = ", ".join(f"'{token}'" for token in sorted(NEGATIVE_CLASS_TOKENS))
    numeric = f"CAST({expression} AS DOUBLE)"
    text = f"LOWER(TRIM(CAST({expression} AS STRING)))"
    return (
        "CASE "
        f"WHEN {text} IN ({positive_tokens}) THEN 1 "
        f"WHEN {text} IN ({negative_tokens}) THEN 0 "
        f"WHEN {numeric} = 1.0 THEN 1 "
        f"WHEN {numeric} = 0.0 THEN 0 "
        "ELSE NULL END"
    )


def _sql_probability_indicator(expression: str) -> str:
    numeric = f"CAST({expression} AS DOUBLE)"
    return (
        "CASE "
        f"WHEN {numeric} IS NOT NULL AND {numeric} BETWEEN 0.0 AND 1.0 "
        f"THEN CASE WHEN {numeric} >= 0.5 THEN 1 ELSE 0 END "
        "ELSE NULL END"
    )


def _sql_binary_prediction_expression(
    prediction_expression: str, *, score_expression: str | None = None
) -> str:
    parts = [_sql_binary_indicator(prediction_expression)]
    if score_expression:
        parts.append(_sql_probability_indicator(score_expression))
    parts.append(_sql_probability_indicator(prediction_expression))
    return "COALESCE(" + ", ".join(parts) + ")"


def _safe_json_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return {str(key): inner for key, inner in value.items()}
    text = str(value).strip()
    if not text:
        return {}
    try:
        loaded = json.loads(text)
    except (TypeError, ValueError):
        return {}
    if not isinstance(loaded, dict):
        return {}
    return {str(key): inner for key, inner in loaded.items()}


def _combine_weighted_mean_std(
    parts: list[tuple[int, float | None, float | None]],
) -> tuple[float | None, float | None]:
    valid_parts = [
        (count, mean, std) for count, mean, std in parts if count > 0 and mean is not None
    ]
    if not valid_parts:
        return None, None
    total_count = sum(count for count, _, _ in valid_parts)
    if total_count <= 0:
        return None, None
    combined_mean = sum(count * float(mean) for count, mean, _ in valid_parts) / total_count
    if total_count <= 1:
        return combined_mean, None
    total_ss = 0.0
    for count, mean, std in valid_parts:
        local_ss = 0.0
        if std is not None and count > 1:
            local_ss = (count - 1) * (float(std) ** 2)
        total_ss += local_ss + (count * ((float(mean) - combined_mean) ** 2))
    combined_std = (total_ss / (total_count - 1)) ** 0.5 if total_ss > 0 else 0.0
    return combined_mean, combined_std


def _non_empty_text_bounds(
    values: list[object] | tuple[object, ...],
) -> tuple[str | None, str | None]:
    normalized = sorted(str(value).strip() for value in values if str(value).strip())
    if not normalized:
        return None, None
    return normalized[0], normalized[-1]


def _aggregate_quality_summary_rows(
    model_key: str, rows: list[dict[str, Any]], computed_at: str
) -> list[dict[str, Any]]:
    if not rows:
        return []
    normalized_rows = [dict(row) for row in rows]
    dated_rows = [row for row in normalized_rows if _as_text(row.get("profile_date")).strip()]
    if not dated_rows:
        return []
    total_rows = sum(int(row.get("row_count", 0) or 0) for row in dated_rows)
    if total_rows <= 0:
        return []
    profile_dates = sorted(
        _as_text(row.get("profile_date")).strip()
        for row in dated_rows
        if _as_text(row.get("profile_date")).strip()
    )
    daily_volume = {
        _as_text(row.get("profile_date")).strip(): int(row.get("row_count", 0) or 0)
        for row in sorted(dated_rows, key=lambda item: _as_text(item.get("profile_date")).strip())
    }
    null_totals: dict[str, float] = {}
    for row in dated_rows:
        row_count = int(row.get("row_count", 0) or 0)
        if row_count <= 0:
            continue
        for feature_name, null_pct in _safe_json_dict(row.get("null_rates")).items():
            null_value = _as_float(null_pct)
            if null_value is None:
                continue
            null_totals[str(feature_name)] = null_totals.get(str(feature_name), 0.0) + (
                null_value * row_count
            )
    null_rates = {
        feature_name: round(weighted_total / total_rows, 2)
        for feature_name, weighted_total in sorted(null_totals.items())
    }
    prediction_mean, prediction_std = _combine_weighted_mean_std(
        [
            (
                int(row.get("row_count", 0) or 0),
                _as_float(row.get("prediction_mean")),
                _as_float(row.get("prediction_std")),
            )
            for row in dated_rows
        ]
    )
    return [
        {
            "model_key": model_key,
            "total_rows": total_rows,
            "min_date": profile_dates[0],
            "max_date": profile_dates[-1],
            "prediction_mean": prediction_mean,
            "prediction_std": prediction_std,
            "daily_volume": json.dumps(daily_volume),
            "null_rates": json.dumps(null_rates),
            "computed_at": computed_at,
        }
    ]


_NOT_FOUND_ERROR_TOKENS = (
    "SCHEMA_NOT_FOUND",
    "CATALOG_NOT_FOUND",
    "NO_SUCH_CATALOG",
    "TABLE_OR_VIEW_NOT_FOUND",
    "TABLE OR VIEW NOT FOUND",
)


def _is_not_found_error(error: Exception) -> bool:
    """True when a SHOW/DESCRIBE failed because the parent object is missing.

    Permission errors and transient failures return False so callers raise
    them instead of treating them as "does not exist".
    """
    message = str(error).upper()
    return any(token in message for token in _NOT_FOUND_ERROR_TOKENS)


def _is_field_already_exists_error(error: Exception) -> bool:
    message = str(error).upper()
    return "FIELD_ALREADY_EXISTS" in message or "ALREADY EXISTS" in message


_CONCURRENT_WRITE_ERROR_TOKENS = (
    "CONCURRENTAPPENDEXCEPTION",
    "CONCURRENTMODIFICATIONEXCEPTION",
    "CONCURRENTDELETE",
    "CONCURRENT_WRITE",
    "CONCURRENTTRANSACTION",
    "DELTA_CONCURRENT",
    "METADATA_CHANGED",
    "PROTOCOL_CHANGED",
)


def _is_concurrent_write_error(error: Exception) -> bool:
    message = str(error).upper()
    return any(token in message for token in _CONCURRENT_WRITE_ERROR_TOKENS)


def _show_pattern_literal(value: str) -> str:
    text = str(value or "")
    if not text or any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError(f"Invalid SHOW LIKE pattern value: {value!r}")
    escaped = text.replace("\\", "\\\\").replace("'", "''")
    return escaped.replace("*", "\\*").replace("|", "\\|")


def _mapped_source_columns(config: MonitorConfig) -> list[str]:
    candidates: list[str] = [
        config.contract.timestamp_col,
        config.contract.prediction_col,
    ]
    for optional_col in (
        config.contract.model_id_col,
        config.contract.model_version_col,
        config.contract.prediction_score_col,
        config.contract.entity_id_col,
    ):
        if optional_col:
            candidates.append(optional_col)
    if config.contract.label_col and not config.labels_table:
        candidates.append(config.contract.label_col)
    candidates.extend(config.contract.feature_columns)
    candidates.extend(config.contract.slice_columns)
    candidates.extend(config.contract.categorical_columns)
    seen: list[str] = []
    for column in candidates:
        cleaned = validate_single_identifier(column)
        if cleaned not in seen:
            seen.append(cleaned)
    return seen


def _resolve_source_labels_join_col(
    source_columns: list[str] | tuple[str, ...],
    entity_id_col: str | None,
    labels_join_col: str | None,
) -> str | None:
    normalized_columns = {str(column).strip() for column in source_columns if str(column).strip()}
    shared_join_col = _as_text(labels_join_col).strip()
    if shared_join_col and shared_join_col in normalized_columns:
        return validate_single_identifier(shared_join_col)
    entity_join_col = _as_text(entity_id_col).strip()
    if entity_join_col and entity_join_col in normalized_columns:
        return validate_single_identifier(entity_join_col)
    return None


def _monitor_status_filter(
    status: str | list[str] | tuple[str, ...] | None,
) -> tuple[str, tuple[object, ...]]:
    if status in (None, "", "all"):
        return "", ()
    if isinstance(status, str):
        return " WHERE status = %s", (status,)
    statuses = tuple(str(value).strip().lower() for value in status if str(value).strip())
    if not statuses:
        return "", ()
    placeholders = ", ".join(["%s"] * len(statuses))
    return f" WHERE status IN ({placeholders})", statuses


def _normalized_status_values(status: str | list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    if status in (None, "", "all"):
        return ()
    if isinstance(status, str):
        normalized = str(status).strip().lower()
        return (normalized,) if normalized else ()
    values = tuple(str(value).strip().lower() for value in status if str(value).strip())
    return tuple(dict.fromkeys(values))


class ControlPlaneRepository:
    """Reads and writes the control plane, and reads monitored source tables.

    Two connections back the repository:

    - ``warehouse`` runs every control-plane statement (monitor configs,
      metrics, incidents). It is always the app service principal.
    - ``source_warehouse`` runs every read of a monitored source or labels
      table: onboarding scans and previews, column discovery, source
      validation, and raw-row fallbacks. In the app it is the signed-in
      user's connection (see ``services/user_auth.py``); in the refresh job
      and in tests it defaults to ``warehouse``.
    """

    def __init__(
        self,
        warehouse: WarehouseConnection,
        table_names: TableNames,
        read_model: LakebaseReadModel | None = None,
        source_warehouse: WarehouseConnection | None = None,
    ):
        self._warehouse = warehouse
        self._source_warehouse_override = source_warehouse
        self._table_names = table_names
        self._read_model = read_model

    @property
    def _source_warehouse(self) -> WarehouseConnection:
        override = getattr(self, "_source_warehouse_override", None)
        return override if override is not None else self._warehouse

    @property
    def table_names(self) -> TableNames:
        return self._table_names

    def fork_for_worker(self) -> ControlPlaneRepository:
        warehouse = WarehouseConnection(
            warehouse_id=getattr(self._warehouse, "_warehouse_id", ""),
            host=getattr(self._warehouse, "_host", ""),
        )
        return ControlPlaneRepository(
            warehouse=warehouse,
            table_names=self._table_names,
            read_model=None,
        )

    def ensure_control_plane(self, *, create_catalog: bool = False) -> None:
        if create_catalog and not self._catalog_exists():
            # A full metastore rejects even CREATE CATALOG IF NOT EXISTS, so
            # only issue it when the catalog is missing.
            self._warehouse.execute(f"CREATE CATALOG IF NOT EXISTS {self._table_names.catalog_sql}")
        self._ensure_schema_exists()
        for table_name, statement in self._ddl_statements().items():
            self._ensure_table_exists(table_name, statement)
        self._ensure_monitor_config_columns()
        self._ensure_refresh_run_columns()
        self._backfill_legacy_published_refresh_runs()
        self._ensure_runtime_state_columns()
        self._ensure_drift_metric_columns()
        self._ensure_performance_metric_columns()
        self._ensure_quality_metric_columns()
        self._ensure_quality_history_columns()
        self._ensure_performance_bin_spec_columns()
        self._ensure_incident_columns()
        self._ensure_incident_history_columns()
        self._ensure_daily_quality_profile_columns()
        self._ensure_daily_class_quality_profile_columns()
        self._ensure_daily_feature_profile_columns()
        self._ensure_daily_class_feature_profile_columns()
        self._ensure_daily_performance_profile_columns()
        self._ensure_daily_label_metric_columns()
        self._ensure_comparison_window_columns()
        self._queue_missing_daily_label_metric_backfills()
        if self._read_model and self._read_model.configured:
            self._read_model.ensure_schema()

    def ensure_unacknowledged_incidents_view(self) -> None:
        """Create or refresh the view behind incident alerts.

        Kept out of ``ensure_control_plane`` so workspaces that do not use
        alerts never need CREATE privileges once their tables exist.
        """
        self._warehouse.execute(unacknowledged_incidents_view_ddl(self._table_names))

    def _ddl_statements(self) -> dict[str, str]:
        return {
            getattr(self._table_names, logical_name): statement
            for logical_name, statement in ddl(self._table_names).items()
        }

    def _catalog_exists(self) -> bool:
        catalog_name = _show_pattern_literal(self._table_names.catalog)
        catalogs = self._warehouse.query(f"SHOW CATALOGS LIKE '{catalog_name}'")
        return not catalogs.empty

    def _schema_exists(self) -> bool:
        schema_name = _show_pattern_literal(self._table_names.schema)
        try:
            schemas = self._warehouse.query(
                f"SHOW SCHEMAS IN {self._table_names.catalog_sql} LIKE '{schema_name}'"
            )
        except Exception as error:
            if _is_not_found_error(error):
                return False
            raise
        return not schemas.empty

    def _table_exists(self, table_name: str) -> bool:
        raw_basename = table_name.rsplit(".", 1)[-1].strip("`")
        table_basename = _show_pattern_literal(validate_single_identifier(raw_basename))
        try:
            tables = self._warehouse.query(
                f"SHOW TABLES IN {self._table_names.namespace} LIKE '{table_basename}'"
            )
        except Exception as error:
            if _is_not_found_error(error):
                return False
            raise
        return not tables.empty

    def _ensure_schema_exists(self) -> None:
        if self._schema_exists():
            return
        statement = f"CREATE SCHEMA IF NOT EXISTS {self._table_names.namespace}"
        try:
            self._warehouse.execute(statement)
        except Exception:
            if self._schema_exists():
                return
            raise

    def _ensure_table_exists(self, table_name: str, create_statement: str) -> None:
        if self._table_exists(table_name):
            return
        try:
            self._warehouse.execute(create_statement)
        except Exception:
            if self._table_exists(table_name):
                return
            raise

    def _unquoted_control_plane_table(self, table_name: str) -> str:
        prefix = f"{self._table_names.namespace}."
        if table_name.startswith(prefix):
            leaf = table_name[len(prefix) :]
            return f"{self._table_names.catalog}.{self._table_names.schema}.{leaf}"
        return table_name

    def _describe_table(self, table_name: str, *, cache: bool = True) -> pd.DataFrame:
        resolved = self._unquoted_control_plane_table(table_name)
        describe = self._warehouse.describe_table
        try:
            return describe(resolved, cache=cache)
        except TypeError:
            return describe(resolved)

    def _describe_source_table(self, table_name: str) -> pd.DataFrame:
        describe = self._source_warehouse.describe_table
        try:
            return describe(table_name, cache=True)
        except TypeError:
            return describe(table_name)

    def _existing_table_columns(self, table_name: str, *, cache: bool = True) -> set[str]:
        schema = self._describe_table(table_name, cache=cache)
        return {
            str(value).strip().lower()
            for value in schema.get("col_name", pd.Series(dtype=str)).tolist()
            if str(value).strip()
        }

    def _get_table_columns(self, table_name: str, *, cache: bool = True) -> list[str]:
        resolved = self._unquoted_control_plane_table(table_name)
        get_columns = self._warehouse.get_columns
        try:
            return [str(value) for value in get_columns(resolved, cache=cache)]
        except TypeError:
            return [str(value) for value in get_columns(resolved)]

    def _ensure_table_columns(self, table_name: str, migration_columns: dict[str, str]) -> None:
        try:
            existing = self._existing_table_columns(table_name, cache=False)
        except Exception as error:
            logger.warning(
                "Skipping column migration for %s; could not read columns: %s", table_name, error
            )
            return
        for column_name, data_type in migration_columns.items():
            normalized_name = column_name.strip().lower()
            if normalized_name in existing:
                continue
            try:
                existing = self._existing_table_columns(table_name, cache=False)
            except Exception:
                pass
            if normalized_name in existing:
                continue
            try:
                self._warehouse.execute(
                    f"ALTER TABLE {table_name} "
                    f"ADD COLUMNS ({validate_identifier(column_name)} {data_type})"
                )
            except Exception as error:
                try:
                    existing = self._existing_table_columns(table_name, cache=False)
                except Exception:
                    pass
                if normalized_name in existing or _is_field_already_exists_error(error):
                    existing.add(normalized_name)
                    continue
                raise
            existing.add(normalized_name)

    def _ensure_monitor_config_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.monitor_configs, monitor_config_migration_columns()
        )

    def _ensure_refresh_run_columns(self) -> None:
        self._ensure_table_columns(self._table_names.refresh_runs, refresh_run_migration_columns())

    def _backfill_legacy_published_refresh_runs(self) -> None:
        try:
            self._warehouse.execute(
                f"""
                UPDATE {self._table_names.refresh_runs}
                SET
                    generation_id = CASE
                        WHEN generation_id IS NULL OR generation_id = '' THEN run_id
                        ELSE generation_id
                    END,
                    published_at = CASE
                        WHEN published_at IS NULL THEN completed_at
                        ELSE published_at
                    END
                WHERE status = 'completed'
                  AND completed_at IS NOT NULL
                  AND (
                      generation_id IS NULL
                      OR generation_id = ''
                      OR published_at IS NULL
                  )
                """
            )
        except Exception:
            # Old workspaces should still come up even if this additive backfill is not permitted.
            return

    def _ensure_runtime_state_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.monitor_runtime_state, runtime_state_migration_columns()
        )

    def _ensure_drift_metric_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.drift_metrics,
            drift_metric_migration_columns(),
        )

    def _ensure_performance_metric_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.performance_metrics,
            performance_metric_migration_columns(),
        )

    def _ensure_daily_performance_profile_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.daily_performance_profiles,
            daily_performance_profile_migration_columns(),
        )

    def _ensure_daily_quality_profile_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.daily_quality_profiles,
            daily_quality_profile_migration_columns(),
        )

    def _ensure_daily_class_quality_profile_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.daily_class_quality_profiles,
            daily_class_quality_profile_migration_columns(),
        )

    def _ensure_daily_feature_profile_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.daily_feature_profiles,
            daily_feature_profile_migration_columns(),
        )

    def _ensure_daily_class_feature_profile_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.daily_class_feature_profiles,
            daily_class_feature_profile_migration_columns(),
        )

    def _ensure_daily_label_metric_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.daily_label_metrics,
            daily_label_metric_migration_columns(),
        )

    def _ensure_comparison_window_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.comparison_windows,
            comparison_window_migration_columns(),
        )

    def _monitor_needs_daily_label_metric_backfill(self, model_key: str) -> bool:
        generation_id = self.get_latest_published_generation_id(model_key)
        performance_filters = ["model_key = %s"]
        performance_params: list[object] = [model_key]
        daily_label_filters = ["model_key = %s"]
        daily_label_params: list[object] = [model_key]
        if generation_id:
            performance_filters.append("source_run_id = %s")
            performance_params.append(generation_id)
            daily_label_filters.append("source_run_id = %s")
            daily_label_params.append(generation_id)
        frame = self._warehouse.query_params(
            f"""
            SELECT
                CASE WHEN EXISTS (
                    SELECT 1
                    FROM {self._table_names.performance_metrics}
                    WHERE {" AND ".join(performance_filters)}
                    LIMIT 1
                ) THEN 1 ELSE 0 END AS has_performance_rows,
                CASE WHEN EXISTS (
                    SELECT 1
                    FROM {self._table_names.daily_label_metrics}
                    WHERE {" AND ".join(daily_label_filters)}
                    LIMIT 1
                ) THEN 1 ELSE 0 END AS has_daily_label_rows
            """,
            tuple([*performance_params, *daily_label_params]),
        )
        if frame.empty or not {"has_performance_rows", "has_daily_label_rows"}.issubset(
            frame.columns
        ):
            return False
        row = frame.iloc[0]
        has_performance_rows = bool(int(row.get("has_performance_rows", 0) or 0))
        has_daily_label_rows = bool(int(row.get("has_daily_label_rows", 0) or 0))
        return has_performance_rows and not has_daily_label_rows

    def needs_daily_label_metric_backfill(self, model_key: str) -> bool:
        return self._monitor_needs_daily_label_metric_backfill(model_key)

    def _queue_missing_daily_label_metric_backfills(self) -> None:
        try:
            configs = self.list_monitor_configs(status="active")
        except Exception as error:
            logger.warning(
                "Skipping daily label metric backfill queue; could not list active monitors: %s",
                error,
            )
            return
        if not configs:
            return
        queued_at = pd.Timestamp.now(tz=UTC).isoformat()
        for config in configs:
            if (
                not config.schedule_enabled
                or not config.has_labels
                or config.performance_cadence_preset in {"disabled", "manual"}
            ):
                continue
            try:
                needs_backfill = self._monitor_needs_daily_label_metric_backfill(config.model_key)
            except Exception as error:
                logger.warning(
                    "Could not check daily label metric backfill for %s: %s",
                    config.model_key,
                    error,
                )
                continue
            if not needs_backfill:
                continue
            existing = self.get_monitor_runtime_state(config.model_key)
            self.upsert_monitor_runtime_state(
                MonitorRuntimeState(
                    model_key=config.model_key,
                    bootstrap_status=(
                        existing.bootstrap_status
                        if existing and existing.bootstrap_status
                        else "completed"
                    ),
                    last_drift_refresh_at=existing.last_drift_refresh_at if existing else None,
                    last_performance_refresh_at=None,
                    next_drift_due_at=existing.next_drift_due_at if existing else None,
                    next_performance_due_at=queued_at,
                    last_label_watermark=None,
                    last_run_status=existing.last_run_status if existing else None,
                    last_run_error="Queued performance repair to populate daily labeled facts after schema migration.",
                    last_run_started_at=existing.last_run_started_at if existing else None,
                    last_run_completed_at=existing.last_run_completed_at if existing else None,
                    backoff_until=None,
                    consecutive_failures=0,
                )
            )

    def _ensure_quality_metric_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.quality_metrics,
            quality_metric_migration_columns(),
        )

    def _ensure_quality_history_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.quality_history,
            quality_history_migration_columns(),
        )

    def _ensure_performance_bin_spec_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.performance_bin_specs,
            performance_bin_spec_migration_columns(),
        )

    def _ensure_incident_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.incidents,
            incident_migration_columns(),
        )

    def _ensure_incident_history_columns(self) -> None:
        self._ensure_table_columns(
            self._table_names.incident_history,
            incident_history_migration_columns(),
        )

    def scan_source_table(
        self, table_name: str, preview_rows: int = 5
    ) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
        table_sql = quote_table(table_name)
        preview_rows = max(1, min(preview_rows, 20))
        schema = self._describe_source_table(table_name)
        columns = [str(value) for value in schema.get("col_name", pd.Series(dtype=str)).tolist()]
        preview = self._source_warehouse.query(f"SELECT * FROM {table_sql} LIMIT {preview_rows}")
        return columns, preview, schema

    def sample_bounded_rows(
        self,
        table_name: str,
        columns: list[str] | tuple[str, ...],
        *,
        max_total_rows: int = 2000,
    ) -> pd.DataFrame:
        table_sql = quote_table(table_name)
        selected_columns = [
            validate_single_identifier(str(column).strip())
            for column in dict.fromkeys(columns)
            if str(column).strip()
        ]
        if not selected_columns or max_total_rows <= 0:
            return pd.DataFrame(columns=selected_columns)
        projection_sql = ", ".join(quote_column(column) for column in selected_columns)
        hash_order_terms = ", ".join(
            f"COALESCE(CAST({quote_column(column)} AS STRING), '')" for column in selected_columns
        )
        return self._source_warehouse.query(
            f"""
            SELECT {projection_sql}
            FROM {table_sql}
            ORDER BY xxhash64({hash_order_terms})
            LIMIT {int(max_total_rows)}
            """
        )

    def sample_distinct_values(
        self, table_name: str, column_name: str, limit: int = 20
    ) -> list[str]:
        table_sql = quote_table(table_name)
        column_name = validate_single_identifier(column_name)
        limit = max(1, min(limit, 50))
        frame = self._source_warehouse.query(
            f"""
            SELECT DISTINCT {quote_column(column_name)} AS sampled_value
            FROM {table_sql}
            WHERE {quote_column(column_name)} IS NOT NULL
            LIMIT {limit}
            """
        )
        if frame.empty or "sampled_value" not in frame.columns:
            return []
        values: list[str] = []
        for value in frame["sampled_value"].tolist():
            text = str(value).strip()
            if text:
                values.append(text)
        return values

    def _source_filters(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        alias: str = "s",
    ) -> tuple[list[str], list[object]]:
        prefix = f"{alias}." if alias else ""
        filters: list[str] = []
        params: list[object] = []
        if config.model_id_value and config.contract.model_id_col:
            filters.append(
                f"{prefix}{quote_column(validate_identifier(config.contract.model_id_col))} = %s"
            )
            params.append(config.model_id_value)
        if config.model_version_value and config.contract.model_version_col:
            filters.append(
                f"{prefix}{quote_column(validate_identifier(config.contract.model_version_col))} = %s"
            )
            params.append(config.model_version_value)
        if start_date:
            filters.append(
                f"CAST({prefix}{quote_column(validate_identifier(config.contract.timestamp_col))} AS DATE) >= CAST(%s AS DATE)"
            )
            params.append(start_date)
        if end_date:
            filters.append(
                f"CAST({prefix}{quote_column(validate_identifier(config.contract.timestamp_col))} AS DATE) <= CAST(%s AS DATE)"
            )
            params.append(end_date)
        return filters, params

    def profile_labels_mapping(
        self,
        *,
        source_table: str,
        source_join_col: str,
        labels_table: str,
        labels_join_col: str,
        label_col: str,
        labels_order_col: str | None = None,
    ) -> dict[str, Any]:
        source_table_sql = quote_table(source_table)
        labels_table_sql = quote_table(labels_table)
        source_join_col = validate_single_identifier(source_join_col)
        labels_join_col = validate_single_identifier(labels_join_col)
        label_col = validate_single_identifier(label_col)
        order_col = validate_single_identifier(labels_order_col) if labels_order_col else None

        duplicate_keys = self._source_warehouse.query(
            f"""
            SELECT COUNT(*) AS duplicate_key_count
            FROM (
                SELECT {quote_column(labels_join_col)}
                FROM {labels_table_sql}
                GROUP BY {quote_column(labels_join_col)}
                HAVING COUNT(*) > 1
            ) duplicate_keys
            """
        )
        duplicate_key_count = (
            0 if duplicate_keys.empty else int(duplicate_keys.iloc[0]["duplicate_key_count"] or 0)
        )

        join_presence = self._source_warehouse.query(
            f"""
            SELECT
                COUNT(*) AS inference_rows,
                SUM(CASE WHEN l.{quote_column(labels_join_col)} IS NOT NULL THEN 1 ELSE 0 END) AS matched_rows,
                SUM(CASE WHEN l.{quote_column(labels_join_col)} IS NULL THEN 1 ELSE 0 END) AS unmatched_rows
            FROM {source_table_sql} s
            LEFT JOIN (
                SELECT DISTINCT {quote_column(labels_join_col)}
                FROM {labels_table_sql}
                WHERE {quote_column(labels_join_col)} IS NOT NULL
            ) l
                ON s.{quote_column(source_join_col)} = l.{quote_column(labels_join_col)}
            """
        )
        if join_presence.empty:
            inference_rows = matched_rows = unmatched_rows = 0
        else:
            row = join_presence.iloc[0]
            inference_rows = int(row.get("inference_rows", 0) or 0)
            matched_rows = int(row.get("matched_rows", 0) or 0)
            unmatched_rows = int(row.get("unmatched_rows", 0) or 0)

        label_values_frame = self._source_warehouse.query(
            f"""
            SELECT DISTINCT CAST({quote_column(label_col)} AS STRING) AS label_value
            FROM {labels_table_sql}
            WHERE {quote_column(label_col)} IS NOT NULL
            LIMIT 10
            """
        )
        distinct_label_values: list[str] = []
        if not label_values_frame.empty and "label_value" in label_values_frame.columns:
            for value in label_values_frame["label_value"].tolist():
                text = str(value).strip()
                if text and text not in distinct_label_values:
                    distinct_label_values.append(text)

        binary_compatible = bool(distinct_label_values) and set(distinct_label_values).issubset(
            {"0", "1"}
        )
        match_rate_pct = round((matched_rows / inference_rows) * 100, 2) if inference_rows else 0.0

        return {
            "inference_rows": inference_rows,
            "matched_rows": matched_rows,
            "unmatched_rows": unmatched_rows,
            "match_rate_pct": match_rate_pct,
            "duplicate_join_keys": duplicate_key_count,
            "distinct_label_values": tuple(distinct_label_values),
            "binary_compatible": binary_compatible,
            "order_column": order_col or "",
        }

    def upsert_monitor_config(self, config: MonitorConfig) -> None:
        quote_table(config.source_table)
        if config.labels_table:
            quote_table(config.labels_table)
        now = pd.Timestamp.utcnow().isoformat()
        feature_columns = array_literal(list(config.contract.feature_columns))
        slice_columns = array_literal(list(config.contract.slice_columns))
        categorical_columns = array_literal(list(config.contract.categorical_columns))
        performance_metric_names = array_literal(list(config.performance_metric_names))
        self._warehouse.execute_params(
            f"""
            MERGE INTO {self._table_names.monitor_configs} AS target
            USING (
                SELECT
                    %s AS model_key,
                    %s AS display_name,
                    %s AS source_table,
                    %s AS timestamp_col,
                    %s AS model_id_col,
                    %s AS model_id_value,
                    %s AS prediction_col,
                    %s AS model_version_col,
                    %s AS model_version_value,
                    %s AS prediction_score_col,
                    %s AS label_col,
                    %s AS entity_id_col,
                    {feature_columns} AS feature_columns,
                    {slice_columns} AS slice_columns,
                    {categorical_columns} AS categorical_columns,
                    %s AS baseline_kind,
                    %s AS baseline_n_days,
                    CAST(%s AS DATE) AS baseline_start,
                    CAST(%s AS DATE) AS baseline_end,
                    %s AS baseline_max_comparison_days,
                    %s AS problem_type,
                    %s AS labels_table,
                    %s AS labels_join_col,
                    %s AS labels_order_col,
                    {performance_metric_names} AS performance_metric_names,
                    %s AS default_performance_metric,
                    %s AS performance_binning_mode,
                    %s AS performance_binning_clip_percentile,
                    %s AS drift_cadence_preset,
                    %s AS performance_cadence_preset,
                    %s AS schedule_enabled,
                    CAST(%s AS STRING) AS threshold_overrides,
                    %s AS mlflow_experiment_name,
                    %s AS mlflow_experiment_id,
                    %s AS mlflow_run_id,
                    %s AS mlflow_registered_model_name,
                    %s AS mlflow_model_version,
                    %s AS created_by,
                    %s AS status,
                    CAST(%s AS TIMESTAMP) AS created_at,
                    CAST(%s AS TIMESTAMP) AS updated_at
            ) AS source
            ON target.model_key = source.model_key
            WHEN MATCHED THEN UPDATE SET
                display_name = source.display_name,
                source_table = source.source_table,
                timestamp_col = source.timestamp_col,
                model_id_col = source.model_id_col,
                model_id_value = source.model_id_value,
                prediction_col = source.prediction_col,
                model_version_col = source.model_version_col,
                model_version_value = source.model_version_value,
                prediction_score_col = source.prediction_score_col,
                label_col = source.label_col,
                entity_id_col = source.entity_id_col,
                feature_columns = source.feature_columns,
                slice_columns = source.slice_columns,
                categorical_columns = source.categorical_columns,
                baseline_kind = source.baseline_kind,
                baseline_n_days = source.baseline_n_days,
                baseline_start = source.baseline_start,
                baseline_end = source.baseline_end,
                baseline_max_comparison_days = source.baseline_max_comparison_days,
                problem_type = source.problem_type,
                labels_table = source.labels_table,
                labels_join_col = source.labels_join_col,
                labels_order_col = source.labels_order_col,
                performance_metric_names = source.performance_metric_names,
                default_performance_metric = source.default_performance_metric,
                performance_binning_mode = source.performance_binning_mode,
                performance_binning_clip_percentile = source.performance_binning_clip_percentile,
                drift_cadence_preset = source.drift_cadence_preset,
                performance_cadence_preset = source.performance_cadence_preset,
                schedule_enabled = source.schedule_enabled,
                threshold_overrides = source.threshold_overrides,
                mlflow_experiment_name = source.mlflow_experiment_name,
                mlflow_experiment_id = source.mlflow_experiment_id,
                mlflow_run_id = source.mlflow_run_id,
                mlflow_registered_model_name = source.mlflow_registered_model_name,
                mlflow_model_version = source.mlflow_model_version,
                created_by = source.created_by,
                status = source.status,
                updated_at = source.updated_at
            WHEN NOT MATCHED THEN INSERT (
                model_key, display_name, source_table,
                timestamp_col, model_id_col, model_id_value, prediction_col,
                model_version_col, model_version_value, prediction_score_col, label_col, entity_id_col,
                feature_columns, slice_columns, categorical_columns,
                baseline_kind, baseline_n_days, baseline_start, baseline_end, baseline_max_comparison_days,
                problem_type, labels_table, labels_join_col, labels_order_col,
                performance_metric_names, default_performance_metric,
                performance_binning_mode, performance_binning_clip_percentile,
                drift_cadence_preset, performance_cadence_preset, schedule_enabled, threshold_overrides,
                mlflow_experiment_name, mlflow_experiment_id, mlflow_run_id,
                mlflow_registered_model_name, mlflow_model_version,
                created_by, status,
                created_at, updated_at
            ) VALUES (
                source.model_key, source.display_name, source.source_table,
                source.timestamp_col, source.model_id_col, source.model_id_value, source.prediction_col,
                source.model_version_col, source.model_version_value, source.prediction_score_col, source.label_col, source.entity_id_col,
                source.feature_columns, source.slice_columns, source.categorical_columns,
                source.baseline_kind, source.baseline_n_days, source.baseline_start, source.baseline_end, source.baseline_max_comparison_days,
                source.problem_type, source.labels_table, source.labels_join_col, source.labels_order_col,
                source.performance_metric_names, source.default_performance_metric,
                source.performance_binning_mode, source.performance_binning_clip_percentile,
                source.drift_cadence_preset, source.performance_cadence_preset, source.schedule_enabled, source.threshold_overrides,
                source.mlflow_experiment_name, source.mlflow_experiment_id, source.mlflow_run_id,
                source.mlflow_registered_model_name, source.mlflow_model_version,
                source.created_by, source.status,
                source.created_at, source.updated_at
            )
            """,
            (
                config.model_key,
                config.display_name,
                config.source_table,
                config.contract.timestamp_col,
                config.contract.model_id_col or "",
                config.model_id_value or "",
                config.contract.prediction_col,
                config.contract.model_version_col or "",
                config.model_version_value or "",
                config.contract.prediction_score_col or "",
                config.contract.label_col or "",
                config.contract.entity_id_col or "",
                config.baseline.kind,
                config.baseline.n_days,
                config.baseline.baseline_start or None,
                config.baseline.baseline_end or None,
                config.baseline.max_comparison_days,
                config.problem_type,
                config.labels_table or "",
                config.labels_join_col or "",
                config.labels_order_col or "",
                config.default_performance_metric or "",
                config.performance_binning_mode,
                config.performance_binning_clip_percentile,
                config.drift_cadence_preset,
                config.performance_cadence_preset,
                config.schedule_enabled,
                json.dumps(config.threshold_overrides or {}),
                config.mlflow.experiment_name or "",
                config.mlflow.experiment_id or "",
                config.mlflow.run_id or "",
                config.mlflow.registered_model_name or "",
                config.mlflow.model_version or "",
                config.created_by,
                config.status,
                now,
                now,
            ),
        )
        self._sync_read_model()

    def _configs_from_frame(self, frame: pd.DataFrame) -> list[MonitorConfig]:
        configs: list[MonitorConfig] = []
        for _, row in frame.iterrows():
            try:
                configs.append(self._row_to_monitor_config(row))
            except (ValueError, TypeError) as error:
                logger.warning(
                    "Skipping invalid monitor_configs row for model_key=%r: %s",
                    _as_text(row.get("model_key")),
                    error,
                )
        return configs

    def list_monitor_configs(
        self, status: str | list[str] | tuple[str, ...] | None = "active"
    ) -> list[MonitorConfig]:
        where_sql, params = _monitor_status_filter(status)
        query = (
            f"SELECT * FROM {self._table_names.monitor_configs}{where_sql} ORDER BY updated_at DESC"
        )
        if params:
            frame = self._warehouse.query_params(query, params)
        else:
            frame = self._warehouse.query(query)
        configs = self._configs_from_frame(frame)
        requested_statuses = _normalized_status_values(status)
        if configs or not frame.empty or not requested_statuses:
            return configs

        fallback_query = (
            f"SELECT * FROM {self._table_names.monitor_configs} ORDER BY updated_at DESC"
        )
        fallback_frame = self._warehouse.query(fallback_query)
        fallback_configs = self._configs_from_frame(fallback_frame)
        if not fallback_configs:
            return []

        recovered = [config for config in fallback_configs if config.status in requested_statuses]
        if recovered:
            logger.warning(
                "status-filtered monitor config query returned no rows; recovered %s configs via unfiltered fallback in namespace %s",
                len(recovered),
                self._table_names.namespace,
            )
        return recovered

    def archive_monitor(self, model_key: str) -> None:
        if not self._monitor_exists(model_key):
            raise KeyError(f"Monitor {model_key!r} does not exist.")
        now = pd.Timestamp.utcnow().isoformat()
        self._warehouse.execute_params(
            f"""
            UPDATE {self._table_names.monitor_configs}
            SET status = 'inactive', updated_at = CAST(%s AS TIMESTAMP)
            WHERE model_key = %s
            """,
            (now, model_key),
        )
        self._sync_read_model()

    def restore_monitor(self, model_key: str) -> None:
        if not self._monitor_exists(model_key):
            raise KeyError(f"Monitor {model_key!r} does not exist.")
        now = pd.Timestamp.utcnow().isoformat()
        self._warehouse.execute_params(
            f"""
            UPDATE {self._table_names.monitor_configs}
            SET status = 'active', updated_at = CAST(%s AS TIMESTAMP)
            WHERE model_key = %s
            """,
            (now, model_key),
        )
        self._sync_read_model()

    def delete_monitor(self, model_key: str) -> None:
        if not self._monitor_exists(model_key):
            raise KeyError(f"Monitor {model_key!r} does not exist.")
        if str(getattr(self._table_names, "catalog", "") or "").strip().lower() == "hive_metastore":
            raise PermanentDeleteUnsupportedError(
                "Permanent delete requires Unity Catalog control-plane tables so the cleanup can run atomically. "
                "Archive this monitor instead, or move the Model Landscape control plane to a Unity Catalog managed schema before deleting."
            )
        table_names = (
            self._table_names.monitor_runtime_state,
            self._table_names.refresh_runs,
            self._table_names.comparison_windows,
            self._table_names.drift_metrics,
            self._table_names.quality_metrics,
            self._table_names.quality_history,
            self._table_names.daily_quality_profiles,
            self._table_names.daily_class_quality_profiles,
            self._table_names.daily_feature_profiles,
            self._table_names.daily_class_feature_profiles,
            self._table_names.performance_metrics,
            self._table_names.daily_performance_profiles,
            self._table_names.daily_label_metrics,
            self._table_names.performance_bin_specs,
            self._table_names.incidents,
            self._table_names.incident_history,
            self._table_names.incident_actions,
            self._table_names.monitor_configs,
        )
        statements = [
            f"DELETE FROM {table_name} WHERE model_key = %s;" for table_name in table_names
        ]
        atomic_sql = "\n".join(statements)
        try:
            self._warehouse.execute_atomic_params(atomic_sql, (model_key,) * len(table_names))
        except Exception as error:
            logger.exception("Atomic delete failed for %s", model_key, exc_info=error)
            raise RuntimeError(
                "Atomic monitor delete failed; no partial delete was applied."
            ) from error
        self._sync_read_model()

    def _monitor_exists(self, model_key: str) -> bool:
        frame = self._warehouse.query_params(
            f"""
            SELECT 1 AS found
            FROM {self._table_names.monitor_configs}
            WHERE model_key = %s
            LIMIT 1
            """,
            (model_key,),
        )
        return not frame.empty

    def _row_to_monitor_config(self, row: pd.Series) -> MonitorConfig:
        contract = InferenceContract(
            timestamp_col=_as_text(row.get("timestamp_col")),
            prediction_col=_as_text(row.get("prediction_col")),
            model_id_col=_as_text(row.get("model_id_col")) or None,
            model_version_col=_as_text(row.get("model_version_col")) or None,
            prediction_score_col=_as_text(row.get("prediction_score_col")) or None,
            label_col=_as_text(row.get("label_col")) or None,
            entity_id_col=_as_text(row.get("entity_id_col")) or None,
            feature_columns=parse_string_array(row.get("feature_columns")),
            slice_columns=parse_string_array(row.get("slice_columns")),
            categorical_columns=parse_string_array(row.get("categorical_columns")),
        )
        baseline = BaselinePolicy(
            kind=_as_text(row.get("baseline_kind")) or "rolling",
            n_days=int(row.get("baseline_n_days", 7) or 7),
            baseline_start=_as_text(row.get("baseline_start")) or None,
            baseline_end=_as_text(row.get("baseline_end")) or None,
            max_comparison_days=int(row.get("baseline_max_comparison_days", 90) or 90),
        )
        return MonitorConfig(
            model_key=_as_text(row.get("model_key")),
            display_name=_as_text(row.get("display_name")),
            source_table=_as_text(row.get("source_table")),
            contract=contract,
            baseline=baseline,
            problem_type=_as_text(row.get("problem_type")) or "classification",
            model_id_value=_as_text(row.get("model_id_value")) or None,
            model_version_value=_as_text(row.get("model_version_value")) or None,
            labels_table=_as_text(row.get("labels_table")) or None,
            labels_join_col=_as_text(row.get("labels_join_col")) or None,
            labels_order_col=_as_text(row.get("labels_order_col")) or None,
            performance_metric_names=parse_string_array(row.get("performance_metric_names")),
            default_performance_metric=_as_text(row.get("default_performance_metric")) or None,
            performance_binning_mode=_as_text(row.get("performance_binning_mode")) or "quantile",
            performance_binning_clip_percentile=_as_float(
                row.get("performance_binning_clip_percentile")
            ),
            drift_cadence_preset=_as_text(row.get("drift_cadence_preset")) or "6h",
            performance_cadence_preset=(
                _as_text(row.get("performance_cadence_preset"))
                or ("daily_7d_repair" if contract.label_col else "disabled")
            ),
            schedule_enabled=_as_bool(row.get("schedule_enabled"), default=True),
            threshold_overrides=_safe_json_dict(row.get("threshold_overrides")),
            mlflow=MLflowLineage(
                experiment_name=_as_text(row.get("mlflow_experiment_name")) or None,
                experiment_id=_as_text(row.get("mlflow_experiment_id")) or None,
                run_id=_as_text(row.get("mlflow_run_id")) or None,
                registered_model_name=_as_text(row.get("mlflow_registered_model_name")) or None,
                model_version=_as_text(row.get("mlflow_model_version")) or None,
            ),
            created_by=_as_text(row.get("created_by")) or "app",
            status=_as_text(row.get("status")) or "active",
        )

    def _row_to_runtime_state(self, row: pd.Series) -> MonitorRuntimeState:
        return MonitorRuntimeState(
            model_key=_as_text(row.get("model_key")),
            bootstrap_status=_as_text(row.get("bootstrap_status")) or "pending",
            last_drift_refresh_at=_as_text(row.get("last_drift_refresh_at")) or None,
            last_performance_refresh_at=_as_text(row.get("last_performance_refresh_at")) or None,
            next_drift_due_at=_as_text(row.get("next_drift_due_at")) or None,
            next_performance_due_at=_as_text(row.get("next_performance_due_at")) or None,
            last_label_watermark=_as_text(row.get("last_label_watermark")) or None,
            last_run_status=_as_text(row.get("last_run_status")) or None,
            last_run_error=_as_text(row.get("last_run_error")) or None,
            last_run_started_at=_as_text(row.get("last_run_started_at")) or None,
            last_run_completed_at=_as_text(row.get("last_run_completed_at")) or None,
            backoff_until=_as_text(row.get("backoff_until")) or None,
            consecutive_failures=_as_optional_int(row.get("consecutive_failures")) or 0,
        )

    def list_monitor_runtime_states(
        self, model_keys: list[str] | None = None
    ) -> dict[str, MonitorRuntimeState]:
        if model_keys:
            placeholders = ", ".join(["%s"] * len(model_keys))
            frame = self._warehouse.query_params(
                f"""
                SELECT *
                FROM {self._table_names.monitor_runtime_state}
                WHERE model_key IN ({placeholders})
                """,
                tuple(model_keys),
            )
        else:
            frame = self._warehouse.query(
                f"SELECT * FROM {self._table_names.monitor_runtime_state}"
            )
        if frame.empty:
            return {}
        return {
            state.model_key: state
            for state in (self._row_to_runtime_state(row) for _, row in frame.iterrows())
        }

    def get_monitor_runtime_state(self, model_key: str) -> MonitorRuntimeState | None:
        states = self.list_monitor_runtime_states([model_key])
        return states.get(model_key)

    def upsert_monitor_runtime_state(
        self,
        state: MonitorRuntimeState,
        *,
        expected_owner_run_id: str | None = None,
        expected_owner_revision: int | None = None,
    ) -> None:
        if expected_owner_revision is not None and expected_owner_run_id is None:
            raise ValueError("expected_owner_revision requires expected_owner_run_id.")
        if expected_owner_run_id is not None:
            if expected_owner_revision is not None:
                where_clause = "WHERE model_key = %s AND owner_run_id = %s AND owner_revision = %s"
                guard_params: tuple[object, ...] = (
                    state.model_key,
                    expected_owner_run_id,
                    int(expected_owner_revision),
                )
            else:
                where_clause = (
                    "WHERE model_key = %s "
                    "AND (owner_run_id = %s OR owner_run_id IS NULL OR owner_run_id = '')"
                )
                guard_params = (state.model_key, expected_owner_run_id)
            self._warehouse.execute_params(
                f"""
                UPDATE {self._table_names.monitor_runtime_state}
                SET
                    bootstrap_status = %s,
                    last_drift_refresh_at = CAST(%s AS TIMESTAMP),
                    last_performance_refresh_at = CAST(%s AS TIMESTAMP),
                    next_drift_due_at = CAST(%s AS TIMESTAMP),
                    next_performance_due_at = CAST(%s AS TIMESTAMP),
                    last_label_watermark = %s,
                    last_run_status = %s,
                    last_run_error = %s,
                    last_run_started_at = CAST(%s AS TIMESTAMP),
                    last_run_completed_at = CAST(%s AS TIMESTAMP),
                    backoff_until = CAST(%s AS TIMESTAMP),
                    consecutive_failures = %s
                {where_clause}
                """,
                (
                    state.bootstrap_status,
                    state.last_drift_refresh_at,
                    state.last_performance_refresh_at,
                    state.next_drift_due_at,
                    state.next_performance_due_at,
                    state.last_label_watermark or "",
                    state.last_run_status or "",
                    state.last_run_error or "",
                    state.last_run_started_at,
                    state.last_run_completed_at,
                    state.backoff_until,
                    state.consecutive_failures,
                    *guard_params,
                ),
            )
            return

        self._warehouse.execute_params(
            f"""
            MERGE INTO {self._table_names.monitor_runtime_state} AS target
            USING (
                SELECT
                    %s AS model_key,
                    %s AS bootstrap_status,
                    CAST(%s AS TIMESTAMP) AS last_drift_refresh_at,
                    CAST(%s AS TIMESTAMP) AS last_performance_refresh_at,
                    CAST(%s AS TIMESTAMP) AS next_drift_due_at,
                    CAST(%s AS TIMESTAMP) AS next_performance_due_at,
                    %s AS last_label_watermark,
                    %s AS last_run_status,
                    %s AS last_run_error,
                    CAST(%s AS TIMESTAMP) AS last_run_started_at,
                    CAST(%s AS TIMESTAMP) AS last_run_completed_at,
                    CAST(%s AS TIMESTAMP) AS backoff_until,
                    %s AS consecutive_failures
            ) AS source
            ON target.model_key = source.model_key
            WHEN MATCHED THEN UPDATE SET
                bootstrap_status = source.bootstrap_status,
                last_drift_refresh_at = source.last_drift_refresh_at,
                last_performance_refresh_at = source.last_performance_refresh_at,
                next_drift_due_at = source.next_drift_due_at,
                next_performance_due_at = source.next_performance_due_at,
                last_label_watermark = source.last_label_watermark,
                last_run_status = source.last_run_status,
                last_run_error = source.last_run_error,
                last_run_started_at = source.last_run_started_at,
                last_run_completed_at = source.last_run_completed_at,
                backoff_until = source.backoff_until,
                consecutive_failures = source.consecutive_failures
            WHEN NOT MATCHED THEN INSERT (
                model_key, bootstrap_status,
                last_drift_refresh_at, last_performance_refresh_at,
                next_drift_due_at, next_performance_due_at,
                last_label_watermark, last_run_status, last_run_error,
                last_run_started_at, last_run_completed_at,
                backoff_until, consecutive_failures
            ) VALUES (
                source.model_key, source.bootstrap_status,
                source.last_drift_refresh_at, source.last_performance_refresh_at,
                source.next_drift_due_at, source.next_performance_due_at,
                source.last_label_watermark, source.last_run_status, source.last_run_error,
                source.last_run_started_at, source.last_run_completed_at,
                source.backoff_until, source.consecutive_failures
            )
            """,
            (
                state.model_key,
                state.bootstrap_status,
                state.last_drift_refresh_at,
                state.last_performance_refresh_at,
                state.next_drift_due_at,
                state.next_performance_due_at,
                state.last_label_watermark or "",
                state.last_run_status or "",
                state.last_run_error or "",
                state.last_run_started_at,
                state.last_run_completed_at,
                state.backoff_until,
                state.consecutive_failures,
            ),
        )

    def _read_refresh_lease_rows(self, model_key: str) -> pd.DataFrame:
        return self._warehouse.query_params(
            f"""
            SELECT owner_run_id, owner_revision, lease_expires_at
            FROM {self._table_names.monitor_runtime_state}
            WHERE model_key = %s
            """,
            (model_key,),
        )

    def acquire_refresh_lease(
        self,
        *,
        model_key: str,
        run_id: str,
        lease_seconds: int,
        now: str | None = None,
    ) -> int | None:
        now_ts = _parse_utc_timestamp(now) or pd.Timestamp.now(tz=UTC)
        now_iso = now_ts.isoformat(timespec="microseconds")
        expires_iso = (now_ts + timedelta(seconds=max(int(lease_seconds), 1))).isoformat(
            timespec="microseconds"
        )
        merge_sql = f"""
            MERGE INTO {self._table_names.monitor_runtime_state} AS target
            USING (
                SELECT
                    %s AS model_key,
                    %s AS owner_run_id,
                    CAST(%s AS TIMESTAMP) AS lease_expires_at,
                    CAST(%s AS TIMESTAMP) AS now_ts
            ) AS source
            ON target.model_key = source.model_key
            WHEN MATCHED AND (
                target.owner_run_id IS NULL
                OR target.owner_run_id = ''
                OR target.owner_run_id = source.owner_run_id
                OR target.lease_expires_at IS NULL
                OR target.lease_expires_at <= source.now_ts
            ) THEN UPDATE SET
                owner_run_id = source.owner_run_id,
                owner_revision = COALESCE(target.owner_revision, 0) + 1,
                lease_expires_at = source.lease_expires_at
            WHEN NOT MATCHED THEN INSERT (
                model_key,
                bootstrap_status,
                consecutive_failures,
                owner_run_id,
                owner_revision,
                lease_expires_at
            ) VALUES (
                source.model_key,
                'pending',
                0,
                source.owner_run_id,
                CAST(1 AS BIGINT),
                source.lease_expires_at
            )
        """
        merge_params = (model_key, run_id, expires_iso, now_iso)
        for attempt in range(1, _LEASE_ACQUIRE_MAX_ATTEMPTS + 1):
            try:
                self._warehouse.execute_params(merge_sql, merge_params)
                break
            except Exception as error:
                if not _is_concurrent_write_error(error):
                    raise
                if attempt >= _LEASE_ACQUIRE_MAX_ATTEMPTS:
                    logger.info(
                        "Refresh lease acquisition exhausted %s retries due to concurrent write "
                        "contention for %s (run_id=%s): %s",
                        _LEASE_ACQUIRE_MAX_ATTEMPTS,
                        model_key,
                        run_id,
                        error,
                    )
                    return None
                logger.info(
                    "Retrying refresh lease acquisition for %s (run_id=%s, attempt %s/%s) "
                    "after concurrent write conflict: %s",
                    model_key,
                    run_id,
                    attempt,
                    _LEASE_ACQUIRE_MAX_ATTEMPTS,
                    error,
                )
                time.sleep(_LEASE_ACQUIRE_RETRY_BASE_SECONDS * attempt)

        frame = self._read_refresh_lease_rows(model_key)
        if frame.empty or not {"owner_run_id", "owner_revision"}.issubset(frame.columns):
            return None
        active_owners: list[tuple[str, int]] = []
        for _, row in frame.iterrows():
            persisted_owner = _as_text(row.get("owner_run_id")).strip()
            persisted_revision = _as_optional_int(row.get("owner_revision"))
            if persisted_owner and persisted_revision is not None and persisted_revision > 0:
                active_owners.append((persisted_owner, persisted_revision))
        if not active_owners:
            return None
        distinct_owners = {owner for owner, _ in active_owners}
        if distinct_owners != {run_id}:
            if run_id in distinct_owners:
                try:
                    self.release_refresh_lease(model_key=model_key, run_id=run_id)
                except Exception as release_error:
                    logger.warning(
                        "Failed to release conflicted duplicate lease row for %s (run_id=%s): %s",
                        model_key,
                        run_id,
                        release_error,
                    )
            return None
        return max(revision for _, revision in active_owners)

    def verify_refresh_lease(
        self,
        *,
        model_key: str,
        run_id: str,
        owner_revision: int,
        now: str | None = None,
    ) -> bool:
        now_ts = _parse_utc_timestamp(now) or pd.Timestamp.now(tz=UTC)
        now_iso = now_ts.isoformat(timespec="microseconds")
        frame = self._warehouse.query_params(
            f"""
            SELECT
                owner_run_id,
                owner_revision,
                CASE
                    WHEN lease_expires_at IS NOT NULL
                     AND lease_expires_at > CAST(%s AS TIMESTAMP)
                    THEN 1
                    ELSE 0
                END AS lease_active
            FROM {self._table_names.monitor_runtime_state}
            WHERE model_key = %s
            """,
            (now_iso, model_key),
        )
        if frame.empty or not {"owner_run_id", "owner_revision"}.issubset(frame.columns):
            return False
        expected_revision = int(owner_revision)
        has_sql_active = "lease_active" in frame.columns
        matching_revisions: list[int] = []
        for _, row in frame.iterrows():
            persisted_owner = _as_text(row.get("owner_run_id")).strip()
            if not persisted_owner:
                continue
            if persisted_owner != run_id:
                return False
            persisted_revision = _as_optional_int(row.get("owner_revision"))
            if persisted_revision is None or persisted_revision <= 0:
                return False
            if has_sql_active:
                active_flag = _as_optional_int(row.get("lease_active"))
                if active_flag != 1:
                    return False
            else:
                expires_ts = _parse_utc_timestamp(row.get("lease_expires_at"))
                if expires_ts is None or expires_ts <= now_ts:
                    return False
            matching_revisions.append(persisted_revision)
        if not matching_revisions:
            return False
        return max(matching_revisions) == expected_revision

    def release_refresh_lease(
        self,
        *,
        model_key: str,
        run_id: str,
        owner_revision: int | None = None,
    ) -> None:
        filters = ["model_key = %s", "owner_run_id = %s"]
        params: list[object] = [model_key, run_id]
        if owner_revision is not None:
            filters.append("owner_revision <= %s")
            params.append(int(owner_revision))
        self._warehouse.execute_params(
            f"""
            UPDATE {self._table_names.monitor_runtime_state}
            SET
                owner_run_id = '',
                owner_revision = COALESCE(owner_revision, 0) + 1,
                lease_expires_at = CAST(NULL AS TIMESTAMP)
            WHERE {" AND ".join(filters)}
            """,
            tuple(params),
        )

    def ensure_monitor_runtime_state(self, config: MonitorConfig) -> MonitorRuntimeState:
        existing = self.get_monitor_runtime_state(config.model_key)
        now = pd.Timestamp.now(tz=UTC).isoformat()
        bootstrap_completed = bool(
            self.get_latest_published_generation_id(config.model_key)
            or not self._warehouse.query_params(
                f"""
                SELECT 1 AS found
                FROM {self._table_names.comparison_windows}
                WHERE model_key = %s
                LIMIT 1
                """,
                (config.model_key,),
            ).empty
        )
        state = MonitorRuntimeState(
            model_key=config.model_key,
            bootstrap_status=(
                "completed"
                if bootstrap_completed
                else (
                    existing.bootstrap_status
                    if existing and existing.bootstrap_status
                    else "pending"
                )
            ),
            last_drift_refresh_at=existing.last_drift_refresh_at if existing else None,
            last_performance_refresh_at=existing.last_performance_refresh_at if existing else None,
            next_drift_due_at=now if config.schedule_enabled else None,
            next_performance_due_at=(
                now
                if config.schedule_enabled
                and config.has_labels
                and config.performance_cadence_preset != "disabled"
                else None
            ),
            last_label_watermark=existing.last_label_watermark if existing else None,
            last_run_status=existing.last_run_status if existing else None,
            last_run_error=existing.last_run_error if existing else None,
            last_run_started_at=existing.last_run_started_at if existing else None,
            last_run_completed_at=existing.last_run_completed_at if existing else None,
            backoff_until=existing.backoff_until if existing else None,
            consecutive_failures=existing.consecutive_failures if existing else 0,
        )
        self.upsert_monitor_runtime_state(state)
        return state

    def mark_monitor_bootstrap_pending(self, config: MonitorConfig) -> MonitorRuntimeState:
        existing = self.get_monitor_runtime_state(config.model_key)
        now = pd.Timestamp.now(tz=UTC).isoformat()
        state = MonitorRuntimeState(
            model_key=config.model_key,
            bootstrap_status="pending",
            last_drift_refresh_at=existing.last_drift_refresh_at if existing else None,
            last_performance_refresh_at=existing.last_performance_refresh_at if existing else None,
            next_drift_due_at=now if config.schedule_enabled else None,
            next_performance_due_at=(
                now
                if config.schedule_enabled
                and config.has_labels
                and config.performance_cadence_preset != "disabled"
                else None
            ),
            last_label_watermark=existing.last_label_watermark if existing else None,
            last_run_status=None,
            last_run_error=None,
            last_run_started_at=None,
            last_run_completed_at=None,
            backoff_until=None,
            consecutive_failures=0,
        )
        self.upsert_monitor_runtime_state(state)
        return state

    def validate_monitor_source(self, config: MonitorConfig) -> None:
        source_table_sql = quote_table(config.source_table)
        if config.model_version_value and not config.contract.model_version_col:
            raise ValueError("Model Version Value requires a mapped Model Version Column.")

        if config.model_id_value and not config.contract.model_id_col:
            raise ValueError("Monitored Model ID Value requires a mapped Model ID Column.")

        # Always execute a zero-row SELECT as the signed-in user so saving a
        # monitor never bypasses OBO SELECT permissions (even when model_id_col
        # is None or model_id_value is already set).
        source_projection = ", ".join(quote_column(col) for col in _mapped_source_columns(config))
        self._source_warehouse.query(
            f"SELECT {source_projection} FROM {source_table_sql} WHERE 1=0"
        )

        if config.contract.model_id_col and not config.model_id_value:
            distinct_models = self._source_warehouse.query(
                f"""
                SELECT COUNT(DISTINCT {quote_column(validate_single_identifier(config.contract.model_id_col))}) AS distinct_model_ids
                FROM {source_table_sql}
                """
            )
            distinct_count = (
                0
                if distinct_models.empty
                else int(distinct_models.iloc[0]["distinct_model_ids"] or 0)
            )
            if distinct_count > 1:
                raise ValueError(
                    "Source table contains multiple model_id values. Set Monitored Model ID Value so this monitor targets one model."
                )

        if not config.labels_table:
            return

        labels_table_sql = quote_table(config.labels_table)
        source_columns = self._source_warehouse.get_columns(config.source_table)
        source_join_col = _resolve_source_labels_join_col(
            source_columns,
            config.contract.entity_id_col,
            config.labels_join_col,
        )
        if not (config.contract.label_col and config.labels_join_col and source_join_col):
            raise ValueError(
                "External labels require External Label Column, External Labels Join Column, and either Entity ID Column or the same join column name in the inference table."
            )

        label_columns = set(self._source_warehouse.get_columns(config.labels_table))
        required_columns = {
            config.contract.label_col,
            config.labels_join_col,
        }
        if config.labels_order_col:
            required_columns.add(config.labels_order_col)
        missing = sorted(
            column for column in required_columns if column and column not in label_columns
        )
        if missing:
            raise ValueError(f"External labels table is missing required columns: {missing}")

        label_select_cols: list[str] = []
        for col in (config.labels_join_col, config.contract.label_col, config.labels_order_col):
            if col:
                cleaned = validate_single_identifier(col)
                if cleaned not in label_select_cols:
                    label_select_cols.append(cleaned)
        labels_projection = ", ".join(quote_column(col) for col in label_select_cols)
        self._source_warehouse.query(
            f"SELECT {labels_projection} FROM {labels_table_sql} WHERE 1=0"
        )

        if config.labels_order_col:
            return

        duplicate_keys = self._source_warehouse.query(
            f"""
            SELECT COUNT(*) AS duplicate_key_count
            FROM (
                SELECT {quote_column(validate_single_identifier(config.labels_join_col))}
                FROM {labels_table_sql}
                GROUP BY {quote_column(validate_single_identifier(config.labels_join_col))}
                HAVING COUNT(*) > 1
            ) duplicate_keys
            """
        )
        duplicate_count = (
            0 if duplicate_keys.empty else int(duplicate_keys.iloc[0]["duplicate_key_count"] or 0)
        )
        if duplicate_count > 0:
            raise ValueError(
                "External labels table contains duplicate join keys. Provide External Labels Order Column so Model Landscape can pick the latest label."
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
        self.validate_monitor_source(config)
        source_table_sql = quote_table(config.source_table)
        ts_col = validate_single_identifier(config.contract.timestamp_col)

        select_columns = [
            config.contract.timestamp_col,
            config.contract.prediction_col,
        ]
        if config.contract.model_id_col:
            select_columns.append(config.contract.model_id_col)
        optional_source_columns = [
            config.contract.model_version_col,
            config.contract.prediction_score_col,
            config.contract.entity_id_col,
        ]
        for column in optional_source_columns:
            if column:
                select_columns.append(column)
        for column in feature_columns or config.contract.feature_columns:
            select_columns.append(column)
        source_label_column = None
        if config.contract.label_col and not config.labels_table:
            source_label_column = config.contract.label_col
            select_columns.append(config.contract.label_col)
        source_columns = (
            self._source_warehouse.get_columns(config.source_table) if config.labels_table else []
        )
        source_join_col = _resolve_source_labels_join_col(
            source_columns,
            config.contract.entity_id_col,
            config.labels_join_col,
        )
        if (
            config.labels_table
            and config.contract.label_col
            and source_join_col
            and config.labels_join_col
        ):
            select_columns.append(source_join_col)

        deduped_columns = list(dict.fromkeys(select_columns))
        source_projection = ", ".join(
            f"s.{quote_column(validate_identifier(column))} AS {quote_column(validate_identifier(column))}"
            for column in deduped_columns
        )

        label_projection = ""
        join_sql = ""
        if (
            config.labels_table
            and config.contract.label_col
            and source_join_col
            and config.labels_join_col
        ):
            labels_table_sql = quote_table(config.labels_table)
            label_col = validate_single_identifier(config.contract.label_col)
            join_col = validate_single_identifier(config.labels_join_col)
            label_projection = f", l.{quote_column(label_col)} AS {quote_column(label_col)}"
            if config.labels_order_col:
                order_col = validate_single_identifier(config.labels_order_col)
                join_source = f"""
                    (
                        SELECT {quote_column(join_col)}, {quote_column(label_col)}
                        FROM (
                            SELECT
                                {quote_column(join_col)},
                                {quote_column(label_col)},
                                ROW_NUMBER() OVER (
                                    PARTITION BY {quote_column(join_col)}
                                    ORDER BY {quote_column(order_col)} DESC
                                ) AS {quote_column("model_landscape_label_rank")}
                            FROM {labels_table_sql}
                        ) ranked_labels
                        WHERE {quote_column("model_landscape_label_rank")} = 1
                    ) l
                """
            else:
                join_source = f"{labels_table_sql} l"
            join_sql = (
                f" LEFT JOIN {join_source}"
                f" ON s.{quote_column(source_join_col)}"
                f" = l.{quote_column(join_col)}"
            )

        filters, params = self._source_filters(
            config, start_date=start_date, end_date=end_date, alias="s"
        )
        where_sql = f" WHERE {' AND '.join(filters)}" if filters else ""

        source_from_sql = f"{source_table_sql} s"
        if (sample_rows_per_day and sample_rows_per_day > 0) or (
            max_total_rows and max_total_rows > 0
        ):
            sample_limit = (
                int(sample_rows_per_day)
                if sample_rows_per_day and sample_rows_per_day > 0
                else None
            )
            total_limit = int(max_total_rows) if max_total_rows and max_total_rows > 0 else None
            sample_columns = ", ".join(
                quote_column(validate_identifier(column)) for column in deduped_columns
            )
            sample_filters, _ = self._source_filters(
                config, start_date=start_date, end_date=end_date, alias=""
            )
            sample_where_sql = f" WHERE {' AND '.join(sample_filters)}" if sample_filters else ""
            hash_columns = [config.contract.timestamp_col, config.contract.prediction_col]
            if config.contract.model_id_col:
                hash_columns.append(config.contract.model_id_col)
            if config.contract.entity_id_col:
                hash_columns.append(config.contract.entity_id_col)
            hash_order_terms = ", ".join(
                f"COALESCE(CAST({quote_column(validate_identifier(column))} AS STRING), '')"
                for column in dict.fromkeys(hash_columns)
                if column
            )
            if sample_limit is not None:
                sample_where_limit_sql = (
                    f"WHERE {quote_column('model_landscape_sample_rank')} <= {sample_limit}"
                )
                total_limit_sql = (
                    f"ORDER BY xxhash64({hash_order_terms}) LIMIT {total_limit}"
                    if total_limit
                    else ""
                )
                source_from_sql = f"""
                    (
                        SELECT {sample_columns}
                        FROM (
                            SELECT
                                {sample_columns},
                                ROW_NUMBER() OVER (
                                    PARTITION BY CAST({quote_column(ts_col)} AS DATE)
                                    ORDER BY xxhash64({hash_order_terms})
                                ) AS {quote_column("model_landscape_sample_rank")}
                            FROM {source_table_sql}
                            {sample_where_sql}
                        ) sampled_source
                        {sample_where_limit_sql}
                        {total_limit_sql}
                    ) s
                """
            else:
                total_limit_sql = (
                    f"ORDER BY xxhash64({hash_order_terms}) LIMIT {total_limit}"
                    if total_limit
                    else ""
                )
                source_from_sql = f"""
                    (
                        SELECT {sample_columns}
                        FROM {source_table_sql}
                        {sample_where_sql}
                        {total_limit_sql}
                    ) s
                """
            params = list(
                self._source_filters(config, start_date=start_date, end_date=end_date, alias="")[1]
            )
            where_sql = ""

        query = f"""
            SELECT {source_projection}{label_projection}
            FROM {source_from_sql}
            {join_sql}
            {where_sql}
            ORDER BY s.{quote_column(ts_col)}
        """
        frame = (
            self._source_warehouse.query_params(query, tuple(params))
            if params
            else self._source_warehouse.query(query)
        )
        if source_label_column and source_label_column not in frame.columns:
            frame[source_label_column] = pd.NA
        return frame

    def get_source_daily_label_metric_rows(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        self.validate_monitor_source(config)
        if not config.contract.label_col:
            return []

        source_table_sql = quote_table(config.source_table)
        ts_col = quote_column(validate_single_identifier(config.contract.timestamp_col))
        prediction_expr = (
            f"s.{quote_column(validate_single_identifier(config.contract.prediction_col))}"
        )
        score_expr = None
        if config.contract.prediction_score_col:
            score_expr = f"s.{quote_column(validate_single_identifier(config.contract.prediction_score_col))}"

        label_expr = None
        join_sql = ""
        source_columns = (
            self._source_warehouse.get_columns(config.source_table) if config.labels_table else []
        )
        source_join_col = _resolve_source_labels_join_col(
            source_columns,
            config.contract.entity_id_col,
            config.labels_join_col,
        )
        if (
            config.labels_table
            and config.contract.label_col
            and source_join_col
            and config.labels_join_col
        ):
            labels_table_sql = quote_table(config.labels_table)
            label_col = validate_single_identifier(config.contract.label_col)
            join_col = validate_single_identifier(config.labels_join_col)
            label_expr = f"l.{quote_column(label_col)}"
            if config.labels_order_col:
                order_col = validate_single_identifier(config.labels_order_col)
                join_source = f"""
                    (
                        SELECT {quote_column(join_col)}, {quote_column(label_col)}
                        FROM (
                            SELECT
                                {quote_column(join_col)},
                                {quote_column(label_col)},
                                ROW_NUMBER() OVER (
                                    PARTITION BY {quote_column(join_col)}
                                    ORDER BY {quote_column(order_col)} DESC
                                ) AS {quote_column("model_landscape_label_rank")}
                            FROM {labels_table_sql}
                        ) ranked_labels
                        WHERE {quote_column("model_landscape_label_rank")} = 1
                    ) l
                """
            else:
                join_source = f"{labels_table_sql} l"
            join_sql = (
                f" LEFT JOIN {join_source}"
                f" ON s.{quote_column(source_join_col)}"
                f" = l.{quote_column(join_col)}"
            )
        elif config.contract.label_col:
            label_expr = f"s.{quote_column(validate_single_identifier(config.contract.label_col))}"

        if not label_expr:
            return []

        filters, params = self._source_filters(
            config, start_date=start_date, end_date=end_date, alias="s"
        )
        where_sql = f" WHERE {' AND '.join(filters)}" if filters else ""
        pred_binary_expr = _sql_binary_prediction_expression(
            prediction_expr, score_expression=score_expr
        )
        label_binary_expr = _sql_binary_indicator(label_expr)
        frame = self._source_warehouse.query_params(
            f"""
            WITH classified AS (
                SELECT
                    CAST(s.{ts_col} AS DATE) AS profile_date,
                    {pred_binary_expr} AS pred_binary,
                    {label_binary_expr} AS label_binary
                FROM {source_table_sql} s
                {join_sql}
                {where_sql}
            )
            SELECT
                CAST(profile_date AS STRING) AS profile_date,
                SUM(CASE WHEN label_binary = 1 AND pred_binary = 1 THEN 1 ELSE 0 END) AS tp,
                SUM(CASE WHEN label_binary = 0 AND pred_binary = 1 THEN 1 ELSE 0 END) AS fp,
                SUM(CASE WHEN label_binary = 1 AND pred_binary = 0 THEN 1 ELSE 0 END) AS fn,
                SUM(CASE WHEN label_binary = 0 AND pred_binary = 0 THEN 1 ELSE 0 END) AS tn
            FROM classified
            WHERE pred_binary IS NOT NULL AND label_binary IS NOT NULL
            GROUP BY profile_date
            ORDER BY profile_date
            """,
            tuple(params),
        )
        if frame.empty:
            return []

        rows: list[dict[str, Any]] = []
        for _, row in frame.iterrows():
            tp = int(row.get("tp") or 0)
            fp = int(row.get("fp") or 0)
            fn = int(row.get("fn") or 0)
            tn = int(row.get("tn") or 0)
            predicted_positive_count = tp + fp
            actual_positive_count = tp + fn
            total_count = tp + fp + fn + tn
            precision = (tp / predicted_positive_count) if predicted_positive_count > 0 else None
            recall = (
                (tp / actual_positive_count)
                if predicted_positive_count > 0 and actual_positive_count > 0
                else None
            )
            f1 = None
            if precision is not None and recall is not None and (precision + recall) > 0:
                f1 = (2.0 * precision * recall) / (precision + recall)
            accuracy = ((tp + tn) / total_count) if total_count > 0 else None
            rows.append(
                {
                    "model_key": config.model_key,
                    "profile_date": _as_text(row.get("profile_date")),
                    "actual_positive_count": actual_positive_count,
                    "actual_negative_count": fp + tn,
                    "predicted_positive_count": predicted_positive_count,
                    "predicted_negative_count": fn + tn,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                    "precision": round(float(precision), 4) if precision is not None else None,
                    "recall": round(float(recall), 4) if recall is not None else None,
                    "f1": round(float(f1), 4) if f1 is not None else None,
                    "accuracy": round(float(accuracy), 4) if accuracy is not None else None,
                }
            )
        return rows

    def get_source_daily_quality_profile_rows(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        class_basis: str | None = None,
        class_value: str | None = None,
    ) -> list[dict[str, Any]]:
        self.validate_monitor_source(config)
        if not config.contract.label_col:
            return []

        source_table_sql = quote_table(config.source_table)
        ts_col = quote_column(validate_single_identifier(config.contract.timestamp_col))
        prediction_expr = (
            f"s.{quote_column(validate_single_identifier(config.contract.prediction_col))}"
        )
        score_expr = None
        if config.contract.prediction_score_col:
            score_expr = f"s.{quote_column(validate_single_identifier(config.contract.prediction_score_col))}"

        label_expr = None
        join_sql = ""
        source_columns = (
            self._source_warehouse.get_columns(config.source_table) if config.labels_table else []
        )
        source_join_col = _resolve_source_labels_join_col(
            source_columns,
            config.contract.entity_id_col,
            config.labels_join_col,
        )
        if (
            config.labels_table
            and config.contract.label_col
            and source_join_col
            and config.labels_join_col
        ):
            labels_table_sql = quote_table(config.labels_table)
            label_col = validate_single_identifier(config.contract.label_col)
            join_col = validate_single_identifier(config.labels_join_col)
            label_expr = f"l.{quote_column(label_col)}"
            if config.labels_order_col:
                order_col = validate_single_identifier(config.labels_order_col)
                join_source = f"""
                    (
                        SELECT {quote_column(join_col)}, {quote_column(label_col)}
                        FROM (
                            SELECT
                                {quote_column(join_col)},
                                {quote_column(label_col)},
                                ROW_NUMBER() OVER (
                                    PARTITION BY {quote_column(join_col)}
                                    ORDER BY {quote_column(order_col)} DESC
                                ) AS {quote_column("model_landscape_label_rank")}
                            FROM {labels_table_sql}
                        ) ranked_labels
                        WHERE {quote_column("model_landscape_label_rank")} = 1
                    ) l
                """
            else:
                join_source = f"{labels_table_sql} l"
            join_sql = (
                f" LEFT JOIN {join_source}"
                f" ON s.{quote_column(source_join_col)}"
                f" = l.{quote_column(join_col)}"
            )
        elif config.contract.label_col:
            label_expr = f"s.{quote_column(validate_single_identifier(config.contract.label_col))}"

        if not label_expr:
            return []

        normalized_basis = str(class_basis or "").strip().lower()
        normalized_value = str(class_value or "").strip().lower()
        if normalized_basis not in {"actual", "predicted"} or normalized_value not in {
            "positive",
            "negative",
        }:
            return []

        filters, params = self._source_filters(
            config, start_date=start_date, end_date=end_date, alias="s"
        )
        where_sql = f" WHERE {' AND '.join(filters)}" if filters else ""
        pred_binary_expr = _sql_binary_prediction_expression(
            prediction_expr, score_expression=score_expr
        )
        label_binary_expr = _sql_binary_indicator(label_expr)
        class_filter_column = "label_binary" if normalized_basis == "actual" else "pred_binary"
        class_filter_value = 1 if normalized_value == "positive" else 0
        prediction_value_expr = f"CAST({prediction_expr} AS DOUBLE)"
        feature_select = ", ".join(
            f"s.{quote_column(validate_identifier(feature))} AS {quote_column(validate_identifier(feature))}"
            for feature in config.contract.feature_columns
        )
        feature_projection = f", {feature_select}" if feature_select else ""
        null_rate_sql = ", ".join(
            f"ROUND(AVG(CASE WHEN {quote_column(validate_identifier(feature))} IS NULL THEN 100.0 ELSE 0.0 END), 2) AS {quote_column(validate_identifier(feature))}"
            for feature in config.contract.feature_columns
        )
        null_rate_projection = f", {null_rate_sql}" if null_rate_sql else ""
        frame = self._source_warehouse.query_params(
            f"""
            WITH classified AS (
                SELECT
                    CAST(s.{ts_col} AS DATE) AS profile_date,
                    {prediction_value_expr} AS prediction_value,
                    {pred_binary_expr} AS pred_binary,
                    {label_binary_expr} AS label_binary
                    {feature_projection}
                FROM {source_table_sql} s
                {join_sql}
                {where_sql}
            )
            SELECT
                CAST(profile_date AS STRING) AS profile_date,
                COUNT(*) AS row_count,
                AVG(prediction_value) AS prediction_mean,
                STDDEV_SAMP(prediction_value) AS prediction_std,
                SUM(CASE WHEN label_binary IS NOT NULL THEN 1 ELSE 0 END) AS label_row_count
                {null_rate_projection}
            FROM classified
            WHERE {class_filter_column} = {class_filter_value}
            GROUP BY profile_date
            ORDER BY profile_date
            """,
            tuple(params),
        )
        if frame.empty:
            return []

        rows: list[dict[str, Any]] = []
        for _, row in frame.iterrows():
            null_rates = {
                feature: round(
                    float(
                        pd.to_numeric(pd.Series([row.get(feature)]), errors="coerce").iloc[0] or 0.0
                    ),
                    2,
                )
                for feature in config.contract.feature_columns
            }
            rows.append(
                {
                    "model_key": config.model_key,
                    "profile_date": _as_text(row.get("profile_date")),
                    "row_count": int(row.get("row_count", 0) or 0),
                    "prediction_mean": _as_float(row.get("prediction_mean")),
                    "prediction_std": _as_float(row.get("prediction_std")),
                    "null_rates": json.dumps(null_rates),
                    "label_row_count": int(row.get("label_row_count", 0) or 0),
                }
            )
        return rows

    def get_source_profile(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        self.validate_monitor_source(config)
        source_table_sql = quote_table(config.source_table)
        filters, params = self._source_filters(
            config, start_date=start_date, end_date=end_date, alias="s"
        )
        where_sql = f" WHERE {' AND '.join(filters)}" if filters else ""
        ts_col = quote_column(validate_single_identifier(config.contract.timestamp_col))
        prediction_col = quote_column(validate_single_identifier(config.contract.prediction_col))
        label_count_sql = "0 AS label_row_count"
        join_sql = ""
        if config.labels_table and config.contract.label_col:
            source_columns = self._source_warehouse.get_columns(config.source_table)
            source_join_col = _resolve_source_labels_join_col(
                source_columns,
                config.contract.entity_id_col,
                config.labels_join_col,
            )
            if source_join_col and config.labels_join_col:
                labels_table_sql = quote_table(config.labels_table)
                label_col = validate_single_identifier(config.contract.label_col)
                join_col = validate_single_identifier(config.labels_join_col)
                label_expr = f"l.{quote_column(label_col)}"
                if config.labels_order_col:
                    order_col = validate_single_identifier(config.labels_order_col)
                    join_source = f"""
                        (
                            SELECT {quote_column(join_col)}, {quote_column(label_col)}
                            FROM (
                                SELECT
                                    {quote_column(join_col)},
                                    {quote_column(label_col)},
                                    ROW_NUMBER() OVER (
                                        PARTITION BY {quote_column(join_col)}
                                        ORDER BY {quote_column(order_col)} DESC
                                    ) AS {quote_column("model_landscape_label_rank")}
                                FROM {labels_table_sql}
                            ) ranked_labels
                            WHERE {quote_column("model_landscape_label_rank")} = 1
                        ) l
                    """
                else:
                    join_source = f"{labels_table_sql} l"
                join_sql = (
                    f" LEFT JOIN {join_source}"
                    f" ON s.{quote_column(source_join_col)}"
                    f" = l.{quote_column(join_col)}"
                )
                label_count_sql = (
                    f"SUM(CASE WHEN {label_expr} IS NOT NULL THEN 1 ELSE 0 END) AS label_row_count"
                )
        elif config.contract.label_col:
            label_count_sql = (
                f"SUM(CASE WHEN s.{quote_column(validate_single_identifier(config.contract.label_col))} IS NOT NULL THEN 1 ELSE 0 END) "
                "AS label_row_count"
            )

        summary = (
            self._source_warehouse.query_params(
                f"""
            SELECT
                COUNT(*) AS total_rows,
                CAST(MIN(s.{ts_col}) AS STRING) AS min_ts,
                CAST(MAX(s.{ts_col}) AS STRING) AS max_ts,
                AVG(CAST(s.{prediction_col} AS DOUBLE)) AS prediction_mean,
                STDDEV_SAMP(CAST(s.{prediction_col} AS DOUBLE)) AS prediction_std,
                {label_count_sql}
            FROM {source_table_sql} s
            {join_sql}
            {where_sql}
            """,
                tuple(params),
            )
            if params
            else self._source_warehouse.query(
                f"""
            SELECT
                COUNT(*) AS total_rows,
                CAST(MIN(s.{ts_col}) AS STRING) AS min_ts,
                CAST(MAX(s.{ts_col}) AS STRING) AS max_ts,
                AVG(CAST(s.{prediction_col} AS DOUBLE)) AS prediction_mean,
                STDDEV_SAMP(CAST(s.{prediction_col} AS DOUBLE)) AS prediction_std,
                {label_count_sql}
            FROM {source_table_sql} s
            {join_sql}
            {where_sql}
            """
            )
        )
        if summary.empty:
            return {
                "total_rows": 0,
                "min_date": None,
                "max_date": None,
                "prediction_mean": None,
                "prediction_std": None,
                "daily_volume": {},
                "null_rates": {},
                "label_row_count": 0,
            }

        summary_row = summary.iloc[0]
        total_rows = int(summary_row.get("total_rows", 0) or 0)
        min_date = _as_text(summary_row.get("min_ts") or "").split("T", 1)[0] or None
        max_date = _as_text(summary_row.get("max_ts") or "").split("T", 1)[0] or None

        daily_volume_query = f"""
            SELECT CAST(s.{ts_col} AS DATE) AS day_key, COUNT(*) AS row_count
            FROM {source_table_sql} s
            {where_sql}
            GROUP BY CAST(s.{ts_col} AS DATE)
            ORDER BY day_key
        """
        daily_volume_frame = (
            self._source_warehouse.query_params(daily_volume_query, tuple(params))
            if params
            else self._source_warehouse.query(daily_volume_query)
        )
        daily_volume = (
            {
                str(row["day_key"]): int(row["row_count"] or 0)
                for _, row in daily_volume_frame.iterrows()
            }
            if not daily_volume_frame.empty
            else {}
        )

        null_rates: dict[str, float] = {}
        if config.contract.feature_columns:
            null_rate_select = ", ".join(
                f"ROUND(AVG(CASE WHEN s.{quote_column(validate_identifier(feature))} IS NULL THEN 100.0 ELSE 0.0 END), 2) AS {quote_column(validate_identifier(feature))}"
                for feature in config.contract.feature_columns
            )
            null_rate_query = f"""
                SELECT {null_rate_select}
                FROM {source_table_sql} s
                {where_sql}
            """
            null_rate_frame = (
                self._source_warehouse.query_params(null_rate_query, tuple(params))
                if params
                else self._source_warehouse.query(null_rate_query)
            )
            if not null_rate_frame.empty:
                null_row = null_rate_frame.iloc[0].to_dict()
                null_rates = {
                    feature: round(
                        float(
                            pd.to_numeric(pd.Series([null_row.get(feature)]), errors="coerce").iloc[
                                0
                            ]
                            or 0.0
                        ),
                        2,
                    )
                    for feature in config.contract.feature_columns
                }

        return {
            "total_rows": total_rows,
            "min_date": min_date,
            "max_date": max_date,
            "prediction_mean": summary_row.get("prediction_mean"),
            "prediction_std": summary_row.get("prediction_std"),
            "daily_volume": daily_volume,
            "null_rates": null_rates,
            "label_row_count": int(summary_row.get("label_row_count", 0) or 0),
        }

    def get_source_date_range(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> tuple[str | None, str | None]:
        self.validate_monitor_source(config)
        source_table_sql = quote_table(config.source_table)
        ts_col = validate_single_identifier(config.contract.timestamp_col)
        filters: list[str] = []
        params: list[object] = []
        if config.model_id_value and config.contract.model_id_col:
            filters.append(
                f"{quote_column(validate_identifier(config.contract.model_id_col))} = %s"
            )
            params.append(config.model_id_value)
        if config.model_version_value and config.contract.model_version_col:
            filters.append(
                f"{quote_column(validate_identifier(config.contract.model_version_col))} = %s"
            )
            params.append(config.model_version_value)
        if start_date:
            filters.append(f"CAST({quote_column(ts_col)} AS DATE) >= CAST(%s AS DATE)")
            params.append(start_date)
        if end_date:
            filters.append(f"CAST({quote_column(ts_col)} AS DATE) <= CAST(%s AS DATE)")
            params.append(end_date)
        where_sql = f"WHERE {' AND '.join(filters)}" if filters else ""
        query = f"""
            SELECT
                CAST(MIN({quote_column(ts_col)}) AS STRING) AS min_ts,
                CAST(MAX({quote_column(ts_col)}) AS STRING) AS max_ts
            FROM {source_table_sql}
            {where_sql}
        """
        frame = (
            self._source_warehouse.query_params(query, tuple(params))
            if params
            else self._source_warehouse.query(query)
        )
        if frame.empty:
            return None, None
        min_ts = _as_text(frame.iloc[0].get("min_ts")) or None
        max_ts = _as_text(frame.iloc[0].get("max_ts")) or None
        min_date = min_ts.split("T", 1)[0] if min_ts else None
        max_date = max_ts.split("T", 1)[0] if max_ts else None
        return min_date, max_date

    def get_label_watermark(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> str | None:
        source_table_sql = quote_table(config.source_table)
        labels_table_sql = quote_table(config.labels_table) if config.labels_table else None
        if labels_table_sql and config.labels_order_col:
            frame = self._source_warehouse.query(
                f"""
                SELECT CAST(MAX({quote_column(validate_single_identifier(config.labels_order_col))}) AS STRING) AS watermark
                FROM {labels_table_sql}
                """
            )
        elif (
            config.contract.label_col
            and config.contract.label_col in self._source_warehouse.get_columns(config.source_table)
        ):
            filters, params = self._source_filters(
                config,
                start_date=start_date,
                end_date=end_date,
                alias="",
            )
            filters.append(
                f"{quote_column(validate_single_identifier(config.contract.label_col))} IS NOT NULL"
            )
            where_sql = f"WHERE {' AND '.join(filters)}"
            query = f"""
                SELECT
                    CAST(MAX({quote_column(validate_single_identifier(config.contract.timestamp_col))}) AS STRING) AS watermark,
                    COUNT(*) AS label_count
                FROM {source_table_sql}
                {where_sql}
            """
            frame = (
                self._source_warehouse.query_params(query, tuple(params))
                if params
                else self._source_warehouse.query(query)
            )
            if frame.empty:
                return None
            label_count = int(frame.iloc[0].get("label_count", 0) or 0)
            if label_count <= 0:
                return None
            watermark = _as_text(frame.iloc[0].get("watermark")) or ""
            return f"{watermark}|{label_count}"
        else:
            return None
        if frame.empty:
            return None
        return _as_text(frame.iloc[0].get("watermark")) or None

    def get_existing_window_timestamps(
        self, model_key: str
    ) -> dict[tuple[str, str, str, str], tuple[str | None, str | None]]:
        generation_id = self.get_latest_published_generation_id(model_key)
        if not generation_id:
            return {}
        comparison_filters = ["model_key = %s", "source_run_id = %s"]
        comparison_params: list[object] = [model_key, generation_id]
        try:
            frame = self._warehouse.query_params(
                f"""
                SELECT DISTINCT
                    CAST(baseline_start AS STRING) AS baseline_start,
                    CAST(baseline_end AS STRING) AS baseline_end,
                    CAST(window_start AS STRING) AS window_start,
                    CAST(window_end AS STRING) AS window_end,
                    CAST(source_observed_at AS STRING) AS source_observed_at,
                    CAST(created_at AS STRING) AS created_at
                FROM {self._table_names.comparison_windows}
                WHERE {" AND ".join(comparison_filters)}
                """,
                tuple(comparison_params),
            )
        except Exception as error:
            message = str(error).upper()
            if "SOURCE_OBSERVED_AT" in message and (
                "UNRESOLVED_COLUMN" in message
                or "CANNOT BE RESOLVED" in message
                or "NO SUCH COLUMN" in message
            ):
                frame = self._warehouse.query_params(
                    f"""
                    SELECT DISTINCT
                        CAST(baseline_start AS STRING) AS baseline_start,
                        CAST(baseline_end AS STRING) AS baseline_end,
                        CAST(window_start AS STRING) AS window_start,
                        CAST(window_end AS STRING) AS window_end,
                        CAST(NULL AS STRING) AS source_observed_at,
                        CAST(created_at AS STRING) AS created_at
                    FROM {self._table_names.comparison_windows}
                    WHERE {" AND ".join(comparison_filters)}
                    """,
                    tuple(comparison_params),
                )
            elif not _is_not_found_error(error):
                # Fall back to drift_metrics only when comparison_windows is missing;
                # other failures must not make every window look new.
                raise
            else:
                frame = pd.DataFrame()
        if frame.empty:
            drift_filters = ["model_key = %s", "source_run_id = %s"]
            drift_params: list[object] = [model_key, generation_id]
            frame = self._warehouse.query_params(
                f"""
                SELECT DISTINCT
                    CAST(baseline_start AS STRING) AS baseline_start,
                    CAST(baseline_end AS STRING) AS baseline_end,
                    CAST(window_start AS STRING) AS window_start,
                    CAST(window_end AS STRING) AS window_end
                FROM {self._table_names.drift_metrics}
                WHERE {" AND ".join(drift_filters)}
                """,
                tuple(drift_params),
            )
        if frame.empty:
            return {}
        timestamps: dict[tuple[str, str, str, str], tuple[str | None, str | None]] = {}
        for _, row in frame.iterrows():
            key = (
                _as_text(row.get("baseline_start")),
                _as_text(row.get("baseline_end")),
                _as_text(row.get("window_start")),
                _as_text(row.get("window_end")),
            )
            created_text = _as_text(row.get("created_at")).strip() or None
            observed_text = _as_text(row.get("source_observed_at")).strip() or created_text or None
            prev_observed, prev_created = timestamps.get(key, (None, None))
            timestamps[key] = (
                _pick_latest_timestamp(prev_observed, observed_text),
                _pick_earliest_timestamp(prev_created, created_text),
            )
        return timestamps

    def get_existing_window_observations(
        self, model_key: str
    ) -> dict[tuple[str, str, str, str], str | None]:
        return {
            key: observed_at
            for key, (observed_at, _) in self.get_existing_window_timestamps(model_key).items()
        }

    def _load_existing_window_created_at(
        self,
        model_key: str,
        generation_ids: list[str],
    ) -> tuple[dict[str, str], dict[tuple[str, str, str, str], str]]:
        filters = ["model_key = %s"]
        params: list[object] = [model_key]
        if generation_ids:
            placeholders = ", ".join(["%s"] * len(generation_ids))
            filters.append(f"source_run_id IN ({placeholders})")
            params.extend(generation_ids)
        try:
            frame = self._warehouse.query_params(
                f"""
                SELECT
                    window_id,
                    CAST(baseline_start AS STRING) AS baseline_start,
                    CAST(baseline_end AS STRING) AS baseline_end,
                    CAST(window_start AS STRING) AS window_start,
                    CAST(window_end AS STRING) AS window_end,
                    CAST(created_at AS STRING) AS created_at
                FROM {self._table_names.comparison_windows}
                WHERE {" AND ".join(filters)}
                """,
                tuple(params),
            )
        except Exception as error:
            logger.warning(
                "Could not read existing comparison_windows created_at for %s; "
                "using incoming window timestamps: %s",
                model_key,
                error,
            )
            return {}, {}
        if frame.empty:
            return {}, {}
        by_id: dict[str, str] = {}
        by_key: dict[tuple[str, str, str, str], str] = {}
        for _, row in frame.iterrows():
            row_model_key = _as_text(row.get("model_key")).strip()
            if row_model_key and row_model_key != model_key:
                continue
            created_text = _as_text(row.get("created_at")).strip()
            if not created_text:
                continue
            window_id = _as_text(row.get("window_id")).strip()
            if window_id:
                picked = _pick_earliest_timestamp(by_id.get(window_id), created_text)
                if picked is not None:
                    by_id[window_id] = picked
            key = (
                _as_text(row.get("baseline_start")),
                _as_text(row.get("baseline_end")),
                _as_text(row.get("window_start")),
                _as_text(row.get("window_end")),
            )
            if all(key):
                picked_key = _pick_earliest_timestamp(by_key.get(key), created_text)
                if picked_key is not None:
                    by_key[key] = picked_key
        return by_id, by_key

    def get_existing_window_keys(self, model_key: str) -> set[tuple[str, str, str, str]]:
        return set(self.get_existing_window_observations(model_key).keys())

    def get_latest_published_generation_id(self, model_key: str) -> str | None:
        frame = self._warehouse.query_params(
            f"""
            SELECT generation_id
            FROM {self._table_names.refresh_runs}
            WHERE model_key = %s
              AND generation_id IS NOT NULL
              AND generation_id <> ''
              AND published_at IS NOT NULL
            ORDER BY published_at DESC, completed_at DESC, started_at DESC
            LIMIT 1
            """,
            (model_key,),
        )
        if frame.empty:
            return None
        generation_id = _as_text(frame.iloc[0].get("generation_id")).strip()
        return generation_id or None

    def _generation_scoped_tables(
        self, *, include_quality_metrics: bool = False
    ) -> tuple[str, ...]:
        tables = [
            self._table_names.comparison_windows,
            self._table_names.drift_metrics,
            self._table_names.quality_history,
            self._table_names.daily_quality_profiles,
            self._table_names.daily_class_quality_profiles,
            self._table_names.daily_feature_profiles,
            self._table_names.daily_class_feature_profiles,
            self._table_names.performance_metrics,
            self._table_names.daily_performance_profiles,
            self._table_names.daily_label_metrics,
            self._table_names.performance_bin_specs,
            self._table_names.incidents,
            self._table_names.incident_history,
        ]
        if include_quality_metrics:
            tables.append(self._table_names.quality_metrics)
        return tuple(tables)

    def _copy_generation_rows(
        self,
        table_name: str,
        *,
        model_key: str,
        from_generation_id: str,
        to_generation_id: str,
    ) -> None:
        if not from_generation_id or not to_generation_id or from_generation_id == to_generation_id:
            return
        columns = self._get_table_columns(table_name, cache=False)
        source_run_column = next(
            (column for column in columns if str(column).strip().lower() == "source_run_id"),
            None,
        )
        if not source_run_column:
            return
        value_columns = [column for column in columns if column != source_run_column]
        insert_columns = ", ".join(
            quote_column(column) for column in value_columns + [source_run_column]
        )
        select_columns = ", ".join(
            [
                *(quote_column(column) for column in value_columns),
                f"CAST(%s AS STRING) AS {quote_column(source_run_column)}",
            ]
        )
        self._warehouse.execute_params(
            f"""
            INSERT INTO {table_name} ({insert_columns})
            SELECT {select_columns}
            FROM {table_name}
            WHERE model_key = %s
              AND {quote_column(source_run_column)} = %s
            """,
            (to_generation_id, model_key, from_generation_id),
        )

    def _copy_generation_state(
        self,
        model_key: str,
        *,
        from_generation_id: str,
        to_generation_id: str,
    ) -> None:
        if not from_generation_id or not to_generation_id or from_generation_id == to_generation_id:
            return
        for table_name in self._generation_scoped_tables():
            self._copy_generation_rows(
                table_name,
                model_key=model_key,
                from_generation_id=from_generation_id,
                to_generation_id=to_generation_id,
            )

    def prune_published_generations(self, model_key: str, *, keep: int = 2) -> None:
        keep = max(1, int(keep))
        frame = self._warehouse.query_params(
            f"""
            SELECT generation_id, CAST(published_at AS STRING) AS published_at
            FROM {self._table_names.refresh_runs}
            WHERE model_key = %s
              AND generation_id IS NOT NULL
              AND generation_id <> ''
              AND published_at IS NOT NULL
            ORDER BY published_at DESC, completed_at DESC, started_at DESC
            LIMIT {keep}
            """,
            (model_key,),
        )
        generation_ids: list[str] = []
        kept_published_timestamps: list[tuple[pd.Timestamp, str]] = []
        for _, row in frame.head(keep).iterrows():
            generation_id = _as_text(row.get("generation_id")).strip()
            if not generation_id:
                continue
            if generation_id not in generation_ids:
                generation_ids.append(generation_id)
            published_at_text = _as_text(row.get("published_at")).strip()
            if published_at_text:
                parsed = pd.to_datetime(published_at_text, errors="coerce", utc=True)
                if not pd.isna(parsed):
                    kept_published_timestamps.append((pd.Timestamp(parsed), published_at_text))
        if not generation_ids:
            return
        oldest_kept_published_at = (
            min(kept_published_timestamps, key=lambda item: item[0])[1]
            if kept_published_timestamps
            else None
        )
        running_frame = self._warehouse.query_params(
            f"""
            SELECT DISTINCT run_id
            FROM {self._table_names.refresh_runs}
            WHERE model_key = %s
              AND status = 'running'
              AND run_id IS NOT NULL
              AND run_id <> ''
            """,
            (model_key,),
        )
        running_run_ids = [
            _as_text(row.get("run_id")).strip()
            for _, row in running_frame.iterrows()
            if _as_text(row.get("run_id")).strip()
        ]
        protected_ids = list(dict.fromkeys([*generation_ids, *running_run_ids]))
        placeholders = ", ".join(["%s"] * len(protected_ids))
        newer_published_clause = ""
        params_list: list[object] = [model_key, *protected_ids, model_key]
        if oldest_kept_published_at:
            newer_published_clause = f"""
                  AND NOT EXISTS (
                      SELECT 1
                      FROM {self._table_names.refresh_runs} AS newer_published
                      WHERE newer_published.model_key = %s
                        AND newer_published.published_at IS NOT NULL
                        AND newer_published.published_at >= CAST(%s AS TIMESTAMP)
                        AND newer_published.generation_id = _t.source_run_id
                  )"""
            params_list.extend([model_key, oldest_kept_published_at])
        params = tuple(params_list)
        for table_name in self._generation_scoped_tables(include_quality_metrics=True):
            self._warehouse.execute_params(
                f"""
                DELETE FROM {table_name} AS _t
                WHERE _t.model_key = %s
                  AND COALESCE(_t.source_run_id, '') NOT IN ({placeholders})
                  AND NOT EXISTS (
                      SELECT 1
                      FROM {self._table_names.refresh_runs} AS active_runs
                      WHERE active_runs.model_key = %s
                        AND active_runs.status = 'running'
                        AND active_runs.run_id = _t.source_run_id
                  ){newer_published_clause}
                """,
                params,
            )

    def replace_refresh_result(self, model_key: str, result: RefreshResult) -> None:
        self.append_refresh_result(model_key, result)

    def start_refresh_run(
        self,
        *,
        model_key: str,
        requested_mode: str,
        run_kind: str,
        scope: str = "bootstrap",
        scheduled_at: str | None = None,
        data_min_date: str | None = None,
        data_max_date: str | None = None,
        range_start: str | None = None,
        range_end: str | None = None,
        rows_scanned: int = 0,
        label_rows_scanned: int = 0,
        run_id: str | None = None,
    ) -> str:
        resolved_run_id = str(run_id or "").strip() or str(uuid4())
        started_at = pd.Timestamp.now(tz=UTC).isoformat()
        self._warehouse.execute_params(
            f"""
            INSERT INTO {self._table_names.refresh_runs} (
                run_id, model_key, requested_mode, run_kind, scope, status,
                started_at, scheduled_at, completed_at, window_count,
                data_min_date, data_max_date,
                range_start, range_end,
                drift_row_count, quality_row_count, performance_row_count, incident_row_count,
                rows_scanned, label_rows_scanned,
                source_metadata_ms, daily_profiles_ms, derivation_ms, persistence_ms, total_duration_ms,
                error_message, generation_id, published_at
            ) VALUES (
                %s, %s, %s, %s, %s, %s,
                CAST(%s AS TIMESTAMP), CAST(%s AS TIMESTAMP), CAST(NULL AS TIMESTAMP), %s,
                CAST(%s AS DATE), CAST(%s AS DATE),
                CAST(%s AS DATE), CAST(%s AS DATE),
                %s, %s, %s, %s,
                %s, %s,
                CAST(NULL AS BIGINT), CAST(NULL AS BIGINT), CAST(NULL AS BIGINT), CAST(NULL AS BIGINT), CAST(NULL AS BIGINT),
                %s, %s, CAST(NULL AS TIMESTAMP)
            )
            """,
            (
                resolved_run_id,
                model_key,
                requested_mode,
                run_kind,
                scope,
                "running",
                started_at,
                scheduled_at,
                0,
                data_min_date or None,
                data_max_date or None,
                range_start or None,
                range_end or None,
                0,
                0,
                0,
                0,
                rows_scanned,
                label_rows_scanned,
                "",
                "",
            ),
        )
        return resolved_run_id

    def complete_refresh_run(
        self,
        run_id: str,
        *,
        status: str,
        window_count: int = 0,
        drift_row_count: int = 0,
        quality_row_count: int = 0,
        performance_row_count: int = 0,
        incident_row_count: int = 0,
        error_message: str = "",
        generation_id: str | None = None,
        publish: bool = False,
        source_metadata_ms: int | None = None,
        daily_profiles_ms: int | None = None,
        derivation_ms: int | None = None,
        persistence_ms: int | None = None,
        total_duration_ms: int | None = None,
    ) -> bool:
        completed_at = pd.Timestamp.now(tz=UTC).isoformat()
        expected_status = str(status or "").strip().lower()
        expected_generation_id = str(generation_id or "").strip()
        if publish and expected_status == "completed" and not expected_generation_id:
            return False
        published_at = completed_at if publish and expected_status == "completed" else None
        self._warehouse.execute_params(
            f"""
            UPDATE {self._table_names.refresh_runs}
            SET
                status = %s,
                completed_at = CAST(%s AS TIMESTAMP),
                window_count = %s,
                drift_row_count = %s,
                quality_row_count = %s,
                performance_row_count = %s,
                incident_row_count = %s,
                source_metadata_ms = CAST(%s AS BIGINT),
                daily_profiles_ms = CAST(%s AS BIGINT),
                derivation_ms = CAST(%s AS BIGINT),
                persistence_ms = CAST(%s AS BIGINT),
                total_duration_ms = CAST(%s AS BIGINT),
                error_message = %s,
                generation_id = %s,
                published_at = CAST(%s AS TIMESTAMP)
            WHERE run_id = %s
              AND status = 'running'
            """,
            (
                status,
                completed_at,
                window_count,
                drift_row_count,
                quality_row_count,
                performance_row_count,
                incident_row_count,
                _as_optional_non_negative_int(source_metadata_ms),
                _as_optional_non_negative_int(daily_profiles_ms),
                _as_optional_non_negative_int(derivation_ms),
                _as_optional_non_negative_int(persistence_ms),
                _as_optional_non_negative_int(total_duration_ms),
                error_message,
                expected_generation_id,
                published_at,
                run_id,
            ),
        )
        verification = self._warehouse.query_params(
            f"""
            SELECT run_id, status, generation_id, published_at, error_message
            FROM {self._table_names.refresh_runs}
            WHERE run_id = %s
            LIMIT 1
            """,
            (run_id,),
        )
        if not verification.empty and "run_id" in verification.columns:
            matching = verification[verification["run_id"].astype(str) == str(run_id)]
            verification = matching if not matching.empty else verification.iloc[0:0]
        confirmed = False
        if not verification.empty and "status" in verification.columns:
            row = verification.iloc[0]
            persisted_status = _as_text(row.get("status")).strip().lower()
            persisted_generation_id = _as_text(row.get("generation_id")).strip()
            persisted_published_at = row.get("published_at")
            persisted_error_message = _as_text(row.get("error_message"))
            if publish and expected_status == "completed":
                confirmed = (
                    bool(expected_generation_id)
                    and persisted_status == "completed"
                    and persisted_generation_id == expected_generation_id
                    and _is_non_empty_timestamp(persisted_published_at)
                )
            elif expected_status == "failed":
                confirmed = persisted_status == "failed" and (
                    not error_message or persisted_error_message == error_message
                )
            elif expected_status == "skipped":
                confirmed = persisted_status == "skipped"
            else:
                confirmed = persisted_status == expected_status

        if confirmed and publish and expected_status == "completed":
            try:
                self._sync_read_model()
            except Exception as error:
                logger.warning(
                    "Post-publish Lakebase read-model sync failed for run %s: %s",
                    run_id,
                    error,
                )
        return confirmed

    def update_refresh_run_metadata(
        self,
        run_id: str,
        *,
        data_min_date: str | None = None,
        data_max_date: str | None = None,
        range_start: str | None = None,
        range_end: str | None = None,
        rows_scanned: int = 0,
        label_rows_scanned: int = 0,
    ) -> None:
        self._warehouse.execute_params(
            f"""
            UPDATE {self._table_names.refresh_runs}
            SET
                data_min_date = CAST(%s AS DATE),
                data_max_date = CAST(%s AS DATE),
                range_start = CAST(%s AS DATE),
                range_end = CAST(%s AS DATE),
                rows_scanned = %s,
                label_rows_scanned = %s
            WHERE run_id = %s
            """,
            (
                data_min_date or None,
                data_max_date or None,
                range_start or None,
                range_end or None,
                int(rows_scanned or 0),
                int(label_rows_scanned or 0),
                run_id,
            ),
        )

    def get_recent_refresh_runs(self, model_key: str, limit: int = 10) -> list[dict[str, Any]]:
        frame = self._warehouse.query_params(
            f"""
            SELECT *
            FROM {self._table_names.refresh_runs}
            WHERE model_key = %s
            ORDER BY started_at DESC
            LIMIT {max(1, limit)}
            """,
            (model_key,),
        )
        if frame.empty:
            return []
        return [_normalize_refresh_run_row(row.to_dict()) for _, row in frame.iterrows()]

    def get_incident_history(
        self, model_key: str, *, before_window_end: str | None = None
    ) -> list[dict[str, Any]]:
        generation_id = self.get_latest_published_generation_id(model_key)
        if not generation_id:
            return []
        filters = ["model_key = %s", "source_run_id = %s"]
        params: list[object] = [model_key, generation_id]
        if before_window_end:
            filters.append("window_end < CAST(%s AS DATE)")
            params.append(before_window_end)
        frame = self._warehouse.query_params(
            f"""
            SELECT
                model_key,
                feature_name,
                metric_name,
                event_type,
                severity,
                status,
                metric_value,
                window_id,
                CAST(window_start AS STRING) AS window_start,
                CAST(window_end AS STRING) AS window_end,
                CAST(baseline_start AS STRING) AS baseline_start,
                CAST(baseline_end AS STRING) AS baseline_end,
                CAST(observed_at AS STRING) AS observed_at
            FROM {self._table_names.incident_history}
            WHERE {" AND ".join(filters)}
            ORDER BY window_end ASC, observed_at ASC
            """,
            tuple(params),
        )
        if frame.empty:
            return []
        return [
            {
                "model_key": _as_text(row.get("model_key")),
                "feature_name": _as_text(row.get("feature_name")),
                "metric_name": _as_text(row.get("metric_name")),
                "event_type": _as_text(row.get("event_type")),
                "severity": _as_text(row.get("severity")),
                "status": _as_text(row.get("status")),
                "metric_value": float(row.get("metric_value") or 0.0),
                "window_id": _as_text(row.get("window_id")),
                "window_start": _as_text(row.get("window_start"))[:10],
                "window_end": _as_text(row.get("window_end"))[:10],
                "baseline_start": _as_text(row.get("baseline_start"))[:10],
                "baseline_end": _as_text(row.get("baseline_end"))[:10],
                "observed_at": _as_text(row.get("observed_at")),
            }
            for _, row in frame.iterrows()
        ]

    def get_recent_incident_history(self, model_key: str, limit: int = 10) -> list[dict[str, Any]]:
        generation_id = self.get_latest_published_generation_id(model_key)
        if not generation_id:
            return []
        filters = ["model_key = %s"]
        params: list[object] = [model_key]
        filters.append("source_run_id = %s")
        params.append(generation_id)
        frame = self._warehouse.query_params(
            f"""
            SELECT *
            FROM {self._table_names.incident_history}
            WHERE {" AND ".join(filters)}
            ORDER BY observed_at DESC, window_end DESC
            LIMIT {max(1, limit)}
            """,
            tuple(params),
        )
        if frame.empty:
            return []
        return [row.to_dict() for _, row in frame.iterrows()]

    def get_recent_incident_history_all(self, limit: int = 50) -> list[dict[str, Any]]:
        frame = self._warehouse.query(
            f"""
            WITH latest_published AS (
                SELECT model_key, generation_id
                FROM (
                    SELECT
                        model_key,
                        generation_id,
                        ROW_NUMBER() OVER (
                            PARTITION BY model_key
                            ORDER BY published_at DESC, completed_at DESC, started_at DESC
                        ) AS row_num
                    FROM {self._table_names.refresh_runs}
                    WHERE generation_id IS NOT NULL
                      AND generation_id <> ''
                      AND published_at IS NOT NULL
                ) ranked_generations
                WHERE row_num = 1
            )
            SELECT history.*
            FROM {self._table_names.incident_history} history
            INNER JOIN latest_published published
                ON history.model_key = published.model_key
               AND history.source_run_id = published.generation_id
            ORDER BY observed_at DESC, window_end DESC
            LIMIT {max(1, limit)}
            """
        )
        if frame.empty:
            return []
        return [row.to_dict() for _, row in frame.iterrows()]

    def get_latest_refresh_run(
        self,
        model_key: str,
        scope: str | None = None,
        statuses: tuple[str, ...] | None = None,
    ) -> dict[str, Any] | None:
        filters = ["model_key = %s"]
        params: list[object] = [model_key]
        if scope:
            filters.append("scope = %s")
            params.append(scope)
        if statuses:
            placeholders = ", ".join(["%s"] * len(statuses))
            filters.append(f"status IN ({placeholders})")
            params.extend(statuses)
        frame = self._warehouse.query_params(
            f"""
            SELECT *
            FROM {self._table_names.refresh_runs}
            WHERE {" AND ".join(filters)}
            ORDER BY started_at DESC
            LIMIT 1
            """,
            tuple(params),
        )
        if frame.empty:
            return None
        return _normalize_refresh_run_row(frame.iloc[0].to_dict())

    def has_running_refresh_run(self, model_key: str) -> bool:
        return self.get_latest_refresh_run(model_key, scope=None, statuses=("running",)) is not None

    def get_stale_running_refresh_runs(self, started_before: str) -> list[dict[str, Any]]:
        frame = self._warehouse.query_params(
            f"""
            SELECT *
            FROM {self._table_names.refresh_runs}
            WHERE status = 'running'
              AND completed_at IS NULL
              AND started_at < CAST(%s AS TIMESTAMP)
            ORDER BY started_at ASC
            """,
            (started_before,),
        )
        if frame.empty:
            return []
        return [_normalize_refresh_run_row(row.to_dict()) for _, row in frame.iterrows()]

    def get_daily_quality_profile_rows(
        self,
        model_key: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        filters = ["model_key = %s"]
        params: list[object] = [model_key]
        generation_id = self.get_latest_published_generation_id(model_key)
        if not generation_id:
            return []
        filters.append("source_run_id = %s")
        params.append(generation_id)
        if start_date:
            filters.append("profile_date >= CAST(%s AS DATE)")
            params.append(start_date)
        if end_date:
            filters.append("profile_date <= CAST(%s AS DATE)")
            params.append(end_date)
        frame = self._warehouse.query_params(
            f"""
            WITH filtered_rows AS (
                SELECT *
                FROM {self._table_names.daily_quality_profiles}
                WHERE {" AND ".join(filters)}
            ),
            recent_dates AS (
                SELECT profile_date
                FROM filtered_rows
                GROUP BY profile_date
                ORDER BY profile_date DESC
                LIMIT {_MAX_DAILY_HISTORY_DAYS}
            )
            SELECT *
            FROM filtered_rows
            WHERE profile_date IN (SELECT profile_date FROM recent_dates)
            ORDER BY profile_date
            """,
            tuple(params),
        )
        return [row.to_dict() for _, row in frame.iterrows()] if not frame.empty else []

    def get_daily_class_quality_profile_rows(
        self,
        model_key: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        class_basis: str | None = None,
        class_value: str | None = None,
    ) -> list[dict[str, Any]]:
        filters = ["model_key = %s"]
        params: list[object] = [model_key]
        generation_id = self.get_latest_published_generation_id(model_key)
        if not generation_id:
            return []
        filters.append("source_run_id = %s")
        params.append(generation_id)
        if start_date:
            filters.append("profile_date >= CAST(%s AS DATE)")
            params.append(start_date)
        if end_date:
            filters.append("profile_date <= CAST(%s AS DATE)")
            params.append(end_date)
        if class_basis:
            filters.append("class_basis = %s")
            params.append(class_basis)
        if class_value:
            filters.append("class_value = %s")
            params.append(class_value)
        frame = self._warehouse.query_params(
            f"""
            WITH filtered_rows AS (
                SELECT *
                FROM {self._table_names.daily_class_quality_profiles}
                WHERE {" AND ".join(filters)}
            ),
            recent_dates AS (
                SELECT profile_date
                FROM filtered_rows
                GROUP BY profile_date
                ORDER BY profile_date DESC
                LIMIT {_MAX_DAILY_HISTORY_DAYS}
            )
            SELECT *
            FROM filtered_rows
            WHERE profile_date IN (SELECT profile_date FROM recent_dates)
            ORDER BY profile_date, class_basis, class_value
            """,
            tuple(params),
        )
        return [row.to_dict() for _, row in frame.iterrows()] if not frame.empty else []

    def get_daily_feature_profile_rows(
        self,
        model_key: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        filters = ["model_key = %s"]
        params: list[object] = [model_key]
        generation_id = self.get_latest_published_generation_id(model_key)
        if not generation_id:
            return []
        filters.append("source_run_id = %s")
        params.append(generation_id)
        if start_date:
            filters.append("profile_date >= CAST(%s AS DATE)")
            params.append(start_date)
        if end_date:
            filters.append("profile_date <= CAST(%s AS DATE)")
            params.append(end_date)
        frame = self._warehouse.query_params(
            f"""
            WITH filtered_rows AS (
                SELECT *
                FROM {self._table_names.daily_feature_profiles}
                WHERE {" AND ".join(filters)}
            ),
            recent_dates AS (
                SELECT profile_date
                FROM filtered_rows
                GROUP BY profile_date
                ORDER BY profile_date DESC
                LIMIT {_MAX_DAILY_HISTORY_DAYS}
            )
            SELECT *
            FROM filtered_rows
            WHERE profile_date IN (SELECT profile_date FROM recent_dates)
            ORDER BY profile_date, feature_name
            """,
            tuple(params),
        )
        return [row.to_dict() for _, row in frame.iterrows()] if not frame.empty else []

    def get_daily_class_feature_profile_rows(
        self,
        model_key: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        class_basis: str | None = None,
        class_value: str | None = None,
    ) -> list[dict[str, Any]]:
        filters = ["model_key = %s"]
        params: list[object] = [model_key]
        generation_id = self.get_latest_published_generation_id(model_key)
        if not generation_id:
            return []
        filters.append("source_run_id = %s")
        params.append(generation_id)
        if start_date:
            filters.append("profile_date >= CAST(%s AS DATE)")
            params.append(start_date)
        if end_date:
            filters.append("profile_date <= CAST(%s AS DATE)")
            params.append(end_date)
        if class_basis:
            filters.append("class_basis = %s")
            params.append(class_basis)
        if class_value:
            filters.append("class_value = %s")
            params.append(class_value)
        frame = self._warehouse.query_params(
            f"""
            WITH filtered_rows AS (
                SELECT *
                FROM {self._table_names.daily_class_feature_profiles}
                WHERE {" AND ".join(filters)}
            ),
            recent_dates AS (
                SELECT profile_date
                FROM filtered_rows
                GROUP BY profile_date
                ORDER BY profile_date DESC
                LIMIT {_MAX_DAILY_HISTORY_DAYS}
            )
            SELECT *
            FROM filtered_rows
            WHERE profile_date IN (SELECT profile_date FROM recent_dates)
            ORDER BY profile_date, class_basis, class_value, feature_name
            """,
            tuple(params),
        )
        return [row.to_dict() for _, row in frame.iterrows()] if not frame.empty else []

    def get_daily_performance_profile_rows(
        self,
        model_key: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        filters = ["model_key = %s"]
        params: list[object] = [model_key]
        generation_id = self.get_latest_published_generation_id(model_key)
        if not generation_id:
            return []
        filters.append("source_run_id = %s")
        params.append(generation_id)
        if start_date:
            filters.append("profile_date >= CAST(%s AS DATE)")
            params.append(start_date)
        if end_date:
            filters.append("profile_date <= CAST(%s AS DATE)")
            params.append(end_date)
        frame = self._warehouse.query_params(
            f"""
            WITH filtered_rows AS (
                SELECT *
                FROM {self._table_names.daily_performance_profiles}
                WHERE {" AND ".join(filters)}
            ),
            recent_dates AS (
                SELECT profile_date
                FROM filtered_rows
                GROUP BY profile_date
                ORDER BY profile_date DESC
                LIMIT {_MAX_DAILY_HISTORY_DAYS}
            )
            SELECT *
            FROM filtered_rows
            WHERE profile_date IN (SELECT profile_date FROM recent_dates)
            ORDER BY profile_date, feature_name, bin_label, metric_name
            """,
            tuple(params),
        )
        return [row.to_dict() for _, row in frame.iterrows()] if not frame.empty else []

    def get_daily_label_metric_rows(
        self,
        model_key: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        filters = ["model_key = %s"]
        params: list[object] = [model_key]
        generation_id = self.get_latest_published_generation_id(model_key)
        if not generation_id:
            return []
        filters.append("source_run_id = %s")
        params.append(generation_id)
        if start_date:
            filters.append("profile_date >= CAST(%s AS DATE)")
            params.append(start_date)
        if end_date:
            filters.append("profile_date <= CAST(%s AS DATE)")
            params.append(end_date)
        frame = self._warehouse.query_params(
            f"""
            WITH filtered_rows AS (
                SELECT *
                FROM {self._table_names.daily_label_metrics}
                WHERE {" AND ".join(filters)}
            ),
            recent_dates AS (
                SELECT profile_date
                FROM filtered_rows
                GROUP BY profile_date
                ORDER BY profile_date DESC
                LIMIT {_MAX_DAILY_HISTORY_DAYS}
            )
            SELECT *
            FROM filtered_rows
            WHERE profile_date IN (SELECT profile_date FROM recent_dates)
            ORDER BY profile_date
            """,
            tuple(params),
        )
        return [row.to_dict() for _, row in frame.iterrows()] if not frame.empty else []

    def has_daily_label_metric_rows(self, model_key: str) -> bool:
        filters = ["model_key = %s"]
        params: list[object] = [model_key]
        generation_id = self.get_latest_published_generation_id(model_key)
        if not generation_id:
            return False
        filters.append("source_run_id = %s")
        params.append(generation_id)
        frame = self._warehouse.query_params(
            f"""
            SELECT 1 AS has_rows
            FROM {self._table_names.daily_label_metrics}
            WHERE {" AND ".join(filters)}
            LIMIT 1
            """,
            tuple(params),
        )
        return not frame.empty

    def get_performance_bin_specs(self, model_key: str) -> dict[str, tuple[float, ...]]:
        generation_id = self.get_latest_published_generation_id(model_key)
        if not generation_id:
            return {}
        filters = ["model_key = %s"]
        params: list[object] = [model_key]
        filters.append("source_run_id = %s")
        params.append(generation_id)
        frame = self._warehouse.query_params(
            f"""
            SELECT feature_name, edges_json
            FROM {self._table_names.performance_bin_specs}
            WHERE {" AND ".join(filters)}
            ORDER BY feature_name
            """,
            tuple(params),
        )
        if frame.empty:
            return {}
        specs: dict[str, tuple[float, ...]] = {}
        for _, row in frame.iterrows():
            feature_name = _as_text(row.get("feature_name")).strip()
            if not feature_name:
                continue
            try:
                loaded = json.loads(_as_text(row.get("edges_json")))
            except (TypeError, ValueError):
                continue
            if not isinstance(loaded, list):
                continue
            edges = tuple(float(value) for value in loaded)
            if len(edges) < 2:
                continue
            specs[feature_name] = edges
        return specs

    def replace_performance_bin_specs(
        self,
        model_key: str,
        specs: dict[str, tuple[float, ...]],
        *,
        source_run_id: str | None = None,
    ) -> None:
        filters = ["model_key = %s"]
        params: list[object] = [model_key]
        if source_run_id:
            filters.append("source_run_id = %s")
            params.append(source_run_id)
        self._warehouse.execute_params(
            f"DELETE FROM {self._table_names.performance_bin_specs} WHERE {' AND '.join(filters)}",
            tuple(params),
        )
        payload = [
            (
                model_key,
                feature_name,
                json.dumps([float(value) for value in edges]),
                pd.Timestamp.now(tz=UTC).isoformat(),
                source_run_id or "",
            )
            for feature_name, edges in sorted(specs.items())
            if feature_name and len(edges) >= 2
        ]
        self._warehouse.execute_batch(
            f"""
            INSERT INTO {self._table_names.performance_bin_specs} (
                model_key, feature_name, edges_json, computed_at, source_run_id
            ) VALUES
            """.strip(),
            payload,
        )

    def _get_daily_quality_profile_rows_for_generation(
        self,
        model_key: str,
        *,
        source_run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        filters = ["model_key = %s"]
        params: list[object] = [model_key]
        if source_run_id:
            filters.append("source_run_id = %s")
            params.append(source_run_id)
        frame = self._warehouse.query_params(
            f"""
            SELECT *
            FROM {self._table_names.daily_quality_profiles}
            WHERE {" AND ".join(filters)}
            ORDER BY profile_date
            """,
            tuple(params),
        )
        return [row.to_dict() for _, row in frame.iterrows()] if not frame.empty else []

    def _rewrite_quality_summary(self, model_key: str, *, source_run_id: str | None = None) -> None:
        filters = ["model_key = %s"]
        params: list[object] = [model_key]
        if source_run_id:
            filters.append("source_run_id = %s")
            params.append(source_run_id)
        self._warehouse.execute_params(
            f"DELETE FROM {self._table_names.quality_metrics} WHERE {' AND '.join(filters)}",
            tuple(params),
        )
        quality_rows = _aggregate_quality_summary_rows(
            model_key,
            self._get_daily_quality_profile_rows_for_generation(
                model_key, source_run_id=source_run_id
            ),
            pd.Timestamp.now(tz=UTC).isoformat(),
        )
        self._insert_quality_rows(quality_rows, source_run_id=source_run_id)

    def replace_all_refresh_results(
        self, model_key: str, result: RefreshResult, source_run_id: str | None = None
    ) -> None:
        generation_id = source_run_id or ""
        self._insert_window_rows(result.window_rows, source_run_id=source_run_id)
        self._insert_drift_rows(result.drift_rows, source_run_id=generation_id)
        self._insert_quality_history_rows(result.quality_history_rows, source_run_id=generation_id)
        self._insert_daily_quality_profile_rows(
            result.daily_quality_profile_rows, source_run_id=source_run_id
        )
        self._insert_daily_class_quality_profile_rows(
            result.daily_class_quality_profile_rows, source_run_id=source_run_id
        )
        self._insert_daily_feature_profile_rows(
            result.daily_feature_profile_rows, source_run_id=source_run_id
        )
        self._insert_daily_class_feature_profile_rows(
            result.daily_class_feature_profile_rows, source_run_id=source_run_id
        )
        self._insert_performance_rows(result.performance_rows, source_run_id=generation_id)
        self._insert_daily_performance_profile_rows(
            result.daily_performance_profile_rows, source_run_id=source_run_id
        )
        self._insert_daily_label_metric_rows(
            result.daily_label_metric_rows, source_run_id=source_run_id
        )
        self.replace_performance_bin_specs(
            model_key, result.performance_bin_specs, source_run_id=generation_id
        )
        self._insert_incident_rows(result.incident_rows, source_run_id=generation_id)
        self._insert_incident_history_rows(
            result.incident_history_rows, source_run_id=generation_id
        )
        self._rewrite_quality_summary(model_key, source_run_id=generation_id)
        if not source_run_id:
            self._sync_read_model()

    def append_refresh_result(
        self, model_key: str, result: RefreshResult, source_run_id: str | None = None
    ) -> None:
        previous_generation_id = self.get_latest_published_generation_id(model_key)
        generation_id = source_run_id or previous_generation_id or ""
        if previous_generation_id and generation_id and previous_generation_id != generation_id:
            self._copy_generation_state(
                model_key,
                from_generation_id=previous_generation_id,
                to_generation_id=generation_id,
            )
        drift_windows = {
            (
                _as_text(row.get("baseline_start")),
                _as_text(row.get("baseline_end")),
                _as_text(row.get("window_start")),
                _as_text(row.get("window_end")),
            )
            for row in result.drift_rows
        }
        performance_windows = {
            (
                _as_text(row.get("window_start")),
                _as_text(row.get("window_end")),
            )
            for row in result.performance_rows
        }
        window_ids = {
            _as_text(row.get("window_id"))
            for row in result.window_rows
            if _as_text(row.get("window_id"))
        }
        quality_windows = {_as_text(row.get("window_id")) for row in result.quality_history_rows}
        if result.incident_history_replace_window_ids is not None:
            incident_history_windows = {
                _as_text(window_id)
                for window_id in result.incident_history_replace_window_ids
                if _as_text(window_id)
            } | {
                _as_text(row.get("window_id"))
                for row in result.incident_history_rows
                if _as_text(row.get("window_id"))
            }
        else:
            incident_history_windows = window_ids | {
                _as_text(row.get("window_id"))
                for row in result.incident_history_rows
                if _as_text(row.get("window_id"))
            }
        daily_quality_dates = {
            _as_text(row.get("profile_date"))
            for row in result.daily_quality_profile_rows
            if _as_text(row.get("profile_date"))
        }
        daily_class_quality_dates = daily_quality_dates | {
            _as_text(row.get("profile_date"))
            for row in result.daily_class_quality_profile_rows
            if _as_text(row.get("profile_date"))
        }
        daily_feature_dates = {
            _as_text(row.get("profile_date"))
            for row in result.daily_feature_profile_rows
            if _as_text(row.get("profile_date"))
        }
        daily_class_feature_dates = daily_feature_dates | {
            _as_text(row.get("profile_date"))
            for row in result.daily_class_feature_profile_rows
            if _as_text(row.get("profile_date"))
        }
        daily_performance_dates = {
            _as_text(row.get("profile_date"))
            for row in result.daily_performance_profile_rows
            if _as_text(row.get("profile_date"))
        }
        daily_label_metric_dates = {
            _as_text(row.get("profile_date"))
            for row in result.daily_label_metric_rows
            if _as_text(row.get("profile_date"))
        }

        for baseline_start, baseline_end, window_start, window_end in drift_windows:
            self._warehouse.execute_params(
                f"""
                DELETE FROM {self._table_names.drift_metrics}
                WHERE model_key = %s
                  AND source_run_id = %s
                  AND baseline_start = CAST(%s AS DATE)
                  AND baseline_end = CAST(%s AS DATE)
                  AND window_start = CAST(%s AS DATE)
                  AND window_end = CAST(%s AS DATE)
                """,
                (model_key, generation_id, baseline_start, baseline_end, window_start, window_end),
            )

        for window_start, window_end in performance_windows:
            self._warehouse.execute_params(
                f"""
                DELETE FROM {self._table_names.performance_metrics}
                WHERE model_key = %s
                  AND source_run_id = %s
                  AND window_start = CAST(%s AS DATE)
                  AND window_end = CAST(%s AS DATE)
                """,
                (model_key, generation_id, window_start, window_end),
            )

        window_rows_to_insert = list(result.window_rows)
        if window_rows_to_insert:
            lookup_generation_ids = [
                gen_id
                for gen_id in dict.fromkeys((previous_generation_id, generation_id))
                if gen_id
            ]
            existing_by_id, existing_by_key = self._load_existing_window_created_at(
                model_key, lookup_generation_ids
            )
            window_rows_to_insert = _preserve_window_created_at_rows(
                window_rows_to_insert,
                existing_by_id=existing_by_id,
                existing_by_key=existing_by_key,
            )

        for window_id in window_ids:
            self._warehouse.execute_params(
                f"DELETE FROM {self._table_names.comparison_windows} WHERE model_key = %s AND source_run_id = %s AND window_id = %s",
                (model_key, generation_id, window_id),
            )

        for window_id in quality_windows:
            self._warehouse.execute_params(
                f"DELETE FROM {self._table_names.quality_history} WHERE model_key = %s AND source_run_id = %s AND window_id = %s",
                (model_key, generation_id, window_id),
            )

        for window_id in incident_history_windows:
            self._warehouse.execute_params(
                f"DELETE FROM {self._table_names.incident_history} WHERE model_key = %s AND source_run_id = %s AND window_id = %s",
                (model_key, generation_id, window_id),
            )

        for profile_date in daily_quality_dates:
            self._warehouse.execute_params(
                f"DELETE FROM {self._table_names.daily_quality_profiles} WHERE model_key = %s AND source_run_id = %s AND profile_date = CAST(%s AS DATE)",
                (model_key, generation_id, profile_date),
            )

        for profile_date in daily_class_quality_dates:
            self._warehouse.execute_params(
                f"DELETE FROM {self._table_names.daily_class_quality_profiles} WHERE model_key = %s AND source_run_id = %s AND profile_date = CAST(%s AS DATE)",
                (model_key, generation_id, profile_date),
            )

        for profile_date in daily_feature_dates:
            self._warehouse.execute_params(
                f"DELETE FROM {self._table_names.daily_feature_profiles} WHERE model_key = %s AND source_run_id = %s AND profile_date = CAST(%s AS DATE)",
                (model_key, generation_id, profile_date),
            )

        for profile_date in daily_class_feature_dates:
            self._warehouse.execute_params(
                f"DELETE FROM {self._table_names.daily_class_feature_profiles} WHERE model_key = %s AND source_run_id = %s AND profile_date = CAST(%s AS DATE)",
                (model_key, generation_id, profile_date),
            )

        for profile_date in daily_performance_dates:
            self._warehouse.execute_params(
                f"DELETE FROM {self._table_names.daily_performance_profiles} WHERE model_key = %s AND source_run_id = %s AND profile_date = CAST(%s AS DATE)",
                (model_key, generation_id, profile_date),
            )

        for profile_date in daily_label_metric_dates:
            self._warehouse.execute_params(
                f"DELETE FROM {self._table_names.daily_label_metrics} WHERE model_key = %s AND source_run_id = %s AND profile_date = CAST(%s AS DATE)",
                (model_key, generation_id, profile_date),
            )

        if result.replace_current_incidents is not None:
            should_replace_incidents = bool(result.replace_current_incidents)
        else:
            should_replace_incidents = bool(result.incident_rows or result.incident_history_rows)
            if not should_replace_incidents and result.window_rows:
                max_result_window_end = max(
                    (_as_text(row.get("window_end")) for row in result.window_rows),
                    default="",
                )
                max_persisted_window_end = max(
                    (str(key[3]) for key in self.get_existing_window_keys(model_key)),
                    default="",
                )
                should_replace_incidents = not max_persisted_window_end or (
                    bool(max_result_window_end)
                    and max_result_window_end >= max_persisted_window_end
                )
        if should_replace_incidents:
            self._warehouse.execute_params(
                f"DELETE FROM {self._table_names.incidents} WHERE model_key = %s AND source_run_id = %s",
                (model_key, generation_id),
            )

        self._insert_window_rows(window_rows_to_insert, source_run_id=generation_id)
        self._insert_drift_rows(result.drift_rows, source_run_id=generation_id)
        self._insert_quality_history_rows(result.quality_history_rows, source_run_id=generation_id)
        self._insert_daily_quality_profile_rows(
            result.daily_quality_profile_rows, source_run_id=generation_id
        )
        self._insert_daily_class_quality_profile_rows(
            result.daily_class_quality_profile_rows, source_run_id=generation_id
        )
        self._insert_daily_feature_profile_rows(
            result.daily_feature_profile_rows, source_run_id=generation_id
        )
        self._insert_daily_class_feature_profile_rows(
            result.daily_class_feature_profile_rows, source_run_id=generation_id
        )
        self._insert_performance_rows(result.performance_rows, source_run_id=generation_id)
        self._insert_daily_performance_profile_rows(
            result.daily_performance_profile_rows, source_run_id=generation_id
        )
        self._insert_daily_label_metric_rows(
            result.daily_label_metric_rows, source_run_id=generation_id
        )
        if result.performance_bin_specs:
            persisted_specs = self.get_performance_bin_specs(model_key)
            persisted_specs.update(result.performance_bin_specs)
            self.replace_performance_bin_specs(
                model_key, persisted_specs, source_run_id=generation_id
            )
        self._insert_incident_rows(result.incident_rows, source_run_id=generation_id)
        self._insert_incident_history_rows(
            result.incident_history_rows, source_run_id=generation_id
        )
        self._rewrite_quality_summary(model_key, source_run_id=generation_id)
        if not source_run_id:
            self._sync_read_model()

    def _insert_drift_rows(self, rows: list[dict], *, source_run_id: str | None = None) -> None:
        payload = [
            (
                row["model_key"],
                row["window_id"],
                row["feature_name"],
                row["metric_name"],
                row["metric_value"],
                row["window_start"],
                row["window_end"],
                row["baseline_start"],
                row["baseline_end"],
                row["ref_mean"],
                row["cur_mean"],
                row["ref_std"],
                row["cur_std"],
                row["ref_null_pct"],
                row["cur_null_pct"],
                row["ref_count"],
                row["cur_count"],
                row["computed_at"],
                source_run_id or "",
            )
            for row in rows
        ]
        self._warehouse.execute_batch(
            f"""
            INSERT INTO {self._table_names.drift_metrics} (
                model_key, window_id, feature_name, metric_name, metric_value,
                window_start, window_end, baseline_start, baseline_end,
                ref_mean, cur_mean, ref_std, cur_std,
                ref_null_pct, cur_null_pct, ref_count, cur_count, computed_at, source_run_id
            ) VALUES
            """.strip(),
            payload,
        )

    def _insert_quality_rows(self, rows: list[dict], *, source_run_id: str | None = None) -> None:
        payload = [
            (
                row["model_key"],
                row["total_rows"],
                row["min_date"],
                row["max_date"],
                row["prediction_mean"],
                row["prediction_std"],
                row["daily_volume"],
                row["null_rates"],
                row["computed_at"],
                source_run_id or "",
            )
            for row in rows
        ]
        self._warehouse.execute_batch(
            f"""
            INSERT INTO {self._table_names.quality_metrics} (
                model_key, total_rows, min_date, max_date,
                prediction_mean, prediction_std, daily_volume, null_rates, computed_at, source_run_id
            ) VALUES
            """.strip(),
            payload,
        )

    def _insert_window_rows(self, rows: list[dict], *, source_run_id: str | None = None) -> None:
        default_created_at = pd.Timestamp.now(tz=UTC).isoformat(timespec="seconds")
        payload = [
            (
                row["window_id"],
                row["model_key"],
                row["window_grain"],
                row["window_start"],
                row["window_end"],
                row["baseline_start"],
                row["baseline_end"],
                row["baseline_kind"],
                _as_text(row.get("created_at")).strip() or default_created_at,
                _as_text(row.get("source_observed_at")).strip() or None,
                source_run_id or "",
            )
            for row in rows
        ]
        self._warehouse.execute_batch(
            f"""
            INSERT INTO {self._table_names.comparison_windows} (
                window_id, model_key, window_grain,
                window_start, window_end,
                baseline_start, baseline_end, baseline_kind,
                created_at, source_observed_at, source_run_id
            ) VALUES
            """.strip(),
            payload,
        )

    def _insert_quality_history_rows(
        self, rows: list[dict], *, source_run_id: str | None = None
    ) -> None:
        payload = [
            (
                row["model_key"],
                row["window_id"],
                row["window_start"],
                row["window_end"],
                row["baseline_start"],
                row["baseline_end"],
                row["row_count"],
                row["prediction_mean"],
                row["prediction_std"],
                row["null_rates"],
                row["computed_at"],
                source_run_id or "",
            )
            for row in rows
        ]
        self._warehouse.execute_batch(
            f"""
            INSERT INTO {self._table_names.quality_history} (
                model_key, window_id, window_start, window_end,
                baseline_start, baseline_end, row_count,
                prediction_mean, prediction_std, null_rates, computed_at, source_run_id
            ) VALUES
            """.strip(),
            payload,
        )

    def _insert_daily_quality_profile_rows(
        self, rows: list[dict], *, source_run_id: str | None = None
    ) -> None:
        payload = [
            (
                row["model_key"],
                row["profile_date"],
                row["row_count"],
                row["prediction_mean"],
                row["prediction_std"],
                row["null_rates"],
                row["label_row_count"],
                row["computed_at"],
                source_run_id or "",
            )
            for row in rows
        ]
        self._warehouse.execute_batch(
            f"""
            INSERT INTO {self._table_names.daily_quality_profiles} (
                model_key, profile_date, row_count,
                prediction_mean, prediction_std, null_rates, label_row_count,
                computed_at, source_run_id
            ) VALUES
            """.strip(),
            payload,
        )

    def _insert_daily_class_quality_profile_rows(
        self, rows: list[dict], *, source_run_id: str | None = None
    ) -> None:
        payload = [
            (
                row["model_key"],
                row["profile_date"],
                row["class_basis"],
                row["class_value"],
                row["row_count"],
                row["prediction_mean"],
                row["prediction_std"],
                row["null_rates"],
                row["label_row_count"],
                row["computed_at"],
                source_run_id or "",
            )
            for row in rows
        ]
        self._warehouse.execute_batch(
            f"""
            INSERT INTO {self._table_names.daily_class_quality_profiles} (
                model_key, profile_date, class_basis, class_value, row_count,
                prediction_mean, prediction_std, null_rates, label_row_count,
                computed_at, source_run_id
            ) VALUES
            """.strip(),
            payload,
        )

    def _insert_daily_feature_profile_rows(
        self, rows: list[dict], *, source_run_id: str | None = None
    ) -> None:
        payload = [
            (
                row["model_key"],
                row["profile_date"],
                row["feature_name"],
                row["feature_kind"],
                row["row_count"],
                row["non_null_count"],
                row["null_pct"],
                row["mean"],
                row["std"],
                row["min_value"],
                row["max_value"],
                row["distribution_json"],
                row["computed_at"],
                source_run_id or "",
            )
            for row in rows
        ]
        self._warehouse.execute_batch(
            f"""
            INSERT INTO {self._table_names.daily_feature_profiles} (
                model_key, profile_date, feature_name, feature_kind,
                row_count, non_null_count, null_pct,
                mean, std, min_value, max_value,
                distribution_json, computed_at, source_run_id
            ) VALUES
            """.strip(),
            payload,
        )

    def _insert_daily_class_feature_profile_rows(
        self, rows: list[dict], *, source_run_id: str | None = None
    ) -> None:
        payload = [
            (
                row["model_key"],
                row["profile_date"],
                row["class_basis"],
                row["class_value"],
                row["feature_name"],
                row["feature_kind"],
                row["row_count"],
                row["non_null_count"],
                row["null_pct"],
                row["mean"],
                row["std"],
                row["min_value"],
                row["max_value"],
                row["distribution_json"],
                row["computed_at"],
                source_run_id or "",
            )
            for row in rows
        ]
        self._warehouse.execute_batch(
            f"""
            INSERT INTO {self._table_names.daily_class_feature_profiles} (
                model_key, profile_date, class_basis, class_value, feature_name, feature_kind,
                row_count, non_null_count, null_pct,
                mean, std, min_value, max_value,
                distribution_json, computed_at, source_run_id
            ) VALUES
            """.strip(),
            payload,
        )

    def _insert_performance_rows(
        self, rows: list[dict], *, source_run_id: str | None = None
    ) -> None:
        payload = [
            (
                row["model_key"],
                row["window_id"],
                row["feature_name"],
                row["bin_label"],
                row["baseline_metric"],
                row["current_metric"],
                row["delta"],
                row["volume_pct"],
                row["contribution"],
                row["metric_name"],
                row["window_start"],
                row["window_end"],
                row["computed_at"],
                source_run_id or "",
            )
            for row in rows
        ]
        self._warehouse.execute_batch(
            f"""
            INSERT INTO {self._table_names.performance_metrics} (
                model_key, window_id, feature_name, bin_label,
                baseline_metric, current_metric, delta,
                volume_pct, contribution, metric_name,
                window_start, window_end, computed_at, source_run_id
            ) VALUES
            """.strip(),
            payload,
        )

    def _insert_daily_performance_profile_rows(
        self, rows: list[dict], *, source_run_id: str | None = None
    ) -> None:
        payload = [
            (
                row["model_key"],
                row["profile_date"],
                row["feature_name"],
                row["bin_label"],
                row["metric_name"],
                row["metric_value"],
                row["row_count"],
                row["volume_pct"],
                row["computed_at"],
                source_run_id or "",
            )
            for row in rows
        ]
        self._warehouse.execute_batch(
            f"""
            INSERT INTO {self._table_names.daily_performance_profiles} (
                model_key, profile_date, feature_name, bin_label,
                metric_name, metric_value, row_count, volume_pct, computed_at, source_run_id
            ) VALUES
            """.strip(),
            payload,
        )

    def _insert_daily_label_metric_rows(
        self, rows: list[dict], *, source_run_id: str | None = None
    ) -> None:
        payload = [
            (
                row["model_key"],
                row["profile_date"],
                row["actual_positive_count"],
                row["actual_negative_count"],
                row["predicted_positive_count"],
                row["predicted_negative_count"],
                row["tp"],
                row["fp"],
                row["fn"],
                row["tn"],
                row["precision"],
                row["recall"],
                row["f1"],
                row["accuracy"],
                row["computed_at"],
                source_run_id or "",
            )
            for row in rows
        ]
        self._warehouse.execute_batch(
            f"""
            INSERT INTO {self._table_names.daily_label_metrics} (
                model_key, profile_date,
                actual_positive_count, actual_negative_count,
                predicted_positive_count, predicted_negative_count,
                tp, fp, fn, tn,
                precision, recall, f1, accuracy,
                computed_at, source_run_id
            ) VALUES
            """.strip(),
            payload,
        )

    def _insert_incident_rows(self, rows: list[dict], *, source_run_id: str | None = None) -> None:
        payload = [
            (
                row["model_key"],
                row["feature_name"],
                row["metric_name"],
                row["severity"],
                row["status"],
                row["metric_value"],
                row["window_end"],
                row["observed_at"],
                source_run_id or "",
            )
            for row in rows
        ]
        self._warehouse.execute_batch(
            f"""
            INSERT INTO {self._table_names.incidents} (
                model_key, feature_name, metric_name,
                severity, status, metric_value, window_end, observed_at, source_run_id
            ) VALUES
            """.strip(),
            payload,
        )

    def _insert_incident_history_rows(
        self, rows: list[dict], *, source_run_id: str | None = None
    ) -> None:
        payload = [
            (
                row["model_key"],
                row["feature_name"],
                row["metric_name"],
                row["event_type"],
                row["severity"],
                row["status"],
                row["metric_value"],
                row["window_id"],
                row["window_start"],
                row["window_end"],
                row["baseline_start"],
                row["baseline_end"],
                row["observed_at"],
                source_run_id or "",
            )
            for row in rows
        ]
        self._warehouse.execute_batch(
            f"""
            INSERT INTO {self._table_names.incident_history} (
                model_key, feature_name, metric_name,
                event_type, severity, status, metric_value,
                window_id, window_start, window_end, baseline_start, baseline_end, observed_at, source_run_id
            ) VALUES
            """.strip(),
            payload,
        )

    def get_current_incident_state(
        self, model_key: str
    ) -> dict[tuple[str, str, str], dict[str, Any]]:
        generation_id = self.get_latest_published_generation_id(model_key)
        if not generation_id:
            return {}
        filters = ["model_key = %s", "status = 'open'"]
        params: list[object] = [model_key]
        filters.append("source_run_id = %s")
        params.append(generation_id)
        frame = self._warehouse.query_params(
            f"""
            SELECT model_key, feature_name, metric_name, severity, status, metric_value, window_end, observed_at
            FROM {self._table_names.incidents}
            WHERE {" AND ".join(filters)}
            """,
            tuple(params),
        )
        if frame.empty:
            return {}
        state: dict[tuple[str, str, str], dict[str, Any]] = {}
        for _, row in frame.iterrows():
            key = (
                _as_text(row.get("model_key")),
                _as_text(row.get("feature_name")),
                _as_text(row.get("metric_name")),
            )
            state[key] = {
                "model_key": key[0],
                "feature_name": key[1],
                "metric_name": key[2],
                "severity": _as_text(row.get("severity")),
                "status": _as_text(row.get("status")) or "open",
                "metric_value": float(row.get("metric_value") or 0.0),
                "window_end": _as_text(row.get("window_end")),
                "observed_at": _as_text(row.get("observed_at")),
            }
        return state

    def get_open_incident_episodes(self) -> dict[tuple[str, str, str], str]:
        """Map each open incident key to the window_end of its latest ``opened`` event."""
        frame = self._warehouse.query(
            f"""
            WITH latest_published AS (
                SELECT model_key, generation_id
                FROM (
                    SELECT
                        model_key,
                        generation_id,
                        ROW_NUMBER() OVER (
                            PARTITION BY model_key
                            ORDER BY published_at DESC, completed_at DESC, started_at DESC
                        ) AS row_num
                    FROM {self._table_names.refresh_runs}
                    WHERE generation_id IS NOT NULL
                      AND generation_id <> ''
                      AND published_at IS NOT NULL
                ) ranked_generations
                WHERE row_num = 1
            ),
            open_incidents AS (
                SELECT incidents.model_key, incidents.feature_name, incidents.metric_name, incidents.window_end
                FROM {self._table_names.incidents} incidents
                INNER JOIN latest_published published
                    ON incidents.model_key = published.model_key
                   AND incidents.source_run_id = published.generation_id
                WHERE incidents.status = 'open'
            ),
            opened_events AS (
                SELECT history.model_key, history.feature_name, history.metric_name, MAX(history.window_end) AS episode_window_end
                FROM {self._table_names.incident_history} history
                INNER JOIN latest_published published
                    ON history.model_key = published.model_key
                   AND history.source_run_id = published.generation_id
                WHERE history.event_type = 'opened'
                GROUP BY history.model_key, history.feature_name, history.metric_name
            )
            SELECT
                o.model_key,
                o.feature_name,
                o.metric_name,
                CAST(COALESCE(e.episode_window_end, o.window_end) AS STRING) AS episode_window_end
            FROM open_incidents o
            LEFT JOIN opened_events e
                ON o.model_key = e.model_key
               AND o.feature_name = e.feature_name
               AND o.metric_name = e.metric_name
            """
        )
        if frame.empty:
            return {}
        return {
            (
                _as_text(row.get("model_key")),
                _as_text(row.get("feature_name")),
                _as_text(row.get("metric_name")),
            ): _as_text(row.get("episode_window_end"))[:10]
            for _, row in frame.iterrows()
        }

    def get_incident_actions(self) -> list[dict[str, Any]]:
        try:
            frame = self._warehouse.query(
                f"""
                SELECT
                    action_id,
                    model_key,
                    feature_name,
                    metric_name,
                    CAST(episode_window_end AS STRING) AS episode_window_end,
                    action,
                    assignee,
                    note,
                    actor,
                    CAST(created_at AS STRING) AS created_at
                FROM {self._table_names.incident_actions}
                ORDER BY created_at
                """
            )
        except Exception as error:
            # Deployments that have not re-run setup since this table was added.
            if _is_not_found_error(error):
                return []
            raise
        if frame.empty:
            return []
        return [row.to_dict() for _, row in frame.iterrows()]

    def record_incident_action(
        self,
        *,
        model_key: str,
        feature_name: str,
        metric_name: str,
        episode_window_end: str,
        action: str,
        actor: str,
        assignee: str = "",
        note: str = "",
    ) -> str:
        validate_incident_action(action, assignee=assignee, note=note)
        if not episode_window_end:
            raise ValueError(
                "Incident episode is unknown; reload the Incidents page and try again."
            )
        action_id = uuid4().hex
        statement = f"""
            INSERT INTO {self._table_names.incident_actions}
                (action_id, model_key, feature_name, metric_name, episode_window_end, action, assignee, note, actor, created_at)
            VALUES (%s, %s, %s, %s, CAST(%s AS DATE), %s, %s, %s, %s, current_timestamp())
        """
        params = (
            action_id,
            model_key,
            feature_name,
            metric_name,
            episode_window_end[:10],
            action,
            assignee.strip(),
            note.strip(),
            actor.strip() or "unknown",
        )
        try:
            self._warehouse.execute_params(statement, params)
        except Exception as error:
            if not _is_not_found_error(error):
                raise
            # The INSERT failed before writing anything, so retrying once
            # after creating the table cannot duplicate the action.
            self._warehouse.execute(ddl(self._table_names)["incident_actions"])
            self._warehouse.execute_params(statement, params)
        return action_id

    def _get_monitor_summary_from_warehouse(self) -> pd.DataFrame:
        return self._warehouse.query(
            f"""
            WITH latest_published AS (
                SELECT model_key, generation_id
                FROM (
                    SELECT
                        model_key,
                        generation_id,
                        ROW_NUMBER() OVER (
                            PARTITION BY model_key
                            ORDER BY published_at DESC, completed_at DESC, started_at DESC
                        ) AS row_num
                    FROM {self._table_names.refresh_runs}
                    WHERE generation_id IS NOT NULL
                      AND generation_id <> ''
                      AND published_at IS NOT NULL
                ) ranked_generations
                WHERE row_num = 1
            ),
            historical_drift AS (
                SELECT
                    d.model_key,
                    COALESCE(MAX(CASE WHEN metric_name = 'psi' THEN metric_value END), 0) AS max_psi,
                    COUNT(DISTINCT CASE WHEN metric_name = 'psi' THEN feature_name END) AS feature_count,
                    MAX(window_end) AS latest_window_end
                FROM {self._table_names.drift_metrics} d
                INNER JOIN latest_published published
                    ON d.model_key = published.model_key
                   AND d.source_run_id = published.generation_id
                GROUP BY d.model_key
            ),
            latest_quality AS (
                SELECT q.*
                FROM {self._table_names.quality_metrics} q
                INNER JOIN latest_published published
                    ON q.model_key = published.model_key
                   AND q.source_run_id = published.generation_id
                INNER JOIN (
                    SELECT quality.model_key, MAX(quality.computed_at) AS latest_computed_at
                    FROM {self._table_names.quality_metrics} quality
                    INNER JOIN latest_published published_quality
                        ON quality.model_key = published_quality.model_key
                       AND quality.source_run_id = published_quality.generation_id
                    GROUP BY quality.model_key
                ) latest
                    ON q.model_key = latest.model_key
                   AND q.computed_at = latest.latest_computed_at
            ),
            open_incidents AS (
                SELECT incidents.model_key, COUNT(*) AS open_incident_count
                FROM {self._table_names.incidents} incidents
                INNER JOIN latest_published published
                    ON incidents.model_key = published.model_key
                   AND incidents.source_run_id = published.generation_id
                WHERE incidents.status = 'open'
                GROUP BY incidents.model_key
            )
            SELECT
                c.model_key,
                c.display_name,
                COALESCE(d.max_psi, 0) AS max_psi,
                COALESCE(d.feature_count, 0) AS feature_count,
                d.latest_window_end,
                q.total_rows,
                q.max_date AS latest_data_date,
                q.computed_at AS last_refresh_at,
                COALESCE(i.open_incident_count, 0) AS open_incident_count
            FROM {self._table_names.monitor_configs} c
            LEFT JOIN historical_drift d
                ON c.model_key = d.model_key
            LEFT JOIN latest_quality q
                ON c.model_key = q.model_key
            LEFT JOIN open_incidents i
                ON c.model_key = i.model_key
            WHERE c.status = 'active'
            ORDER BY max_psi DESC, c.display_name
            """
        )

    def _get_open_incidents_from_warehouse(self) -> pd.DataFrame:
        return self._warehouse.query(
            f"""
            WITH latest_published AS (
                SELECT model_key, generation_id
                FROM (
                    SELECT
                        model_key,
                        generation_id,
                        ROW_NUMBER() OVER (
                            PARTITION BY model_key
                            ORDER BY published_at DESC, completed_at DESC, started_at DESC
                        ) AS row_num
                    FROM {self._table_names.refresh_runs}
                    WHERE generation_id IS NOT NULL
                      AND generation_id <> ''
                      AND published_at IS NOT NULL
                ) ranked_generations
                WHERE row_num = 1
            )
            SELECT incidents.model_key, feature_name, metric_name, severity, metric_value, window_end, observed_at
            FROM {self._table_names.incidents} incidents
            INNER JOIN latest_published published
                ON incidents.model_key = published.model_key
               AND incidents.source_run_id = published.generation_id
            WHERE incidents.status = 'open'
            ORDER BY
                CASE severity WHEN 'critical' THEN 0 ELSE 1 END,
                observed_at DESC
            """
        )

    def _get_dashboard_source_revision(self) -> tuple[str, int] | None:
        import hashlib

        frame = self._warehouse.query(
            f"""
            WITH config_state AS (
                SELECT
                    'config' AS source_kind,
                    model_key,
                    status AS state_value,
                    CAST(updated_at AS STRING) AS watermark_ts
                FROM {self._table_names.monitor_configs}
            ),
            latest_published AS (
                SELECT
                    'published' AS source_kind,
                    model_key,
                    generation_id AS state_value,
                    CAST(published_at AS STRING) AS watermark_ts
                FROM (
                    SELECT
                        model_key,
                        generation_id,
                        published_at,
                        ROW_NUMBER() OVER (
                            PARTITION BY model_key
                            ORDER BY published_at DESC, completed_at DESC, started_at DESC
                        ) AS row_num
                    FROM {self._table_names.refresh_runs}
                    WHERE generation_id IS NOT NULL
                      AND generation_id <> ''
                      AND published_at IS NOT NULL
                ) ranked_generations
                WHERE row_num = 1
            )
            SELECT source_kind, model_key, state_value, watermark_ts
            FROM config_state
            UNION ALL
            SELECT source_kind, model_key, state_value, watermark_ts
            FROM latest_published
            """
        )
        if not isinstance(frame, pd.DataFrame):
            return None
        required_columns = {"source_kind", "model_key", "state_value", "watermark_ts"}
        if not required_columns.issubset(set(frame.columns)):
            return None

        active_configs: list[tuple[str, str]] = []
        all_configs: list[tuple[str, str, str]] = []
        published_generations: list[tuple[str, str, str]] = []
        max_data_watermark_us = 0

        for _, row in frame.iterrows():
            source_kind = _as_text(row.get("source_kind")).strip().lower()
            model_key = _as_text(row.get("model_key")).strip()
            state_value = _as_text(row.get("state_value")).strip()
            watermark_raw = _as_text(row.get("watermark_ts")).strip()
            parsed_ts = _parse_utc_timestamp(watermark_raw)
            watermark_iso = parsed_ts.isoformat() if parsed_ts is not None else watermark_raw
            if parsed_ts is not None:
                ts_us = LakebaseReadModel.datetime_to_epoch_us(parsed_ts.to_pydatetime())
                if ts_us > max_data_watermark_us:
                    max_data_watermark_us = ts_us
            if source_kind == "config":
                normalized_status = state_value.lower()
                all_configs.append((model_key, normalized_status, watermark_iso))
                if normalized_status == "active":
                    active_configs.append((model_key, watermark_iso))
            elif source_kind == "published":
                published_generations.append((model_key, state_value, watermark_iso))

        active_configs.sort()
        all_configs.sort()
        published_generations.sort()
        payload = {
            "active_configs": active_configs,
            "all_configs": all_configs,
            "published": published_generations,
        }
        canonical = json.dumps(payload, separators=(",", ":"), sort_keys=True)
        revision = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return revision, max_data_watermark_us

    def _replace_read_model_projection(
        self,
        *,
        configs: list[MonitorConfig],
        summary: pd.DataFrame,
        incidents: pd.DataFrame,
        source_revision: str,
        source_watermark_us: int,
    ) -> bool:
        import inspect

        replace_fn = self._read_model.replace_dashboard_projection
        kwargs: dict[str, Any] = {
            "configs": configs,
            "summary": summary,
            "incidents": incidents,
        }
        try:
            params = inspect.signature(replace_fn).parameters
        except (TypeError, ValueError):
            params = {}
        accepts_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
        if accepts_var_kw or "source_revision" in params:
            kwargs["source_revision"] = source_revision
        if accepts_var_kw or "source_watermark_us" in params:
            kwargs["source_watermark_us"] = source_watermark_us
        result = replace_fn(**kwargs)
        return True if result is None else bool(result)

    def _mark_read_model_degraded(
        self,
        error_message: str,
        *,
        max_watermark_us: int | None = None,
    ) -> None:
        import inspect

        marker = getattr(self._read_model, "mark_projection_degraded", None)
        if not callable(marker):
            return
        try:
            params = inspect.signature(marker).parameters
        except (TypeError, ValueError):
            params = {}
        accepts_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
        if max_watermark_us is not None and (accepts_var_kw or "max_watermark_us" in params):
            marker(error_message, max_watermark_us=max_watermark_us)
            return
        marker(error_message)

    def _sync_read_model(self) -> None:
        if not self._read_model or not self._read_model.configured:
            return
        called_replace = False
        capture_watermark_us: int | None = None
        try:
            capture_watermark_us = LakebaseReadModel.next_watermark_us()
            rev_before = self._get_dashboard_source_revision()
            configs = self.list_monitor_configs(status="active")
            summary = self._get_monitor_summary_from_warehouse()
            incidents = self._get_open_incidents_from_warehouse()
            rev_after = self._get_dashboard_source_revision()

            if rev_before is not None and rev_after is not None and rev_before[0] != rev_after[0]:
                capture_watermark_us = LakebaseReadModel.next_watermark_us()
                rev_before = rev_after
                configs = self.list_monitor_configs(status="active")
                summary = self._get_monitor_summary_from_warehouse()
                incidents = self._get_open_incidents_from_warehouse()
                rev_after = self._get_dashboard_source_revision()

            if rev_before is not None and rev_after is not None and rev_before[0] != rev_after[0]:
                logger.warning(
                    "Warehouse revision changed during read-model snapshot capture; "
                    "skipping projection replacement and marking projection degraded."
                )
                self._mark_read_model_degraded(
                    "Warehouse revision changed during read-model snapshot capture",
                    max_watermark_us=max(rev_after[1], capture_watermark_us),
                )
                return

            if rev_before is not None and rev_after is not None:
                source_revision = rev_after[0]
                source_watermark_us = max(rev_after[1], capture_watermark_us)
            else:
                source_revision = ""
                source_watermark_us = capture_watermark_us

            called_replace = True
            self._replace_read_model_projection(
                configs=configs,
                summary=summary,
                incidents=incidents,
                source_revision=source_revision,
                source_watermark_us=source_watermark_us,
            )
        except Exception as error:
            if not called_replace:
                self._mark_read_model_degraded(
                    str(error),
                    max_watermark_us=capture_watermark_us,
                )
            logger.warning("Lakebase read-model sync failed: %s", error)

    @staticmethod
    def _call_has_synced_projection(
        checker: Callable[..., Any],
        *,
        expected_source_revision: str | None,
    ) -> bool:
        import inspect

        try:
            params = inspect.signature(checker).parameters
        except (TypeError, ValueError):
            params = {}
        accepts_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
        if accepts_var_kw or "expected_source_revision" in params:
            return bool(checker(expected_source_revision=expected_source_revision))
        return bool(checker())

    def _read_model_projection_fresh(self) -> tuple[bool, str]:
        if not self._read_model or not self._read_model.configured:
            return False, "read model not configured"
        checker = getattr(self._read_model, "has_synced_projection", None)
        if not callable(checker):
            return False, "freshness checker unavailable"

        metadata_getter = getattr(self._read_model, "get_projection_metadata", None)
        if callable(metadata_getter):
            meta = metadata_getter()
            if meta is not None:
                sync_status = str(meta.get("sync_status") or "").strip().lower()
                if sync_status == "degraded":
                    last_error = str(meta.get("last_error") or "").strip()
                    if last_error:
                        return False, f"sync_status=degraded: {last_error}"
                    return False, "sync_status=degraded"
                if sync_status not in {"ready", "legacy"}:
                    return False, f"sync_status={sync_status or 'unknown'}"
            elif not self._call_has_synced_projection(checker, expected_source_revision=None):
                return False, "projection not synced"

        try:
            source_rev = self._get_dashboard_source_revision()
        except Exception as error:
            return False, f"warehouse source revision check failed: {error}"

        expected_revision = source_rev[0] if source_rev is not None else None
        if not self._call_has_synced_projection(
            checker, expected_source_revision=expected_revision
        ):
            if expected_revision is not None:
                return False, "source_revision mismatch"
            return False, "projection not ready"
        return True, "ready"

    def _read_model_projection_synced(self) -> bool:
        is_fresh, _reason = self._read_model_projection_fresh()
        return is_fresh

    def get_monitor_summary(self) -> pd.DataFrame:
        if self._read_model and self._read_model.configured:
            try:
                checker = getattr(self._read_model, "has_synced_projection", None)
                if callable(checker):
                    is_fresh, reason = self._read_model_projection_fresh()
                    if is_fresh:
                        return self._read_model.get_monitor_summary()
                    logger.warning(
                        "Lakebase dashboard projection is stale or degraded (%s); falling back to warehouse.",
                        reason,
                    )
                else:
                    summary = self._read_model.get_monitor_summary()
                    if not summary.empty:
                        return summary
                    logger.warning(
                        "Lakebase summary read returned no rows, falling back to warehouse."
                    )
            except Exception as error:
                logger.warning("Lakebase summary read failed, falling back to warehouse: %s", error)
        return self._get_monitor_summary_from_warehouse()

    def get_open_incidents(self) -> pd.DataFrame:
        if self._read_model and self._read_model.configured:
            try:
                checker = getattr(self._read_model, "has_synced_projection", None)
                if callable(checker):
                    is_fresh, reason = self._read_model_projection_fresh()
                    if is_fresh:
                        return self._read_model.get_open_incidents()
                    logger.warning(
                        "Lakebase dashboard projection is stale or degraded (%s); falling back to warehouse.",
                        reason,
                    )
                else:
                    incidents = self._read_model.get_open_incidents()
                    if not incidents.empty:
                        return incidents
                    logger.warning(
                        "Lakebase incidents read returned no rows, falling back to warehouse."
                    )
            except Exception as error:
                logger.warning(
                    "Lakebase incidents read failed, falling back to warehouse: %s", error
                )
        return self._get_open_incidents_from_warehouse()


def _build_read_model(
    *,
    use_lakebase_read_model: bool | None = None,
    lakebase_instance_name: str | None = None,
    lakebase_database_name: str | None = None,
    lakebase_host: str | None = None,
    lakebase_port: int | None = None,
    lakebase_pguser: str | None = None,
    lakebase_password: str | None = None,
    lakebase_sslmode: str | None = None,
    lakebase_schema: str | None = None,
) -> LakebaseReadModel | None:
    enabled = (
        settings.use_lakebase_read_model
        if use_lakebase_read_model is None
        else bool(use_lakebase_read_model)
    )
    if not enabled:
        return None
    connection = LakebaseConnection.get_pooled(
        instance_name=lakebase_instance_name
        if lakebase_instance_name is not None
        else settings.lakebase_instance_name,
        database_name=lakebase_database_name
        if lakebase_database_name is not None
        else settings.lakebase_database_name,
        host=lakebase_host if lakebase_host is not None else settings.lakebase_host,
        port=lakebase_port if lakebase_port is not None else settings.lakebase_port,
        user=lakebase_pguser if lakebase_pguser is not None else settings.lakebase_pguser,
        password=lakebase_password if lakebase_password is not None else settings.lakebase_password,
        sslmode=lakebase_sslmode if lakebase_sslmode is not None else settings.lakebase_sslmode,
    )
    if not connection.configured:
        return None
    return LakebaseReadModel(
        connection=connection,
        schema=lakebase_schema or settings.lakebase_schema,
    )


def build_repository(
    *,
    warehouse_id: str = "",
    catalog: str | None = None,
    schema: str | None = None,
    use_lakebase_read_model: bool | None = None,
    lakebase_instance_name: str | None = None,
    lakebase_database_name: str | None = None,
    lakebase_host: str | None = None,
    lakebase_port: int | None = None,
    lakebase_pguser: str | None = None,
    lakebase_password: str | None = None,
    lakebase_sslmode: str | None = None,
    lakebase_schema: str | None = None,
    source_warehouse_resolver: Callable[[WarehouseConnection], WarehouseConnection] | None = None,
) -> ControlPlaneRepository:
    """Build a repository.

    ``source_warehouse_resolver`` receives the service-principal connection
    and returns the connection to use for source-table reads. The app passes
    ``user_auth.resolve_source_warehouse`` so those reads run as the signed-in
    user; the refresh job passes nothing and reads as its own identity.
    """
    warehouse = get_warehouse(warehouse_id=warehouse_id or settings.sql_warehouse_id)
    source_warehouse = (
        source_warehouse_resolver(warehouse) if source_warehouse_resolver is not None else None
    )
    return ControlPlaneRepository(
        warehouse=warehouse,
        source_warehouse=source_warehouse,
        table_names=TableNames(
            catalog=catalog or settings.control_plane_catalog,
            schema=schema or settings.control_plane_schema,
        ),
        read_model=_build_read_model(
            use_lakebase_read_model=use_lakebase_read_model,
            lakebase_instance_name=lakebase_instance_name,
            lakebase_database_name=lakebase_database_name,
            lakebase_host=lakebase_host,
            lakebase_port=lakebase_port,
            lakebase_pguser=lakebase_pguser,
            lakebase_password=lakebase_password,
            lakebase_sslmode=lakebase_sslmode,
            lakebase_schema=lakebase_schema,
        ),
    )
