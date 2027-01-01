from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

DEFAULT_REFRESH_TIMEOUT_SECONDS = 14400
DEFAULT_REFRESH_STALE_RUN_BUFFER_MINUTES = 15
DEFAULT_REFRESH_STALE_RUN_MINUTES = (
    math.ceil(DEFAULT_REFRESH_TIMEOUT_SECONDS / 60) + DEFAULT_REFRESH_STALE_RUN_BUFFER_MINUTES
)


def _env_string(name: str, default: str = "") -> str:
    raw = os.getenv(name, "").strip()
    return raw if raw else default


def _optional_bool(name: str) -> bool | None:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return None
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    logger.warning("%s=%r is not a valid boolean; using default", name, raw)
    return None


def _env_int(name: str, default: int, *, min_value: int | None = None) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s=%r is not a valid integer; using default %s", name, raw, default)
        return default
    if min_value is not None and value < min_value:
        logger.warning("%s=%r is below minimum %s; using default %s", name, raw, min_value, default)
        return default
    return value


def _default_use_lakebase_read_model() -> bool:
    explicit = _optional_bool("USE_LAKEBASE_READ_MODEL")
    if explicit is not None:
        return explicit
    return bool(
        _env_string("LAKEBASE_INSTANCE_NAME", "")
        or _env_string("LAKEBASE_DATABASE_NAME", "")
        or _env_string("LAKEBASE_HOST", "")
        or _env_string("PGDATABASE", "")
        or _env_string("PGHOST", "")
    )


def _default_require_user_auth() -> bool:
    explicit = _optional_bool("REQUIRE_USER_AUTH")
    if explicit is not None:
        return explicit
    return bool(_env_string("DATABRICKS_APP_PORT", ""))


def _default_allow_session_namespace_override() -> bool:
    explicit = _optional_bool("ALLOW_SESSION_NAMESPACE_OVERRIDE")
    if explicit is not None:
        return explicit
    return not bool(_env_string("DATABRICKS_APP_PORT", ""))


def _default_refresh_stale_run_minutes() -> int:
    timeout_seconds = _env_int(
        "REFRESH_TIMEOUT_SECONDS", DEFAULT_REFRESH_TIMEOUT_SECONDS, min_value=60
    )
    aligned_default = max(
        DEFAULT_REFRESH_STALE_RUN_MINUTES,
        math.ceil(timeout_seconds / 60) + DEFAULT_REFRESH_STALE_RUN_BUFFER_MINUTES,
    )
    return _env_int("REFRESH_STALE_RUN_MINUTES", aligned_default, min_value=1)


@dataclass(frozen=True)
class Settings:
    app_title: str = field(default_factory=lambda: _env_string("APP_TITLE", "Model Landscape"))
    control_plane_catalog: str = field(
        default_factory=lambda: _env_string("CONTROL_PLANE_CATALOG", "model_observability")
    )
    control_plane_schema: str = field(
        default_factory=lambda: _env_string("CONTROL_PLANE_SCHEMA", "control_plane")
    )
    sql_warehouse_id: str = field(default_factory=lambda: _env_string("SQL_WAREHOUSE_ID", ""))
    refresh_job_id: str = field(default_factory=lambda: _env_string("REFRESH_JOB_ID", ""))
    refresh_job_name: str = field(
        default_factory=lambda: _env_string("REFRESH_JOB_NAME", "model-landscape-refresh")
    )
    bootstrap_refresh_job_id: str = field(
        default_factory=lambda: _env_string("BOOTSTRAP_REFRESH_JOB_ID", "")
    )
    bootstrap_refresh_job_name: str = field(
        default_factory=lambda: _env_string("BOOTSTRAP_REFRESH_JOB_NAME", "")
    )
    lakebase_instance_name: str = field(
        default_factory=lambda: _env_string("LAKEBASE_INSTANCE_NAME", "")
    )
    lakebase_database_name: str = field(
        default_factory=lambda: _env_string("LAKEBASE_DATABASE_NAME", _env_string("PGDATABASE", ""))
    )
    lakebase_host: str = field(
        default_factory=lambda: _env_string("LAKEBASE_HOST", _env_string("PGHOST", ""))
    )
    lakebase_port: int = field(
        default_factory=lambda: _env_int(
            "LAKEBASE_PORT", _env_int("PGPORT", 5432, min_value=1), min_value=1
        )
    )
    lakebase_pguser: str = field(
        default_factory=lambda: _env_string("LAKEBASE_PGUSER", _env_string("PGUSER", ""))
    )
    lakebase_password: str = field(
        default_factory=lambda: _env_string("LAKEBASE_PASSWORD", _env_string("PGPASSWORD", "")),
        repr=False,
    )
    lakebase_sslmode: str = field(
        default_factory=lambda: _env_string("LAKEBASE_SSLMODE", _env_string("PGSSLMODE", "require"))
    )
    lakebase_schema: str = field(
        default_factory=lambda: _env_string("LAKEBASE_SCHEMA", "model_landscape_ui")
    )
    refresh_failure_backoff_minutes: int = field(
        default_factory=lambda: _env_int("REFRESH_FAILURE_BACKOFF_MINUTES", 30, min_value=0)
    )
    refresh_stale_run_minutes: int = field(default_factory=_default_refresh_stale_run_minutes)
    refresh_window_settle_hours: int = field(
        default_factory=lambda: _env_int("REFRESH_WINDOW_SETTLE_HOURS", 24, min_value=0)
    )
    max_bootstraps_per_run: int = field(
        default_factory=lambda: _env_int("MAX_BOOTSTRAPS_PER_RUN", 5, min_value=1)
    )
    max_drift_monitors_per_run: int = field(
        default_factory=lambda: _env_int("MAX_DRIFT_MONITORS_PER_RUN", 20, min_value=1)
    )
    max_performance_monitors_per_run: int = field(
        default_factory=lambda: _env_int("MAX_PERFORMANCE_MONITORS_PER_RUN", 20, min_value=1)
    )
    max_parallel_refresh_workers: int = field(
        default_factory=lambda: _env_int("MAX_PARALLEL_REFRESH_WORKERS", 2, min_value=1)
    )
    refresh_sample_rows_per_day: int = field(
        default_factory=lambda: _env_int("REFRESH_SAMPLE_ROWS_PER_DAY", 50000, min_value=1)
    )
    refresh_max_rows_per_window: int = field(
        default_factory=lambda: _env_int("REFRESH_MAX_ROWS_PER_WINDOW", 250000, min_value=1)
    )
    feature_detail_sample_rows_per_day: int = field(
        default_factory=lambda: _env_int("FEATURE_DETAIL_SAMPLE_ROWS_PER_DAY", 50000, min_value=1)
    )
    feature_detail_max_rows: int = field(
        default_factory=lambda: _env_int("FEATURE_DETAIL_MAX_ROWS", 200000, min_value=1)
    )
    use_lakebase_read_model: bool = field(default_factory=_default_use_lakebase_read_model)
    # In deployed Databricks Apps (DATABRICKS_APP_PORT set), lock the control-plane
    # namespace and Lakebase target to server-side settings by default so browser
    # session state cannot redirect service-principal queries.
    allow_session_namespace_override: bool = field(
        default_factory=_default_allow_session_namespace_override
    )
    # Source-table reads run as the signed-in user (X-Forwarded-Access-Token).
    # When that token is missing, true fails the read; false falls back to the
    # app service principal with a warning. Defaults to true when deployed in
    # Databricks Apps (DATABRICKS_APP_PORT set) and false in local development.
    require_user_auth: bool = field(default_factory=_default_require_user_auth)
    app_port: int = field(
        default_factory=lambda: _env_int("DATABRICKS_APP_PORT", 8080, min_value=1)
    )
    incident_alert_destination_ids: str = field(
        default_factory=lambda: _env_string("INCIDENT_ALERT_DESTINATION_IDS", "")
    )
    incident_alert_emails: str = field(
        default_factory=lambda: _env_string("INCIDENT_ALERT_EMAILS", "")
    )
    incident_alert_min_severity: str = field(
        default_factory=lambda: _env_string("INCIDENT_ALERT_MIN_SEVERITY", "critical")
    )
    incident_alert_schedule: str = field(
        default_factory=lambda: _env_string("INCIDENT_ALERT_SCHEDULE", "0 */15 * * * ?")
    )
    incident_alert_timezone: str = field(
        default_factory=lambda: _env_string("INCIDENT_ALERT_TIMEZONE", "UTC")
    )
    incident_alert_retrigger_seconds: int = field(
        default_factory=lambda: _env_int("INCIDENT_ALERT_RETRIGGER_SECONDS", 3600, min_value=0)
    )
    incident_alert_name: str = field(default_factory=lambda: _env_string("INCIDENT_ALERT_NAME", ""))
    app_url: str = field(default_factory=lambda: _env_string("MODEL_LANDSCAPE_APP_URL", ""))


settings = Settings()
