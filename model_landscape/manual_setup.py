from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

# Core dependencies come from the wheel's own metadata (pyproject.toml).
# Cluster `whl` libraries cannot request wheel extras, so keep this tuple
# aligned with pyproject.toml's `[app]` extra.
REFRESH_JOB_PYPI_DEPENDENCIES: tuple[str, ...] = (
    "dash>=3.0,<5.0",
    "dash-bootstrap-components>=2.0,<3.0",
    "databricks-sdk>=0.81,<1.0",
    "databricks-sql-connector[pyarrow]>=3.7.5,<5.0",
    "gunicorn>=22.0,<24.0",
    "psycopg[binary]>=3.2,<4.0",
)

APP_START_COMMAND: tuple[str, ...] = (
    "gunicorn",
    "--config",
    "python:model_landscape.gunicorn_config",
    "--workers",
    "2",
    "--threads",
    "4",
    "--timeout",
    "120",
    "model_landscape.app:create_wsgi_app()",
)

MANUAL_SOURCE_ITEMS: tuple[str, ...] = (
    "requirements.txt",
    "pyproject.toml",
    "model_landscape",
)


def _yaml_string(value: str) -> str:
    return json.dumps(value)


@dataclass(frozen=True)
class ManualAppSettings:
    app_name: str
    sql_warehouse_id: str
    control_plane_catalog: str
    control_plane_schema: str
    refresh_job_id: str = ""
    refresh_job_name: str = ""
    bootstrap_refresh_job_id: str = ""
    bootstrap_refresh_job_name: str = ""
    lakebase_instance_name: str = ""
    lakebase_database_name: str = ""
    lakebase_pguser: str = ""
    lakebase_schema: str = "model_landscape_ui"
    use_lakebase_read_model: bool | None = None

    def resolved_refresh_job_name(self) -> str:
        if self.refresh_job_id.strip():
            return self.refresh_job_name.strip()
        if self.refresh_job_name.strip():
            return self.refresh_job_name.strip()
        return f"{self.app_name}-refresh"


@dataclass(frozen=True)
class ManualRefreshJobSettings:
    app_name: str
    wheel_workspace_path: str
    sql_warehouse_id: str
    control_plane_catalog: str
    control_plane_schema: str
    spark_version: str = "15.4.x-scala2.12"
    data_security_mode: str = "USER_ISOLATION"
    node_type_id: str = ""
    num_workers: int = 4
    timeout_seconds: int = 14400
    lakebase_instance_name: str = ""
    lakebase_database_name: str = ""
    lakebase_host: str = ""
    lakebase_port: int = 5432
    lakebase_pguser: str = ""
    lakebase_sslmode: str = "require"
    lakebase_schema: str = "model_landscape_ui"
    use_lakebase_read_model: bool = False


def build_manual_app_yaml(settings: ManualAppSettings) -> str:
    refresh_job_name = settings.resolved_refresh_job_name()
    use_lakebase_read_model = (
        bool(settings.use_lakebase_read_model)
        if settings.use_lakebase_read_model is not None
        else bool(
            settings.lakebase_instance_name.strip() or settings.lakebase_database_name.strip()
        )
    )
    lines = [
        "command:",
        *[
            f"  - {_yaml_string(arg)}" if arg.isdigit() or ":" in arg else f"  - {arg}"
            for arg in APP_START_COMMAND
        ],
        "",
        "env:",
        "  - name: MLFLOW_TRACKING_URI",
        f"    value: {_yaml_string('databricks')}",
        "  - name: APP_TITLE",
        f"    value: {_yaml_string('Model Landscape')}",
        "  - name: CONTROL_PLANE_CATALOG",
        f"    value: {_yaml_string(settings.control_plane_catalog)}",
        "  - name: CONTROL_PLANE_SCHEMA",
        f"    value: {_yaml_string(settings.control_plane_schema)}",
        "  - name: SQL_WAREHOUSE_ID",
        f"    value: {_yaml_string(settings.sql_warehouse_id)}",
        "  - name: USE_LAKEBASE_READ_MODEL",
        f"    value: {_yaml_string('true' if use_lakebase_read_model else 'false')}",
        "  - name: LAKEBASE_INSTANCE_NAME",
        f"    value: {_yaml_string(settings.lakebase_instance_name)}",
        "  - name: LAKEBASE_DATABASE_NAME",
        f"    value: {_yaml_string(settings.lakebase_database_name)}",
        "  - name: LAKEBASE_PGUSER",
        f"    value: {_yaml_string(settings.lakebase_pguser)}",
        "  - name: LAKEBASE_SCHEMA",
        f"    value: {_yaml_string(settings.lakebase_schema)}",
        "  - name: REFRESH_JOB_ID",
        f"    value: {_yaml_string(settings.refresh_job_id.strip())}",
        "  - name: REFRESH_JOB_NAME",
        f"    value: {_yaml_string(refresh_job_name)}",
        "  - name: BOOTSTRAP_REFRESH_JOB_ID",
        f"    value: {_yaml_string(settings.bootstrap_refresh_job_id.strip())}",
        "  - name: BOOTSTRAP_REFRESH_JOB_NAME",
        f"    value: {_yaml_string(settings.bootstrap_refresh_job_name.strip())}",
        "  - name: REQUIRE_USER_AUTH",
        f"    value: {_yaml_string('true')}",
    ]
    return "\n".join(lines) + "\n"


def build_manual_refresh_job_payload(settings: ManualRefreshJobSettings) -> dict[str, object]:
    job_parameters = [
        {"name": "warehouse_id", "default": settings.sql_warehouse_id},
        {"name": "control_plane_catalog", "default": settings.control_plane_catalog},
        {"name": "control_plane_schema", "default": settings.control_plane_schema},
        {"name": "scope", "default": "scheduler"},
        {"name": "model_key", "default": ""},
        {
            "name": "use_lakebase_read_model",
            "default": "true" if settings.use_lakebase_read_model else "false",
        },
        {"name": "lakebase_instance_name", "default": settings.lakebase_instance_name},
        {"name": "lakebase_database_name", "default": settings.lakebase_database_name},
        {"name": "lakebase_host", "default": settings.lakebase_host},
        {"name": "lakebase_port", "default": str(settings.lakebase_port)},
        {"name": "lakebase_pguser", "default": settings.lakebase_pguser},
        {"name": "lakebase_sslmode", "default": settings.lakebase_sslmode},
        {"name": "lakebase_schema", "default": settings.lakebase_schema},
    ]

    return {
        "name": f"{settings.app_name}-refresh",
        "max_concurrent_runs": 1,
        "queue": {"enabled": True},
        "job_clusters": [
            {
                "job_cluster_key": "refresh_compute",
                "new_cluster": {
                    "spark_version": settings.spark_version,
                    "data_security_mode": settings.data_security_mode,
                    "node_type_id": settings.node_type_id,
                    "num_workers": settings.num_workers,
                },
            }
        ],
        "parameters": job_parameters,
        "tasks": [
            {
                "task_key": "refresh_control_plane",
                "python_wheel_task": {
                    "package_name": "model_landscape",
                    "entry_point": "model-landscape-refresh",
                    "named_parameters": {
                        "warehouse-id": "{{job.parameters.warehouse_id}}",
                        "catalog": "{{job.parameters.control_plane_catalog}}",
                        "schema": "{{job.parameters.control_plane_schema}}",
                        "scope": "{{job.parameters.scope}}",
                        "model-key": "{{job.parameters.model_key}}",
                        "use-lakebase-read-model": "{{job.parameters.use_lakebase_read_model}}",
                        "lakebase-instance-name": "{{job.parameters.lakebase_instance_name}}",
                        "lakebase-database-name": "{{job.parameters.lakebase_database_name}}",
                        "lakebase-host": "{{job.parameters.lakebase_host}}",
                        "lakebase-port": "{{job.parameters.lakebase_port}}",
                        "lakebase-pguser": "{{job.parameters.lakebase_pguser}}",
                        "lakebase-sslmode": "{{job.parameters.lakebase_sslmode}}",
                        "lakebase-schema": "{{job.parameters.lakebase_schema}}",
                    },
                },
                "job_cluster_key": "refresh_compute",
                "libraries": [
                    {"whl": settings.wheel_workspace_path},
                    *[
                        {"pypi": {"package": dependency}}
                        for dependency in REFRESH_JOB_PYPI_DEPENDENCIES
                    ],
                ],
                # Disable task-level retries so failed monitors are not masked by an
                # immediate retry that skips monitors in failure backoff.
                "max_retries": 0,
                "timeout_seconds": settings.timeout_seconds,
            }
        ],
        "schedule": {
            "quartz_cron_expression": "0 0 * * * ?",
            "timezone_id": "UTC",
            "pause_status": "UNPAUSED",
        },
    }


def _wheel_sort_key(wheel: Path) -> tuple[object, ...]:
    parts = wheel.stem.split("-")
    version_text = parts[1] if len(parts) >= 2 else ""
    try:
        from packaging.version import InvalidVersion, Version

        try:
            return (1, Version(version_text), wheel.name)
        except InvalidVersion:
            return (0, Version("0"), wheel.name)
    except ImportError:
        numeric = tuple(
            (0, int(token)) if token.isdigit() else (1, token)
            for token in re.split(r"([0-9]+)", version_text)
            if token
        )
        return (1 if version_text else 0, numeric, wheel.name)


def find_built_wheel(dist_dir: Path) -> Path | None:
    wheels = sorted(dist_dir.glob("model_landscape-*.whl"), key=_wheel_sort_key)
    return wheels[-1] if wheels else None
