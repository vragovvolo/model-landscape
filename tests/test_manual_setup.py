from __future__ import annotations

import importlib.util
import subprocess
import sys
import tomllib
from pathlib import Path

import yaml
from packaging.requirements import Requirement

from model_landscape.manual_setup import (
    REFRESH_JOB_PYPI_DEPENDENCIES,
    ManualAppSettings,
    ManualRefreshJobSettings,
    build_manual_app_yaml,
    build_manual_refresh_job_payload,
    find_built_wheel,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pyproject() -> dict:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]


def test_build_manual_app_yaml_uses_literal_warehouse_id() -> None:
    text = build_manual_app_yaml(
        ManualAppSettings(
            app_name="ml-drift-monitor",
            sql_warehouse_id="wh-123",
            control_plane_catalog="demo_catalog",
            control_plane_schema="monitoring_schema",
            bootstrap_refresh_job_name="ml-drift-monitor-bootstrap-refresh",
        )
    )
    parsed = yaml.safe_load(text)
    env = {entry["name"]: entry["value"] for entry in parsed["env"]}

    assert parsed["command"] == [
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
    ]
    assert "--bind" not in parsed["command"]
    assert all(isinstance(token, str) for token in parsed["command"])
    assert 'value: "wh-123"' in text
    assert "valueFrom: sql_warehouse" not in text
    assert "PYTHONPATH" not in text
    assert 'value: "ml-drift-monitor-refresh"' in text
    assert 'value: "ml-drift-monitor-bootstrap-refresh"' in text
    assert env["MLFLOW_TRACKING_URI"] == "databricks"
    assert env["USE_LAKEBASE_READ_MODEL"] == "false"
    assert env["LAKEBASE_PGUSER"] == ""
    assert env["REQUIRE_USER_AUTH"] == "true"


def test_build_manual_app_yaml_propagates_lakebase_settings() -> None:
    enabled = yaml.safe_load(
        build_manual_app_yaml(
            ManualAppSettings(
                app_name="ml-drift-monitor",
                sql_warehouse_id="wh-123",
                control_plane_catalog="demo_catalog",
                control_plane_schema="monitoring_schema",
                lakebase_instance_name="lb-inst",
                lakebase_database_name="lb-db",
                lakebase_pguser="lb-user",
                lakebase_schema="custom_ui",
            )
        )
    )
    enabled_env = {entry["name"]: entry["value"] for entry in enabled["env"]}
    assert enabled_env["USE_LAKEBASE_READ_MODEL"] == "true"
    assert enabled_env["LAKEBASE_INSTANCE_NAME"] == "lb-inst"
    assert enabled_env["LAKEBASE_DATABASE_NAME"] == "lb-db"
    assert enabled_env["LAKEBASE_PGUSER"] == "lb-user"
    assert enabled_env["LAKEBASE_SCHEMA"] == "custom_ui"

    explicitly_disabled = yaml.safe_load(
        build_manual_app_yaml(
            ManualAppSettings(
                app_name="ml-drift-monitor",
                sql_warehouse_id="wh-123",
                control_plane_catalog="demo_catalog",
                control_plane_schema="monitoring_schema",
                lakebase_instance_name="lb-inst",
                lakebase_database_name="lb-db",
                use_lakebase_read_model=False,
            )
        )
    )
    disabled_env = {entry["name"]: entry["value"] for entry in explicitly_disabled["env"]}
    assert disabled_env["USE_LAKEBASE_READ_MODEL"] == "false"


def test_build_manual_refresh_job_payload_uses_workspace_wheel_path() -> None:
    payload = build_manual_refresh_job_payload(
        ManualRefreshJobSettings(
            app_name="ml-drift-monitor",
            wheel_workspace_path="/Workspace/Users/test/model-landscape-manual/dist/model_landscape-0.2.0-py3-none-any.whl",
            sql_warehouse_id="wh-123",
            control_plane_catalog="demo_catalog",
            control_plane_schema="monitoring_schema",
            node_type_id="m5d.large",
            use_lakebase_read_model=True,
            lakebase_instance_name="lakebase-instance",
            lakebase_database_name="lakebase-db",
            lakebase_pguser="lakebase-user",
        )
    )

    assert payload["name"] == "ml-drift-monitor-refresh"
    task = payload["tasks"][0]
    assert task["python_wheel_task"]["package_name"] == "model_landscape"
    assert task["python_wheel_task"]["entry_point"] == "model-landscape-refresh"
    assert payload["parameters"][3] == {"name": "scope", "default": "scheduler"}
    assert task["python_wheel_task"]["named_parameters"]["scope"] == "{{job.parameters.scope}}"
    assert (
        task["python_wheel_task"]["named_parameters"]["model-key"] == "{{job.parameters.model_key}}"
    )
    assert payload["schedule"]["quartz_cron_expression"] == "0 0 * * * ?"
    assert payload["schedule"]["pause_status"] == "UNPAUSED"
    assert payload["job_clusters"][0]["new_cluster"]["node_type_id"] == "m5d.large"
    assert payload["job_clusters"][0]["new_cluster"]["data_security_mode"] == "USER_ISOLATION"
    assert payload["job_clusters"][0]["new_cluster"]["num_workers"] == 4
    assert task["job_cluster_key"] == "refresh_compute"
    assert task["libraries"][0]["whl"].endswith(".whl")
    assert task["max_retries"] == 0
    assert "min_retry_interval_millis" not in task
    assert task["timeout_seconds"] == 14400
    packages = [library["pypi"]["package"] for library in task["libraries"][1:]]
    project = _pyproject()
    assert packages == project["optional-dependencies"]["app"]
    assert list(REFRESH_JOB_PYPI_DEPENDENCIES) == project["optional-dependencies"]["app"]
    core_names = {Requirement(dep).name.lower() for dep in project["dependencies"]}
    assert {Requirement(pkg).name.lower() for pkg in packages}.isdisjoint(core_names)
    assert (
        task["python_wheel_task"]["named_parameters"]["use-lakebase-read-model"]
        == "{{job.parameters.use_lakebase_read_model}}"
    )


def test_find_built_wheel_sorts_by_parsed_version(tmp_path: Path) -> None:
    for name in (
        "model_landscape-0.9.0-py3-none-any.whl",
        "model_landscape-0.10.0-py3-none-any.whl",
        "model_landscape-0.10.0rc1-py3-none-any.whl",
        "model_landscape-0.2.0-py3-none-any.whl",
    ):
        (tmp_path / name).write_bytes(b"wheel")

    selected = find_built_wheel(tmp_path)

    assert selected is not None
    assert selected.name == "model_landscape-0.10.0-py3-none-any.whl"


def test_prepare_existing_app_source_cleans_stale_wheels_and_excludes_pycache(
    tmp_path: Path, monkeypatch
) -> None:
    script_path = REPO_ROOT / "notebooks" / "prepare_existing_app_source.py"
    spec = importlib.util.spec_from_file_location("prepare_existing_app_source", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    fake_repo = tmp_path / "repo"
    (fake_repo / "requirements.txt").parent.mkdir(parents=True, exist_ok=True)
    (fake_repo / "requirements.txt").write_text("dash\n")
    (fake_repo / "pyproject.toml").write_text("[project]\nname = 'model-landscape'\n")
    pkg_dir = fake_repo / "model_landscape"
    (pkg_dir / "__pycache__").mkdir(parents=True)
    (pkg_dir / "app.py").write_text("app = None\n")
    (pkg_dir / "stale.pyc").write_bytes(b"pyc")
    (pkg_dir / "__pycache__" / "app.cpython-312.pyc").write_bytes(b"pyc")
    dist_dir = fake_repo / "dist"
    dist_dir.mkdir()
    (dist_dir / "model_landscape-0.9.0-py3-none-any.whl").write_bytes(b"old")
    (dist_dir / "model_landscape-0.10.0-py3-none-any.whl").write_bytes(b"new")

    output_dir = tmp_path / "output"
    (output_dir / "dist").mkdir(parents=True)
    (output_dir / "dist" / "model_landscape-0.1.0-py3-none-any.whl").write_bytes(b"stale")
    (output_dir / "model_landscape" / "__pycache__").mkdir(parents=True)
    (output_dir / "model_landscape" / "__pycache__" / "old.pyc").write_bytes(b"stale")

    monkeypatch.setattr(module, "REPO_ROOT", fake_repo)
    module._copy_source_items(output_dir)
    copied_wheel = module._copy_built_wheel(output_dir)

    assert copied_wheel is not None
    assert copied_wheel.name == "model_landscape-0.10.0-py3-none-any.whl"
    assert [p.name for p in (output_dir / "dist").glob("*.whl")] == [
        "model_landscape-0.10.0-py3-none-any.whl"
    ]
    assert (output_dir / "model_landscape" / "app.py").exists()
    assert not list((output_dir / "model_landscape").rglob("__pycache__"))
    assert not list((output_dir / "model_landscape").rglob("*.pyc"))


def test_prepare_existing_app_source_script_writes_manual_app_yaml(tmp_path: Path) -> None:
    output_dir = tmp_path / "manual-source"
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "notebooks" / "prepare_existing_app_source.py"),
            "--app-name",
            "ml-drift-monitor",
            "--sql-warehouse-id",
            "wh-123",
            "--control-plane-catalog",
            "demo_catalog",
            "--control-plane-schema",
            "monitoring_schema",
            "--output-dir",
            str(output_dir),
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    text = (output_dir / "app.yaml").read_text()
    parsed = yaml.safe_load(text)
    assert parsed["command"] == [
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
    ]
    assert all(isinstance(token, str) for token in parsed["command"])
    assert 'value: "wh-123"' in text
    assert 'value: "databricks"' in text
    assert 'value: "true"' in text
    assert "valueFrom: sql_warehouse" not in text
    assert (output_dir / "model_landscape" / "app.py").exists()
    assert not list((output_dir / "model_landscape").rglob("__pycache__"))
    assert not list((output_dir / "model_landscape").rglob("*.pyc"))
    assert (output_dir / "requirements.txt").exists()
    assert "Prepared existing-app source tree" in result.stdout


def test_prepare_existing_app_source_propagates_lakebase_flags_to_app_and_job(
    tmp_path: Path,
) -> None:
    import json

    script_path = REPO_ROOT / "notebooks" / "prepare_existing_app_source.py"
    spec = importlib.util.spec_from_file_location("prepare_existing_app_source_lb", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    enabled_dir = tmp_path / "enabled"
    enabled_dir.mkdir()
    enabled_args = type(
        "Args",
        (),
        {
            "app_name": "ml-drift-monitor",
            "sql_warehouse_id": "wh-123",
            "control_plane_catalog": "demo_catalog",
            "control_plane_schema": "monitoring_schema",
            "refresh_job_id": "42",
            "refresh_job_name": "",
            "bootstrap_refresh_job_id": "",
            "bootstrap_refresh_job_name": "",
            "workspace_source_path": "/Workspace/Users/test/manual",
            "lakebase_instance_name": "lb-inst",
            "lakebase_database_name": "lb-db",
            "lakebase_pguser": "lb-user",
            "lakebase_schema": "custom_ui",
            "use_lakebase_read_model": True,
        },
    )()
    module._write_manual_app_yaml(enabled_dir, enabled_args)
    job_path = module._write_refresh_job_payload(
        enabled_dir, enabled_args, "model_landscape-0.2.0-py3-none-any.whl"
    )

    app_env = {
        entry["name"]: entry["value"]
        for entry in yaml.safe_load((enabled_dir / "app.yaml").read_text())["env"]
    }
    job_params = {
        entry["name"]: entry["default"] for entry in json.loads(job_path.read_text())["parameters"]
    }
    assert app_env["USE_LAKEBASE_READ_MODEL"] == "true"
    assert job_params["use_lakebase_read_model"] == "true"
    assert app_env["LAKEBASE_INSTANCE_NAME"] == job_params["lakebase_instance_name"] == "lb-inst"
    assert app_env["LAKEBASE_DATABASE_NAME"] == job_params["lakebase_database_name"] == "lb-db"
    assert app_env["LAKEBASE_PGUSER"] == job_params["lakebase_pguser"] == "lb-user"
    assert app_env["LAKEBASE_SCHEMA"] == job_params["lakebase_schema"] == "custom_ui"

    disabled_dir = tmp_path / "disabled"
    disabled_dir.mkdir()
    disabled_args = type(
        "Args",
        (),
        {
            "app_name": "ml-drift-monitor",
            "sql_warehouse_id": "wh-123",
            "control_plane_catalog": "demo_catalog",
            "control_plane_schema": "monitoring_schema",
            "refresh_job_id": "42",
            "refresh_job_name": "",
            "bootstrap_refresh_job_id": "",
            "bootstrap_refresh_job_name": "",
            "workspace_source_path": "/Workspace/Users/test/manual",
            "lakebase_instance_name": "lb-inst",
            "lakebase_database_name": "lb-db",
            "lakebase_pguser": "lb-user",
            "lakebase_schema": "custom_ui",
            "use_lakebase_read_model": False,
        },
    )()
    module._write_manual_app_yaml(disabled_dir, disabled_args)
    disabled_job_path = module._write_refresh_job_payload(
        disabled_dir, disabled_args, "model_landscape-0.2.0-py3-none-any.whl"
    )
    disabled_app_env = {
        entry["name"]: entry["value"]
        for entry in yaml.safe_load((disabled_dir / "app.yaml").read_text())["env"]
    }
    disabled_job_params = {
        entry["name"]: entry["default"]
        for entry in json.loads(disabled_job_path.read_text())["parameters"]
    }
    assert disabled_app_env["USE_LAKEBASE_READ_MODEL"] == "false"
    assert disabled_job_params["use_lakebase_read_model"] == "false"
    assert disabled_app_env["LAKEBASE_PGUSER"] == "lb-user"
