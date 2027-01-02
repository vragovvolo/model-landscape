from __future__ import annotations

import tomllib
from pathlib import Path

import yaml
from packaging.requirements import Requirement

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_refresh_compute_preserves_classic_and_supports_serverless() -> None:
    bundle = yaml.safe_load((REPO_ROOT / "databricks.yml").read_text())
    job = yaml.safe_load((REPO_ROOT / "resources/jobs.yml").read_text())["resources"]["jobs"][
        "refresh_control_plane"
    ]
    classic = bundle["variables"]["refresh_compute"]["default"]
    serverless = bundle["targets"]["warehouse_only"]["variables"]["refresh_compute"]

    assert (
        classic["job_clusters"][0]["new_cluster"]["node_type_id"] == "${var.refresh_node_type_id}"
    )
    assert classic["job_cluster_key"] == "refresh_compute"
    assert classic["environments"] == []
    assert classic["libraries"][0] == {"whl": "./dist/model_landscape-*.whl"}
    assert [library["pypi"]["package"] for library in classic["libraries"][1:]] == _extra("app")
    assert serverless["job_clusters"] == []
    assert serverless["job_cluster_key"] == ""
    assert serverless["libraries"] == []
    environment = serverless["environments"][0]
    assert serverless["environment_key"] == environment["environment_key"]
    assert environment["spec"] == {
        "environment_version": "4",
        "dependencies": ["./dist/model_landscape-*.whl[app]"],
    }
    assert job["tasks"][0]["libraries"] == "${var.refresh_compute.libraries}"
    assert job["tasks"][0]["environment_key"] == "${var.refresh_compute.environment_key}"
    assert job["job_clusters"] == "${var.refresh_compute.job_clusters}"
    assert job["environments"] == "${var.refresh_compute.environments}"
    assert job["performance_target"] == "STANDARD"
    assert bundle["targets"]["warehouse_only"]["variables"]["use_lakebase_read_model"] == "false"


def test_bundle_builds_one_wheel_into_a_clean_dist() -> None:
    build = yaml.safe_load((REPO_ROOT / "databricks.yml").read_text())["artifacts"]["default"][
        "build"
    ]

    assert build.splitlines() == [
        "rm -rf dist",
        "uv build --wheel --out-dir dist",
    ]


def _project() -> dict:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]


def _extra(name: str) -> list[str]:
    return _project()["optional-dependencies"][name]


def _wheel_dependency_names() -> set[str]:
    return {Requirement(dep).name.lower() for dep in _project()["dependencies"]}


def _is_wheel(spec: str) -> bool:
    return spec.split("[", 1)[0].endswith(".whl")


def _bundle_library_specs() -> list[str]:
    bundle = yaml.safe_load((REPO_ROOT / "databricks.yml").read_text())
    tutorial = yaml.safe_load((REPO_ROOT / "resources/tutorial.yml").read_text())
    specs: list[str] = []
    classic = bundle["variables"]["refresh_compute"]["default"]
    for library in classic["libraries"]:
        if "whl" in library:
            specs.append(library["whl"])
        if "pypi" in library:
            specs.append(library["pypi"]["package"])
    for env in bundle["targets"]["warehouse_only"]["variables"]["refresh_compute"]["environments"]:
        specs.extend(env["spec"]["dependencies"])
    for env in tutorial["resources"]["jobs"]["tutorial_mlops"]["environments"]:
        specs.extend(env["spec"]["dependencies"])
    return specs


def test_bundle_installs_only_the_model_landscape_wheel() -> None:
    wheels = [spec for spec in _bundle_library_specs() if _is_wheel(spec)]

    assert wheels
    for wheel in wheels:
        name = Path(wheel).name
        assert name in {"model_landscape-*.whl", "model_landscape-*.whl[app]"}, wheel


def test_tutorial_installs_core_for_training_and_app_extra_for_monitoring() -> None:
    tutorial = yaml.safe_load((REPO_ROOT / "resources/tutorial.yml").read_text())
    envs = {
        env["environment_key"]: env["spec"]["dependencies"]
        for env in tutorial["resources"]["jobs"]["tutorial_mlops"]["environments"]
    }

    assert [spec for spec in envs["tutorial_runtime"] if _is_wheel(spec)] == [
        "../dist/model_landscape-*.whl"
    ]
    assert [spec for spec in envs["monitor_runtime"] if _is_wheel(spec)] == [
        "../dist/model_landscape-*.whl[app]"
    ]


def test_bundle_does_not_repin_wheel_dependencies() -> None:
    """Pins already declared by a wheel must come from its metadata, not the bundle."""
    repinned = {
        Requirement(spec).name.lower() for spec in _bundle_library_specs() if not _is_wheel(spec)
    } & _wheel_dependency_names()

    assert repinned == set()


def test_tutorial_environments_match_refresh_serverless_version() -> None:
    bundle = yaml.safe_load((REPO_ROOT / "databricks.yml").read_text())
    tutorial = yaml.safe_load((REPO_ROOT / "resources/tutorial.yml").read_text())
    expected = bundle["targets"]["warehouse_only"]["variables"]["refresh_compute"]["environments"][
        0
    ]["spec"]["environment_version"]

    for env in tutorial["resources"]["jobs"]["tutorial_mlops"]["environments"]:
        assert "client" not in env["spec"]
        assert env["spec"]["environment_version"] == expected


def test_bundle_app_injects_resources_and_workspace_configuration() -> None:
    app = yaml.safe_load((REPO_ROOT / "resources/app.yml").read_text())["resources"]["apps"][
        "control_plane"
    ]
    resources = {resource["name"]: resource for resource in app["resources"]}
    env = {entry["name"]: entry for entry in app["config"]["env"]}

    assert resources["sql_warehouse"]["sql_warehouse"] == {
        "id": "${var.sql_warehouse_id}",
        "permission": "CAN_USE",
    }
    assert resources["refresh_job"]["job"] == {
        "id": "${resources.jobs.refresh_control_plane.id}",
        "permission": "CAN_MANAGE_RUN",
    }
    assert env["SQL_WAREHOUSE_ID"]["value_from"] == "sql_warehouse"
    assert env["REFRESH_JOB_ID"]["value_from"] == "refresh_job"
    assert env["CONTROL_PLANE_CATALOG"]["value"] == "${var.control_plane_catalog}"
    assert env["CONTROL_PLANE_SCHEMA"]["value"] == "${var.control_plane_schema}"
    assert env["REFRESH_JOB_NAME"]["value"] == "${resources.jobs.refresh_control_plane.name}"
    assert env["USE_LAKEBASE_READ_MODEL"]["value"] == "${var.use_lakebase_read_model}"
    assert "LAKEBASE_INSTANCE_NAME" not in env
    assert "LAKEBASE_DATABASE_NAME" not in env
    assert "LAKEBASE_PGUSER" not in env
    assert env["LAKEBASE_SCHEMA"]["value"] == "${var.lakebase_schema}"
    assert all(entry.get("value") or entry.get("value_from") for entry in env.values())
    assert "PYTHONPATH" not in env
    assert "--bind" not in app["config"]["command"]
    assert app["config"]["command"] == [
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
    assert (REPO_ROOT / "resources" / app["source_code_path"]).resolve() == REPO_ROOT


def test_app_yaml_resource_references_match_bundle_bindings() -> None:
    template = yaml.safe_load((REPO_ROOT / "app.yaml").read_text())
    app = yaml.safe_load((REPO_ROOT / "resources/app.yml").read_text())["resources"]["apps"][
        "control_plane"
    ]
    bindings = {entry["name"] for entry in app["resources"]}
    env = {entry["name"]: entry for entry in template["env"]}

    assert env["SQL_WAREHOUSE_ID"]["valueFrom"] == "sql_warehouse"
    assert env["REFRESH_JOB_ID"]["valueFrom"] == "refresh_job"
    assert {
        "USE_LAKEBASE_READ_MODEL",
        "LAKEBASE_INSTANCE_NAME",
        "LAKEBASE_DATABASE_NAME",
        "LAKEBASE_PGUSER",
        "LAKEBASE_SCHEMA",
    }.issubset(env.keys())
    assert all(entry["valueFrom"] in bindings for entry in template["env"] if "valueFrom" in entry)
    assert "PYTHONPATH" not in env
    assert template["command"] == app["config"]["command"]


def test_bundle_requires_explicit_control_plane_namespace_vars() -> None:
    text = (REPO_ROOT / "databricks.yml").read_text()

    assert "control_plane_catalog:" in text
    assert "control_plane_schema:" in text
    assert "description: Existing control-plane catalog for this workspace" in text
    assert "description: Existing control-plane schema for this workspace" in text
    assert "control_plane_catalog:\n    default:" not in text
    assert "control_plane_schema:\n    default:" not in text


def test_wrapper_scripts_avoid_serverless_fragile_path_patterns() -> None:
    for relative_path in (
        "notebooks/model_landscape_refresh.py",
        "notebooks/model_landscape_setup.py",
        "model_landscape/workflows/refresh_job.py",
        "model_landscape/workflows/setup_control_plane.py",
    ):
        text = (REPO_ROOT / relative_path).read_text()
        assert "Path(__file__).resolve()" not in text
        assert "raise SystemExit" not in text


def test_bundle_declares_spark_refresh_job_variables() -> None:
    text = (REPO_ROOT / "databricks.yml").read_text()

    assert "refresh_spark_version:" in text
    assert "refresh_data_security_mode:" in text
    assert "refresh_node_type_id:" in text
    assert "refresh_num_workers:" in text
    assert "refresh_timeout_seconds:" in text
    assert "warehouse_only" in text
    assert "default: true" in text


def test_project_dev_dependencies_include_local_spark_support() -> None:
    dev = [Requirement(dep) for dep in _extra("dev")]
    own = next(req for req in dev if req.name == "model-landscape")
    assert {"app", "spark"} <= own.extras

    spark = next(Requirement(dep) for dep in _extra("spark") if Requirement(dep).name == "pyspark")
    assert "3.5" in spark.specifier  # Classic DBR 15.4.
    assert "4.0" in spark.specifier  # Serverless Spark Connect.


def test_project_runtime_dependencies_do_not_cap_managed_runtime_libraries() -> None:
    payload = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    dependencies = set(payload["project"]["dependencies"])

    assert "mlflow-skinny>=2.20" in dependencies
    assert "numpy>=1.26" in dependencies
    assert "pandas>=2.2" in dependencies
    assert "plotly>=5.24" in dependencies
    assert "scikit-learn>=1.5" in dependencies
    assert "mlflow-skinny>=2.20,<3.0" not in dependencies


def test_refresh_schedule_defaults_to_paused_and_prod_enables_it() -> None:
    bundle = yaml.safe_load((REPO_ROOT / "databricks.yml").read_text())
    job = yaml.safe_load((REPO_ROOT / "resources/jobs.yml").read_text())["resources"]["jobs"][
        "refresh_control_plane"
    ]
    assert job["schedule"]["pause_status"] == "${var.refresh_schedule_pause_status}"
    assert bundle["variables"]["refresh_schedule_pause_status"]["default"] == "PAUSED"
    assert bundle["targets"]["prod"]["variables"]["refresh_schedule_pause_status"] == "UNPAUSED"


def test_app_declares_user_authorization_for_source_reads() -> None:
    app = yaml.safe_load((REPO_ROOT / "resources/app.yml").read_text())["resources"]["apps"][
        "control_plane"
    ]
    template = yaml.safe_load((REPO_ROOT / "app.yaml").read_text())
    bundle_env = {entry["name"]: entry for entry in app["config"]["env"]}
    template_env = {entry["name"]: entry for entry in template["env"]}

    # Source-table reads run as the signed-in user through the `sql` scope.
    assert app["user_api_scopes"] == ["sql"]
    # A deployed app must not silently fall back to the service principal.
    assert bundle_env["REQUIRE_USER_AUTH"]["value"] == "true"
    assert template_env["REQUIRE_USER_AUTH"]["value"] == "true"


def test_manual_setup_dependencies_and_security_env_stay_in_sync() -> None:
    from model_landscape.manual_setup import (
        REFRESH_JOB_PYPI_DEPENDENCIES,
        ManualAppSettings,
        build_manual_app_yaml,
    )

    assert list(REFRESH_JOB_PYPI_DEPENDENCIES) == _extra("app")
    assert any(Requirement(spec).name.lower() == "gunicorn" for spec in _extra("app"))
    requirements_lines = [
        line.strip()
        for line in (REPO_ROOT / "requirements.txt").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert any(line.lower().startswith("gunicorn==") for line in requirements_lines)
    repinned = {
        Requirement(spec).name.lower() for spec in REFRESH_JOB_PYPI_DEPENDENCIES
    } & _wheel_dependency_names()
    assert repinned == set()

    rendered = yaml.safe_load(
        build_manual_app_yaml(
            ManualAppSettings(
                app_name="model-landscape",
                sql_warehouse_id="wh-1",
                control_plane_catalog="cp_cat",
                control_plane_schema="cp_schema",
            )
        )
    )
    template = yaml.safe_load((REPO_ROOT / "app.yaml").read_text())
    env = {entry["name"]: entry["value"] for entry in rendered["env"]}
    assert rendered["command"] == template["command"]
    assert env["MLFLOW_TRACKING_URI"] == "databricks"
    assert env["REQUIRE_USER_AUTH"] == "true"


def test_scheduled_refresh_job_disables_task_retries_so_backoff_cannot_mask_failures() -> None:
    job = yaml.safe_load((REPO_ROOT / "resources/jobs.yml").read_text())["resources"]["jobs"][
        "refresh_control_plane"
    ]
    task = job["tasks"][0]

    assert task["max_retries"] == 0
    assert "min_retry_interval_millis" not in task


def _resolve_bundle_template(
    raw_value: str,
    *,
    variables: dict[str, object],
    job_name: str,
) -> str:
    resolved = str(raw_value).replace("${resources.jobs.refresh_control_plane.name}", job_name)
    for var_name, var_value in variables.items():
        if isinstance(var_value, (str, int, float)):
            resolved = resolved.replace(f"${{var.{var_name}}}", str(var_value))
    return resolved


def _resolved_bundle_app_and_job_env(
    target_name: str, *, variable_overrides: dict[str, str] | None = None
) -> tuple[dict[str, str], dict[str, str]]:
    bundle = yaml.safe_load((REPO_ROOT / "databricks.yml").read_text())
    app = yaml.safe_load((REPO_ROOT / "resources/app.yml").read_text())["resources"]["apps"][
        "control_plane"
    ]
    job = yaml.safe_load((REPO_ROOT / "resources/jobs.yml").read_text())["resources"]["jobs"][
        "refresh_control_plane"
    ]

    variables: dict[str, object] = {
        name: spec.get("default", "") for name, spec in bundle["variables"].items()
    }
    variables.update(
        {
            "app_name": "model-landscape-test",
            "sql_warehouse_id": "wh-123",
            "control_plane_catalog": "cp_catalog",
            "control_plane_schema": "cp_schema",
        }
    )
    target_cfg = bundle["targets"][target_name]
    target_vars = target_cfg.get("variables") or {}
    variables.update(target_vars)
    if variable_overrides:
        variables.update(variable_overrides)

    target_env_override = (
        (target_cfg.get("resources") or {})
        .get("apps", {})
        .get("control_plane", {})
        .get("config", {})
        .get("env")
    )
    # Databricks Asset Bundles appends target-level resource list entries to the base list.
    effective_env_entries = list(app["config"]["env"]) + list(target_env_override or [])
    env_names = [entry["name"] for entry in effective_env_entries]
    assert len(env_names) == len(set(env_names)), (
        f"Duplicate env entries for {target_name}: {env_names}"
    )

    job_name = _resolve_bundle_template(job["name"], variables=variables, job_name="")
    app_env: dict[str, str] = {}
    for entry in effective_env_entries:
        if "value" in entry:
            app_env[entry["name"]] = _resolve_bundle_template(
                entry["value"], variables=variables, job_name=job_name
            )
        elif entry.get("value_from") == "sql_warehouse":
            app_env[entry["name"]] = str(variables["sql_warehouse_id"])
        elif entry.get("value_from") == "refresh_job":
            app_env[entry["name"]] = "987"

    job_params = {
        entry["name"]: _resolve_bundle_template(
            entry["default"], variables=variables, job_name=job_name
        )
        for entry in job["parameters"]
    }
    return app_env, job_params


def test_bundle_targets_propagate_lakebase_settings_under_deployed_session_lock(
    monkeypatch,
) -> None:
    from model_landscape import callbacks as callbacks_module
    from model_landscape.config import Settings
    from model_landscape.services import refresh_jobs

    for env_key in (
        "USE_LAKEBASE_READ_MODEL",
        "LAKEBASE_INSTANCE_NAME",
        "LAKEBASE_DATABASE_NAME",
        "LAKEBASE_HOST",
        "LAKEBASE_PGUSER",
        "LAKEBASE_SCHEMA",
        "PGDATABASE",
        "PGHOST",
        "PGUSER",
        "ALLOW_SESSION_NAMESPACE_OVERRIDE",
    ):
        monkeypatch.delenv(env_key, raising=False)

    # Classic targets (dev, prod) propagate Lakebase settings cleanly into Settings and locked
    # sessions without emitting any empty env values to Databricks Apps.
    for target_name in ("dev", "prod"):
        for env_key in (
            "USE_LAKEBASE_READ_MODEL",
            "LAKEBASE_INSTANCE_NAME",
            "LAKEBASE_DATABASE_NAME",
            "LAKEBASE_PGUSER",
            "LAKEBASE_SCHEMA",
        ):
            monkeypatch.delenv(env_key, raising=False)
        app_env, job_params = _resolved_bundle_app_and_job_env(
            target_name,
            variable_overrides={
                "lakebase_instance_name": "lb-inst",
                "lakebase_database_name": "lb-db",
                "lakebase_pguser": "lb-user",
            },
        )
        assert all(value != "" for value in app_env.values())
        assert "LAKEBASE_PGUSER" not in app_env
        assert job_params["use_lakebase_read_model"] == "true"
        assert job_params["lakebase_instance_name"] == "lb-inst"
        assert job_params["lakebase_database_name"] == "lb-db"
        assert job_params["lakebase_pguser"] == "lb-user"

        for key, value in app_env.items():
            monkeypatch.setenv(key, value)
        monkeypatch.setenv("DATABRICKS_APP_PORT", "8000")

        effective = Settings()
        assert effective.allow_session_namespace_override is False
        assert (
            effective.use_lakebase_read_model,
            effective.lakebase_instance_name,
            effective.lakebase_database_name,
            effective.lakebase_schema,
        ) == (True, "lb-inst", "lb-db", "model_landscape_ui")

        monkeypatch.setattr(callbacks_module, "settings", effective)
        monkeypatch.setattr(refresh_jobs, "settings", effective)
        session = callbacks_module._session_config({})
        assert session["lakebase_instance_name"] == "lb-inst"
        assert session["lakebase_database_name"] == "lb-db"
        assert session["lakebase_schema"] == "model_landscape_ui"

        named_params = refresh_jobs.build_refresh_job_named_params(
            model_key="fraud_v1",
            control_plane_catalog=session["control_plane_catalog"],
            control_plane_schema=session["control_plane_schema"],
            lakebase_instance_name=session["lakebase_instance_name"],
            lakebase_database_name=session["lakebase_database_name"],
            lakebase_schema=session["lakebase_schema"],
        )
        assert named_params["use_lakebase_read_model"] == "true"
        assert named_params["lakebase_instance_name"] == "lb-inst"
        assert named_params["lakebase_database_name"] == "lb-db"

    # warehouse_only omits empty Lakebase env entries (avoiding Databricks Apps HTTP 400
    # validation failures) and disables Lakebase in both Settings and refresh job parameters.
    for env_key in (
        "USE_LAKEBASE_READ_MODEL",
        "LAKEBASE_INSTANCE_NAME",
        "LAKEBASE_DATABASE_NAME",
        "LAKEBASE_PGUSER",
        "LAKEBASE_SCHEMA",
    ):
        monkeypatch.delenv(env_key, raising=False)
    wh_app_env, wh_job_params = _resolved_bundle_app_and_job_env("warehouse_only")
    assert all(value != "" for value in wh_app_env.values())
    assert "LAKEBASE_INSTANCE_NAME" not in wh_app_env
    assert "LAKEBASE_DATABASE_NAME" not in wh_app_env
    assert "LAKEBASE_PGUSER" not in wh_app_env
    assert wh_app_env["USE_LAKEBASE_READ_MODEL"] == "false"
    assert wh_app_env["REQUIRE_USER_AUTH"] == "true"
    assert wh_job_params["use_lakebase_read_model"] == "false"
    for key, value in wh_app_env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("DATABRICKS_APP_PORT", "8000")

    wh_settings = Settings()
    assert wh_settings.allow_session_namespace_override is False
    assert (
        wh_settings.use_lakebase_read_model,
        wh_settings.lakebase_instance_name,
        wh_settings.lakebase_database_name,
        wh_settings.lakebase_pguser,
    ) == (False, "", "", "")

    monkeypatch.setattr(callbacks_module, "settings", wh_settings)
    monkeypatch.setattr(refresh_jobs, "settings", wh_settings)
    wh_session = callbacks_module._session_config({})
    wh_named_params = refresh_jobs.build_refresh_job_named_params(
        model_key="fraud_v1",
        control_plane_catalog=wh_session["control_plane_catalog"],
        control_plane_schema=wh_session["control_plane_schema"],
        lakebase_instance_name=wh_session["lakebase_instance_name"],
        lakebase_database_name=wh_session["lakebase_database_name"],
        lakebase_schema=wh_session["lakebase_schema"],
    )
    assert wh_named_params["use_lakebase_read_model"] == "false"
    assert not any(key.startswith("lakebase_") for key in wh_named_params)
