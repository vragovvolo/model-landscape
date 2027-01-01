from __future__ import annotations

import importlib
import logging

import pytest

import model_landscape.config as config_module


def _reload_config():
    return importlib.reload(config_module)


def test_settings_invalid_integer_env_falls_back_without_import_error(monkeypatch, caplog) -> None:
    monkeypatch.setenv("DATABRICKS_APP_PORT", "not-a-number")
    caplog.set_level(logging.WARNING, logger="model_landscape.config")

    module = _reload_config()

    assert module.settings.app_port == 8080
    assert "DATABRICKS_APP_PORT='not-a-number' is not a valid integer" in caplog.text
    monkeypatch.delenv("DATABRICKS_APP_PORT", raising=False)
    _reload_config()


def test_settings_below_minimum_env_falls_back_without_import_error(monkeypatch, caplog) -> None:
    monkeypatch.setenv("REFRESH_STALE_RUN_MINUTES", "0")
    caplog.set_level(logging.WARNING, logger="model_landscape.config")

    module = _reload_config()

    assert module.settings.refresh_stale_run_minutes == 255
    assert "REFRESH_STALE_RUN_MINUTES='0' is below minimum 1" in caplog.text
    monkeypatch.delenv("REFRESH_STALE_RUN_MINUTES", raising=False)
    _reload_config()


@pytest.mark.parametrize("value", [None, "", "   "])
def test_blank_string_settings_use_defaults(monkeypatch, value) -> None:
    names = {
        "CONTROL_PLANE_CATALOG": "control_plane_catalog",
        "CONTROL_PLANE_SCHEMA": "control_plane_schema",
        "APP_TITLE": "app_title",
        "REFRESH_JOB_NAME": "refresh_job_name",
        "LAKEBASE_SCHEMA": "lakebase_schema",
    }
    defaults = [
        "model_observability",
        "control_plane",
        "Model Landscape",
        "model-landscape-refresh",
        "model_landscape_ui",
    ]
    try:
        with monkeypatch.context() as patch:
            for name in names:
                if value is None:
                    patch.delenv(name, raising=False)
                else:
                    patch.setenv(name, value)
            settings = _reload_config().settings
            assert [getattr(settings, field) for field in names.values()] == defaults
    finally:
        _reload_config()


def test_blank_lakebase_setting_uses_postgres_fallback(monkeypatch) -> None:
    try:
        with monkeypatch.context() as patch:
            patch.setenv("LAKEBASE_DATABASE_NAME", "")
            patch.setenv("PGDATABASE", "existing_database")
            patch.setenv("CONTROL_PLANE_CATALOG", "customer_catalog")
            patch.setenv("CONTROL_PLANE_SCHEMA", "customer_schema")
            settings = _reload_config().settings
            assert settings.lakebase_database_name == "existing_database"
            assert settings.control_plane_catalog == "customer_catalog"
            assert settings.control_plane_schema == "customer_schema"
    finally:
        _reload_config()


def test_settings_instantiation_reads_current_env_without_reload(monkeypatch) -> None:
    monkeypatch.setenv("CONTROL_PLANE_CATALOG", "  trimmed_catalog  ")
    monkeypatch.setenv("CONTROL_PLANE_SCHEMA", "  trimmed_schema  ")
    monkeypatch.setenv("APP_TITLE", "  Custom Title  ")

    current = config_module.Settings()

    assert current.control_plane_catalog == "trimmed_catalog"
    assert current.control_plane_schema == "trimmed_schema"
    assert current.app_title == "Custom Title"


@pytest.mark.parametrize("blank_value", ["", "   "])
def test_blank_incident_alert_env_values_preserve_non_empty_defaults(
    monkeypatch, blank_value: str
) -> None:
    monkeypatch.setenv("INCIDENT_ALERT_MIN_SEVERITY", blank_value)
    monkeypatch.setenv("INCIDENT_ALERT_SCHEDULE", blank_value)
    monkeypatch.setenv("INCIDENT_ALERT_TIMEZONE", blank_value)
    monkeypatch.setenv("INCIDENT_ALERT_DESTINATION_IDS", blank_value)
    monkeypatch.setenv("INCIDENT_ALERT_EMAILS", blank_value)
    monkeypatch.setenv("INCIDENT_ALERT_NAME", blank_value)
    monkeypatch.setenv("MODEL_LANDSCAPE_APP_URL", blank_value)

    current = config_module.Settings()

    assert current.incident_alert_min_severity == "critical"
    assert current.incident_alert_schedule == "0 */15 * * * ?"
    assert current.incident_alert_timezone == "UTC"
    assert current.incident_alert_destination_ids == ""
    assert current.incident_alert_emails == ""
    assert current.incident_alert_name == ""
    assert current.app_url == ""


def test_require_user_auth_and_namespace_override_defaults_depend_on_app_port(
    monkeypatch,
) -> None:
    monkeypatch.delenv("REQUIRE_USER_AUTH", raising=False)
    monkeypatch.delenv("ALLOW_SESSION_NAMESPACE_OVERRIDE", raising=False)
    monkeypatch.delenv("DATABRICKS_APP_PORT", raising=False)

    local = config_module.Settings()
    assert local.require_user_auth is False
    assert local.allow_session_namespace_override is True

    monkeypatch.setenv("DATABRICKS_APP_PORT", "8000")
    deployed = config_module.Settings()
    assert deployed.require_user_auth is True
    assert deployed.allow_session_namespace_override is False

    monkeypatch.setenv("REQUIRE_USER_AUTH", "false")
    monkeypatch.setenv("ALLOW_SESSION_NAMESPACE_OVERRIDE", "true")
    overridden = config_module.Settings()
    assert overridden.require_user_auth is False
    assert overridden.allow_session_namespace_override is True


def test_lakebase_password_is_excluded_from_settings_repr(monkeypatch) -> None:
    monkeypatch.setenv("LAKEBASE_PASSWORD", "super-secret-pg-password")

    current = config_module.Settings()

    assert current.lakebase_password == "super-secret-pg-password"
    assert "super-secret-pg-password" not in repr(current)


@pytest.mark.parametrize("bad_bool", ["ture", "enabled", "y", "maybe"])
def test_invalid_require_user_auth_value_fails_closed_when_app_port_set(
    monkeypatch, caplog, bad_bool: str
) -> None:
    monkeypatch.setenv("DATABRICKS_APP_PORT", "8000")
    monkeypatch.setenv("REQUIRE_USER_AUTH", bad_bool)
    monkeypatch.setenv("ALLOW_SESSION_NAMESPACE_OVERRIDE", bad_bool)

    with caplog.at_level("WARNING"):
        current = config_module.Settings()

    assert current.require_user_auth is True
    assert current.allow_session_namespace_override is False
    assert "not a valid boolean" in caplog.text


def test_refresh_stale_run_minutes_aligns_with_refresh_timeout(monkeypatch) -> None:
    monkeypatch.delenv("REFRESH_STALE_RUN_MINUTES", raising=False)
    monkeypatch.delenv("REFRESH_TIMEOUT_SECONDS", raising=False)

    default_settings = config_module.Settings()
    assert default_settings.refresh_stale_run_minutes == 255

    monkeypatch.setenv("REFRESH_TIMEOUT_SECONDS", "21600")
    longer_timeout = config_module.Settings()
    assert longer_timeout.refresh_stale_run_minutes == 375

    monkeypatch.setenv("REFRESH_STALE_RUN_MINUTES", "90")
    explicit_override = config_module.Settings()
    assert explicit_override.refresh_stale_run_minutes == 90
