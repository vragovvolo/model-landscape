from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from model_landscape.services.refresh_runner import (
    MonitorRefreshResult,
    RefreshBatchResult,
    RefreshCounts,
)
from model_landscape.workflows import refresh_job


def test_parse_args_accepts_explicit_lakebase_bool_value(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "model-landscape-refresh",
            "--catalog",
            "model_observability",
            "--schema",
            "control_plane",
            "--warehouse-id",
            "wh-123",
            "--use-lakebase-read-model",
            "false",
        ],
    )

    args = refresh_job.parse_args()

    assert args.use_lakebase_read_model == "false"


def test_parse_args_accepts_raw_job_parameter_underscore_names(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "model-landscape-refresh",
            "--warehouse_id=wh-123",
            "--control_plane_catalog=hive_metastore",
            "--control_plane_schema=model_landscape_control_plane",
            "--model_key=fraud_model_demo",
            "--use_lakebase_read_model=false",
            "--lakebase_database_name=",
        ],
    )

    args = refresh_job.parse_args()

    assert args.warehouse_id == "wh-123"
    assert args.catalog == "hive_metastore"
    assert args.schema == "model_landscape_control_plane"
    assert args.model_key == "fraud_model_demo"
    assert args.use_lakebase_read_model == "false"
    assert args.lakebase_database_name == ""


def test_refresh_job_defaults_single_model_scheduler_run_to_bootstrap(monkeypatch) -> None:
    captured = {}

    monkeypatch.setattr(
        refresh_job,
        "parse_args",
        lambda: SimpleNamespace(
            catalog="model_observability",
            schema="control_plane",
            warehouse_id="wh-123",
            model_key="fraud_model_demo",
            use_lakebase_read_model="false",
            lakebase_instance_name="",
            lakebase_database_name="",
            lakebase_host="",
            lakebase_port=5432,
            lakebase_pguser="",
            lakebase_password="",
            lakebase_sslmode="require",
            lakebase_schema="",
            scope="scheduler",
            mode="auto",
        ),
    )
    monkeypatch.setattr(refresh_job, "build_refresh_repository", lambda **kwargs: object())

    def _fake_run_refresh_cycle(repository, *, model_key, mode, scope):
        captured["model_key"] = model_key
        captured["mode"] = mode
        captured["scope"] = scope
        return SimpleNamespace(
            models=1, drift_rows=2, quality_rows=3, performance_rows=4, incident_rows=5
        )

    monkeypatch.setattr(refresh_job, "run_refresh_cycle", _fake_run_refresh_cycle)

    assert refresh_job.main() == 0
    assert captured == {
        "model_key": "fraud_model_demo",
        "mode": "auto",
        "scope": "bootstrap",
    }


def _stub_args(**overrides: object) -> SimpleNamespace:
    payload: dict[str, object] = {
        "catalog": "model_observability",
        "schema": "control_plane",
        "warehouse_id": "wh-123",
        "model_key": "",
        "use_lakebase_read_model": "false",
        "lakebase_instance_name": "",
        "lakebase_database_name": "",
        "lakebase_host": "",
        "lakebase_port": 5432,
        "lakebase_pguser": "",
        "lakebase_password": "",
        "lakebase_sslmode": "require",
        "lakebase_schema": "",
        "scope": "scheduler",
        "mode": "auto",
    }
    payload.update(overrides)
    return SimpleNamespace(**payload)


def test_refresh_job_returns_zero_for_legitimate_no_work_run(monkeypatch, capsys) -> None:
    monkeypatch.setattr(refresh_job, "parse_args", _stub_args)
    monkeypatch.setattr(refresh_job, "build_refresh_repository", lambda **kwargs: object())
    monkeypatch.setattr(
        refresh_job,
        "run_refresh_cycle",
        lambda repository, *, model_key, mode, scope: RefreshBatchResult(
            requested_scope=scope,
            requested_mode=mode,
            results=(),
        ),
    )

    assert refresh_job.main() == 0
    captured = capsys.readouterr()
    assert "selected=0 succeeded=0 failed=0 skipped=0" in captured.out


def test_refresh_job_fails_visibly_on_partial_and_total_monitor_failures(
    monkeypatch, capsys
) -> None:
    monkeypatch.setattr(refresh_job, "parse_args", _stub_args)
    monkeypatch.setattr(refresh_job, "build_refresh_repository", lambda **kwargs: object())
    partial_batch = RefreshBatchResult(
        requested_scope="scheduler",
        requested_mode="auto",
        results=(
            MonitorRefreshResult(
                model_key="healthy_model",
                scope="drift_quality",
                status="completed",
                counts=RefreshCounts(
                    models=1, drift_rows=12, quality_rows=1, performance_rows=0, incident_rows=0
                ),
                run_id="run-ok",
            ),
            MonitorRefreshResult(
                model_key="broken_model",
                scope="drift_quality",
                status="failed",
                counts=RefreshCounts(
                    models=0,
                    drift_rows=0,
                    quality_rows=0,
                    performance_rows=0,
                    incident_rows=0,
                    failed_models=1,
                ),
                error="source table unreachable",
                run_id="run-bad",
            ),
        ),
    )
    monkeypatch.setattr(
        refresh_job,
        "run_refresh_cycle",
        lambda repository, *, model_key, mode, scope: partial_batch,
    )

    with pytest.raises(RuntimeError, match="broken_model") as excinfo:
        refresh_job.main()

    assert "1 of 2" in str(excinfo.value)
    assert "run-bad" in str(excinfo.value)
    assert "source table unreachable" in str(excinfo.value)
    captured = capsys.readouterr()
    assert "selected=2 succeeded=1 failed=1 skipped=0" in captured.out
    assert "failed_models=broken_model" in captured.out
    assert "run_ids=run-ok,run-bad" in captured.out


def test_refresh_job_fails_visibly_when_explicit_model_key_is_missing(monkeypatch) -> None:
    monkeypatch.setattr(
        refresh_job,
        "parse_args",
        lambda: _stub_args(model_key="missing_monitor", scope="bootstrap"),
    )
    monkeypatch.setattr(refresh_job, "build_refresh_repository", lambda **kwargs: object())
    monkeypatch.setattr(
        refresh_job,
        "run_refresh_cycle",
        lambda repository, *, model_key, mode, scope: RefreshBatchResult(
            requested_scope=scope,
            requested_mode=mode,
            results=(),
            requested_model_key=model_key,
            missing_requested_model_key=True,
        ),
    )

    with pytest.raises(RuntimeError, match="missing_monitor"):
        refresh_job.main()
