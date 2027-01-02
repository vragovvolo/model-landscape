"""Multi-day and hour-by-hour simulation tests for incremental refresh scheduling."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from model_landscape.domain.models import (
    BaselinePolicy,
    InferenceContract,
    MonitorConfig,
    MonitorRuntimeState,
    RefreshResult,
)
from model_landscape.services import refresh_runner as refresh_runner_module
from model_landscape.services.incident_triage import (
    ACTION_ACKNOWLEDGE,
    build_triage_state,
    incident_key,
)
from model_landscape.services.refresh_runner import (
    _bootstrap_cohort_created_timestamp,
    _drift_range,
    _has_persisted_fixed_baseline_profiles,
    _is_window_settled,
    run_refresh_cycle,
)


class _SimulatedClock:
    def __init__(self, initial: str) -> None:
        self.current = pd.Timestamp(initial, tz=UTC)

    def set(self, iso_value: str) -> None:
        ts = pd.Timestamp(iso_value)
        self.current = ts.tz_localize(UTC) if ts.tzinfo is None else ts.tz_convert(UTC)

    def now(self) -> pd.Timestamp:
        return self.current


class _SimulationRepository:
    """In-memory repository mirroring ControlPlaneRepository persistence semantics."""

    def __init__(self, config: MonitorConfig) -> None:
        self.config = config
        self.source_rows: list[dict[str, object]] = []
        self.runtime_state: MonitorRuntimeState | None = None
        self.window_rows: dict[str, dict[str, object]] = {}
        self.drift_rows: dict[tuple[str, str, str, str, str, str], dict[str, object]] = {}
        self.daily_quality_rows: dict[str, dict[str, object]] = {}
        self.daily_feature_rows: dict[tuple[str, str], dict[str, object]] = {}
        self.daily_performance_rows: dict[tuple[str, str, str, str], dict[str, object]] = {}
        self.incident_rows: list[dict[str, object]] = []
        self.incident_history_rows: list[dict[str, object]] = []
        self.date_range_calls = 0
        self.profile_calls = 0
        self.frame_load_calls: list[tuple[str | None, str | None]] = []
        self.existing_window_key_calls = 0
        self.completed_runs: list[dict[str, object]] = []
        self._run_counter = 0

    def reset_counters(self) -> None:
        self.date_range_calls = 0
        self.profile_calls = 0
        self.frame_load_calls.clear()
        self.existing_window_key_calls = 0

    def add_day_rows(
        self,
        day_iso: str,
        *,
        count: int,
        base_value: float = 10.0,
        start_hour: int = 0,
        hour_step: int = 0,
    ) -> None:
        base_ts = datetime.fromisoformat(f"{day_iso}T00:00:00").replace(tzinfo=UTC)
        for idx in range(count):
            hour = (start_hour + (idx * hour_step)) % 24
            minute = idx % 60
            self.source_rows.append(
                {
                    "event_ts": base_ts + timedelta(hours=hour, minutes=minute),
                    "prediction": 0.25 if idx % 2 == 0 else 0.75,
                    "label": idx % 2,
                    "amount": float(base_value + (idx % 10)),
                }
            )

    def add_day_values(
        self,
        day_iso: str,
        values: list[float],
        *,
        start_hour: int = 0,
    ) -> None:
        base_ts = datetime.fromisoformat(f"{day_iso}T00:00:00").replace(tzinfo=UTC)
        for idx, amount in enumerate(values):
            self.source_rows.append(
                {
                    "event_ts": base_ts + timedelta(hours=start_hour, seconds=idx),
                    "prediction": 0.25 if idx % 2 == 0 else 0.75,
                    "label": idx % 2,
                    "amount": float(amount),
                }
            )

    def add_timestamped_rows(
        self,
        timestamps: list[datetime],
        *,
        base_value: float = 10.0,
    ) -> None:
        for idx, ts in enumerate(timestamps):
            self.source_rows.append(
                {
                    "event_ts": ts,
                    "prediction": 0.25 if idx % 2 == 0 else 0.75,
                    "label": idx % 2,
                    "amount": float(base_value + (idx % 10)),
                }
            )

    def _source_frame(
        self,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        if not self.source_rows:
            return pd.DataFrame(columns=["event_ts", "prediction", "label", "amount"])
        frame = pd.DataFrame(self.source_rows)
        dates = pd.to_datetime(frame["event_ts"], utc=True).dt.date
        mask = pd.Series(True, index=frame.index)
        if start_date:
            mask &= dates >= pd.Timestamp(start_date).date()
        if end_date:
            mask &= dates <= pd.Timestamp(end_date).date()
        return frame.loc[mask].reset_index(drop=True)

    def list_monitor_configs(self, status: str = "active") -> list[MonitorConfig]:
        assert status == "active"
        return [self.config]

    def get_monitor_runtime_state(self, model_key: str) -> MonitorRuntimeState | None:
        assert model_key == self.config.model_key
        return self.runtime_state

    def upsert_monitor_runtime_state(self, state: MonitorRuntimeState) -> None:
        self.runtime_state = state

    def get_source_date_range(self, config: MonitorConfig) -> tuple[str | None, str | None]:
        assert config.model_key == self.config.model_key
        self.date_range_calls += 1
        if not self.source_rows:
            return None, None
        dates = pd.to_datetime([row["event_ts"] for row in self.source_rows], utc=True).date
        return str(min(dates)), str(max(dates))

    def get_source_profile(
        self,
        config: MonitorConfig,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, object]:
        assert config.model_key == self.config.model_key
        self.profile_calls += 1
        frame = self._source_frame(start_date=start_date, end_date=end_date)
        if frame.empty:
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
        timestamps = pd.to_datetime(frame["event_ts"], utc=True)
        return {
            "total_rows": int(len(frame)),
            "min_date": str(timestamps.min().date()),
            "max_date": str(timestamps.max().date()),
            "prediction_mean": float(frame["prediction"].mean()),
            "prediction_std": float(frame["prediction"].std()),
            "daily_volume": {
                str(day): int(cnt) for day, cnt in frame.groupby(timestamps.dt.date).size().items()
            },
            "null_rates": {"amount": 0.0},
            "label_row_count": int(frame["label"].notna().sum()),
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
        del feature_columns, sample_rows_per_day, max_total_rows
        assert config.model_key == self.config.model_key
        self.frame_load_calls.append((start_date, end_date))
        return self._source_frame(start_date=start_date, end_date=end_date)

    def get_existing_window_timestamps(
        self, model_key: str
    ) -> dict[tuple[str, str, str, str], tuple[str | None, str | None]]:
        assert model_key == self.config.model_key
        self.existing_window_key_calls += 1
        timestamps: dict[tuple[str, str, str, str], tuple[str | None, str | None]] = {}
        for row in self.window_rows.values():
            key = (
                str(row["baseline_start"]),
                str(row["baseline_end"]),
                str(row["window_start"]),
                str(row["window_end"]),
            )
            created = str(row.get("created_at") or "").strip() or None
            observed = str(row.get("source_observed_at") or "").strip() or created or None
            timestamps[key] = (observed, created)
        return timestamps

    def get_existing_window_observations(
        self, model_key: str
    ) -> dict[tuple[str, str, str, str], str | None]:
        return {
            key: observed
            for key, (observed, _) in self.get_existing_window_timestamps(model_key).items()
        }

    def get_existing_window_keys(self, model_key: str) -> set[tuple[str, str, str, str]]:
        assert model_key == self.config.model_key
        self.existing_window_key_calls += 1
        return {
            (
                str(row["baseline_start"]),
                str(row["baseline_end"]),
                str(row["window_start"]),
                str(row["window_end"]),
            )
            for row in self.window_rows.values()
        }

    def get_current_incident_state(
        self, model_key: str
    ) -> dict[tuple[str, str, str], dict[str, object]]:
        assert model_key == self.config.model_key
        return {
            (
                str(row["model_key"]),
                str(row["feature_name"]),
                str(row["metric_name"]),
            ): dict(row)
            for row in self.incident_rows
            if str(row.get("status") or "open").strip().lower() == "open"
        }

    def get_incident_history(
        self, model_key: str, *, before_window_end: str | None = None
    ) -> list[dict[str, object]]:
        assert model_key == self.config.model_key
        rows = [
            dict(row)
            for row in self.incident_history_rows
            if before_window_end is None or str(row.get("window_end") or "") < before_window_end
        ]
        return sorted(
            rows,
            key=lambda row: (str(row.get("window_end") or ""), str(row.get("observed_at") or "")),
        )

    def get_daily_quality_profile_rows(
        self,
        model_key: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, object]]:
        assert model_key == self.config.model_key
        return [
            dict(row)
            for profile_date, row in sorted(self.daily_quality_rows.items())
            if (start_date is None or profile_date >= start_date)
            and (end_date is None or profile_date <= end_date)
        ]

    def get_daily_feature_profile_rows(
        self,
        model_key: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, object]]:
        assert model_key == self.config.model_key
        return [
            dict(row)
            for (profile_date, _), row in sorted(self.daily_feature_rows.items())
            if (start_date is None or profile_date >= start_date)
            and (end_date is None or profile_date <= end_date)
        ]

    def get_daily_performance_profile_rows(
        self,
        model_key: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, object]]:
        assert model_key == self.config.model_key
        return [
            dict(row)
            for (profile_date, _, _, _), row in sorted(self.daily_performance_rows.items())
            if (start_date is None or profile_date >= start_date)
            and (end_date is None or profile_date <= end_date)
        ]

    def start_refresh_run(self, **kwargs: object) -> str:
        del kwargs
        self._run_counter += 1
        return f"sim-run-{self._run_counter}"

    def complete_refresh_run(self, run_id: str, **kwargs: object) -> None:
        payload: dict[str, object] = {"run_id": run_id}
        payload.update(kwargs)
        self.completed_runs.append(payload)

    def _upsert_result(self, result: RefreshResult, *, replace_all: bool = False) -> None:
        max_persisted_window_end = max(
            (str(row.get("window_end") or "") for row in self.window_rows.values()),
            default="",
        )
        for row in result.window_rows:
            window_id = str(row["window_id"])
            payload = dict(row)
            if not replace_all and window_id in self.window_rows:
                existing_created = str(self.window_rows[window_id].get("created_at") or "").strip()
                incoming_created = str(payload.get("created_at") or "").strip()
                if existing_created and (
                    not incoming_created
                    or pd.Timestamp(existing_created) < pd.Timestamp(incoming_created)
                ):
                    payload["created_at"] = existing_created
            self.window_rows[window_id] = payload
        for row in result.drift_rows:
            key = (
                str(row["baseline_start"]),
                str(row["baseline_end"]),
                str(row["window_start"]),
                str(row["window_end"]),
                str(row["feature_name"]),
                str(row["metric_name"]),
            )
            self.drift_rows[key] = dict(row)
        for row in result.daily_quality_profile_rows:
            self.daily_quality_rows[str(row["profile_date"])] = dict(row)
        for row in result.daily_feature_profile_rows:
            self.daily_feature_rows[(str(row["profile_date"]), str(row["feature_name"]))] = dict(
                row
            )
        for row in result.daily_performance_profile_rows:
            self.daily_performance_rows[
                (
                    str(row["profile_date"]),
                    str(row["feature_name"]),
                    str(row["bin_label"]),
                    str(row["metric_name"]),
                )
            ] = dict(row)
        if result.incident_history_replace_window_ids is not None:
            deleted_history_windows = {
                str(window_id or "")
                for window_id in result.incident_history_replace_window_ids
                if str(window_id or "")
            } | {
                str(row.get("window_id") or "")
                for row in result.incident_history_rows
                if str(row.get("window_id") or "")
            }
        else:
            deleted_history_windows = {
                str(row.get("window_id") or "")
                for row in (*result.window_rows, *result.incident_history_rows)
                if str(row.get("window_id") or "")
            }
        if deleted_history_windows:
            self.incident_history_rows = [
                row
                for row in self.incident_history_rows
                if str(row.get("window_id") or "") not in deleted_history_windows
            ]
        self.incident_history_rows.extend(dict(row) for row in result.incident_history_rows)

        if replace_all:
            should_replace_incidents = True
        elif result.replace_current_incidents is not None:
            should_replace_incidents = bool(result.replace_current_incidents)
        else:
            should_replace_incidents = bool(result.incident_rows or result.incident_history_rows)
            if not should_replace_incidents and result.window_rows:
                max_result_window_end = max(
                    (str(row.get("window_end") or "") for row in result.window_rows),
                    default="",
                )
                should_replace_incidents = not max_persisted_window_end or (
                    bool(max_result_window_end)
                    and max_result_window_end >= max_persisted_window_end
                )
        if should_replace_incidents:
            self.incident_rows = [dict(row) for row in result.incident_rows]

    def replace_all_refresh_results(
        self,
        model_key: str,
        result: RefreshResult,
        source_run_id: str | None = None,
    ) -> None:
        del model_key, source_run_id
        self.window_rows.clear()
        self.drift_rows.clear()
        self.daily_quality_rows.clear()
        self.daily_feature_rows.clear()
        self.daily_performance_rows.clear()
        self.incident_rows.clear()
        self.incident_history_rows.clear()
        self._upsert_result(result, replace_all=True)

    def append_refresh_result(
        self,
        model_key: str,
        result: RefreshResult,
        source_run_id: str | None = None,
    ) -> None:
        del model_key, source_run_id
        self._upsert_result(result, replace_all=False)

    def persisted_window_ends(self) -> set[str]:
        return {str(row["window_end"]) for row in self.window_rows.values()}

    def psi_row_for_window_end(self, window_end: str) -> dict[str, object]:
        matches = [
            row
            for row in self.drift_rows.values()
            if str(row["window_end"]) == window_end
            and str(row["feature_name"]) == "amount"
            and str(row["metric_name"]) == "psi"
        ]
        assert len(matches) == 1
        return matches[0]


def _rolling_config(
    *,
    model_key: str = "sim_model",
    n_days: int = 2,
    max_comparison_days: int = 90,
    drift_cadence_preset: str = "hourly",
) -> MonitorConfig:
    return MonitorConfig(
        model_key=model_key,
        display_name="Simulation Model",
        source_table="catalog.schema.inference",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            label_col="label",
            feature_columns=("amount",),
        ),
        baseline=BaselinePolicy(
            kind="rolling",
            n_days=n_days,
            max_comparison_days=max_comparison_days,
        ),
        drift_cadence_preset=drift_cadence_preset,
        performance_cadence_preset="disabled",
    )


def _fixed_config(
    *,
    baseline_start: str,
    baseline_end: str,
    max_comparison_days: int = 90,
) -> MonitorConfig:
    return MonitorConfig(
        model_key="sim_fixed_model",
        display_name="Simulation Fixed Model",
        source_table="catalog.schema.inference",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            label_col="label",
            feature_columns=("amount",),
        ),
        baseline=BaselinePolicy(
            kind="fixed",
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            max_comparison_days=max_comparison_days,
        ),
        drift_cadence_preset="hourly",
        performance_cadence_preset="disabled",
    )


def _force_drift_due(repo: _SimulationRepository, clock: _SimulatedClock) -> None:
    assert repo.runtime_state is not None
    repo.runtime_state = MonitorRuntimeState(
        model_key=repo.config.model_key,
        bootstrap_status="completed",
        last_drift_refresh_at=repo.runtime_state.last_drift_refresh_at,
        next_drift_due_at=(clock.now() - timedelta(minutes=1)).isoformat(),
    )


@pytest.mark.parametrize("lag_days", [0, 1, 2, 3])
def test_lagging_data_produces_zero_skipped_rolling_windows(
    monkeypatch: pytest.MonkeyPatch, lag_days: int
) -> None:
    clock = _SimulatedClock(f"2026-01-{4 + lag_days:02d}T12:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2))
    for day in range(1, 5):
        repo.add_day_rows(f"2026-01-{day:02d}", count=40, base_value=10.0 + day)

    bootstrap = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert bootstrap.models == 1
    assert repo.persisted_window_ends() == {"2026-01-04"}

    for data_day in range(5, 11):
        clock.set(f"2026-01-{data_day + lag_days:02d}T12:00:00Z")
        repo.add_day_rows(f"2026-01-{data_day:02d}", count=40, base_value=10.0 + data_day)
        _force_drift_due(repo, clock)
        result = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]
        assert result.models == 1

    assert repo.persisted_window_ends() == {f"2026-01-{day:02d}" for day in range(4, 11)}


def test_streaming_day_hour_by_hour_re_scores_until_full_day_reflected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-03T23:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2))
    for day in (1, 2, 3):
        repo.add_day_rows(f"2026-01-{day:02d}", count=240, base_value=10.0, hour_step=1)

    # Seed an initial completed state before streaming day 4 begins.
    repo.runtime_state = MonitorRuntimeState(
        model_key=repo.config.model_key,
        bootstrap_status="completed",
        last_drift_refresh_at="2026-01-03T23:00:00+00:00",
        next_drift_due_at="2026-01-04T00:00:00+00:00",
    )

    for hour in range(24):
        batch_start = datetime(2026, 1, 4, hour, 5, tzinfo=UTC)
        timestamps = [batch_start + timedelta(minutes=idx) for idx in range(10)]
        # Distribution shifts upward in later hours of the day.
        repo.add_timestamped_rows(timestamps, base_value=10.0 + float(hour * 2))
        clock.set(f"2026-01-04T{hour:02d}:30:00Z")
        _force_drift_due(repo, clock)
        run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

        if hour == 0:
            # Early visibility: provisional window already published with the first hour.
            assert repo.daily_quality_rows["2026-01-04"]["row_count"] == 10
            assert repo.psi_row_for_window_end("2026-01-04")["cur_count"] == 250

    # Final persisted window reflects 100% of all 240 rows from 2026-01-04, not 10/240.
    assert repo.daily_quality_rows["2026-01-04"]["row_count"] == 240
    final_psi_row = repo.psi_row_for_window_end("2026-01-04")
    assert final_psi_row["cur_count"] == 480
    assert float(final_psi_row["metric_value"]) > 0.5


def test_multi_batch_day_morning_and_evening_reflects_both_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-04T09:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2))
    for day in (1, 2, 3):
        repo.add_day_rows(f"2026-01-{day:02d}", count=100, base_value=10.0)

    # Morning batch (50 unshifted rows) lands before bootstrap.
    repo.add_day_rows("2026-01-04", count=50, base_value=10.0, start_hour=8)
    run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    morning_psi = float(repo.psi_row_for_window_end("2026-01-04")["metric_value"])
    assert repo.daily_quality_rows["2026-01-04"]["row_count"] == 50

    # Evening batch (50 heavily shifted rows) arrives later the same day.
    repo.add_day_rows("2026-01-04", count=50, base_value=80.0, start_hour=20)
    clock.set("2026-01-04T21:00:00Z")
    _force_drift_due(repo, clock)
    evening_run = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert evening_run.models == 1
    assert repo.daily_quality_rows["2026-01-04"]["row_count"] == 100
    evening_row = repo.psi_row_for_window_end("2026-01-04")
    assert evening_row["cur_count"] == 200
    # 50 of 200 current-window rows shift to the top decile: exact PSI is ~0.3299 (> 0.25 critical).
    assert morning_psi == pytest.approx(0.0, abs=1e-6)
    assert float(evening_row["metric_value"]) == pytest.approx(0.329926, abs=1e-3)
    assert float(evening_row["metric_value"]) > 0.25


def test_non_utc_minus_8_business_day_crossing_utc_midnight_reflects_full_local_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Local business day 2026-01-04 in UTC-8 spans 2026-01-04 08:00Z through 2026-01-05 07:59Z.
    clock = _SimulatedClock("2026-01-04T08:30:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2))
    for day in (1, 2, 3):
        repo.add_day_rows(f"2026-01-{day:02d}", count=100, base_value=10.0)

    # First local-day batch lands at 00:15 PST (08:15 UTC).
    repo.add_day_rows("2026-01-04", count=60, base_value=10.0, start_hour=8)
    run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert repo.daily_quality_rows["2026-01-04"]["row_count"] == 60

    # Refresh just after UTC midnight (16:30 PST) while the local day is still in progress.
    repo.add_day_rows("2026-01-04", count=40, base_value=12.0, start_hour=22)
    repo.add_day_rows("2026-01-05", count=30, base_value=15.0, start_hour=0)
    clock.set("2026-01-05T00:30:00Z")
    _force_drift_due(repo, clock)
    run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    # Final local-day batch arrives at 23:30 PST (2026-01-05 07:30 UTC), including late
    # business-date-stamped records for 2026-01-04 plus post-midnight UTC events on 2026-01-05.
    repo.add_day_rows("2026-01-04", count=50, base_value=50.0, start_hour=23)
    repo.add_day_rows("2026-01-05", count=70, base_value=55.0, start_hour=7)
    clock.set("2026-01-05T08:30:00Z")
    _force_drift_due(repo, clock)
    run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert repo.daily_quality_rows["2026-01-04"]["row_count"] == 150
    assert repo.daily_quality_rows["2026-01-05"]["row_count"] == 100
    assert repo.psi_row_for_window_end("2026-01-04")["cur_count"] == 250
    assert repo.psi_row_for_window_end("2026-01-05")["cur_count"] == 250


def test_same_day_second_refresh_with_two_day_rolling_baseline_loads_four_dates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-04T06:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    config = _rolling_config(n_days=2)
    state = MonitorRuntimeState(
        model_key=config.model_key,
        bootstrap_status="completed",
        last_drift_refresh_at="2026-01-04T06:00:00+00:00",
        next_drift_due_at="2026-01-04T12:00:00+00:00",
    )

    # Direct range check with no persisted keys still spans 4 inclusive dates (2*n_days).
    start_str, end_str = _drift_range(
        config,
        state,
        pd.Timestamp("2026-01-04"),
        existing_window_keys=set(),
        now=pd.Timestamp("2026-01-04T12:00:00Z"),
    )
    assert (start_str, end_str) == ("2026-01-01", "2026-01-04")

    repo = _SimulationRepository(config)
    for day in range(1, 5):
        repo.add_day_rows(f"2026-01-{day:02d}", count=30, base_value=10.0 + day)
    run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]

    repo.reset_counters()
    repo.add_day_rows("2026-01-04", count=30, base_value=40.0, start_hour=11)
    clock.set("2026-01-04T12:00:00Z")
    _force_drift_due(repo, clock)
    second = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert second.models == 1
    assert repo.frame_load_calls == [("2026-01-01", "2026-01-04")]
    assert repo.psi_row_for_window_end("2026-01-04")["cur_count"] == 90


def test_fixed_baseline_starting_today_and_incremental_avoids_full_history_rescan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-10T12:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    today_fixed = _fixed_config(baseline_start="2026-01-10", baseline_end="2026-01-10")
    state = MonitorRuntimeState(model_key=today_fixed.model_key, bootstrap_status="completed")
    range_start, range_end = _drift_range(
        today_fixed,
        state,
        pd.Timestamp("2026-01-10"),
        now=clock.now(),
    )
    assert range_start == "2026-01-10"
    assert range_end == "2026-01-10"
    assert range_start <= range_end

    # Future fixed baseline never produces an inverted range (start > end).
    future_fixed = _fixed_config(baseline_start="2026-01-15", baseline_end="2026-01-17")
    assert _drift_range(future_fixed, state, pd.Timestamp("2026-01-10"), now=clock.now()) == (
        None,
        None,
    )

    # Incremental fixed baseline with persisted baseline profiles scans only newly due dates.
    historical_fixed = _fixed_config(baseline_start="2025-11-01", baseline_end="2025-11-03")
    repo = _SimulationRepository(historical_fixed)
    for day in range(1, 4):
        repo.add_day_rows(f"2025-11-{day:02d}", count=30, base_value=10.0)
    for day in range(1, 10):
        repo.add_day_rows(f"2026-01-{day:02d}", count=30, base_value=20.0)

    clock.set("2026-01-11T01:00:00Z")
    bootstrap = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert bootstrap.models == 1
    assert "2026-01-09" in repo.persisted_window_ends()

    # With 2026-01-09 already observed past its settlement boundary, only 2026-01-10 is due.
    repo.reset_counters()
    repo.add_day_rows("2026-01-10", count=30, base_value=50.0)
    clock.set("2026-01-12T00:00:00Z")
    _force_drift_due(repo, clock)
    incremental = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert incremental.models == 1
    assert "2026-01-10" in repo.persisted_window_ends()
    # Must scan only the new 3-day comparison window (2026-01-08..2026-01-10), not 2025-11-01!
    assert repo.frame_load_calls == [("2026-01-08", "2026-01-10")]
    assert float(repo.psi_row_for_window_end("2026-01-10")["metric_value"]) > 1.0


def test_long_pause_180_days_bounds_lookback_by_max_comparison_days(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-10T12:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    config = _rolling_config(n_days=7, max_comparison_days=30)
    state = MonitorRuntimeState(
        model_key=config.model_key,
        bootstrap_status="completed",
        last_drift_refresh_at="2025-07-01T12:00:00+00:00",
    )
    stale_keys = {("2025-06-18", "2025-06-24", "2025-06-25", "2025-07-01")}

    range_start, range_end = _drift_range(
        config,
        state,
        pd.Timestamp("2026-01-10"),
        existing_window_keys=stale_keys,
        data_min_date=pd.Timestamp("2025-06-01"),
        now=clock.now(),
    )

    assert range_start == "2025-11-29"
    assert range_end == "2026-01-10"
    span_days = (pd.Timestamp(range_end) - pd.Timestamp(range_start)).days + 1
    assert span_days == 43  # 30 comparison days + (2*7 - 1) lookback days, never 180+ days


def test_interior_missing_window_gap_is_healed_on_next_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-12T12:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2, max_comparison_days=30))
    for day in range(1, 11):
        repo.add_day_rows(f"2026-01-{day:02d}", count=30, base_value=10.0 + day)

    run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert repo.persisted_window_ends() == {f"2026-01-{day:02d}" for day in range(4, 11)}

    # Delete interior window ending 2026-01-06 and advance past settlement with no new data.
    gap_window_id = next(
        window_id
        for window_id, row in repo.window_rows.items()
        if str(row["window_end"]) == "2026-01-06"
    )
    del repo.window_rows[gap_window_id]
    repo.reset_counters()
    clock.set("2026-01-15T12:00:00Z")
    _force_drift_due(repo, clock)

    healed = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert healed.models == 1
    assert "2026-01-06" in repo.persisted_window_ends()
    assert repo.frame_load_calls == [("2026-01-03", "2026-01-06")]


def test_settled_unchanged_data_short_circuits_without_scanning_and_reads_keys_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-12T12:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2))
    for day in range(1, 11):
        repo.add_day_rows(f"2026-01-{day:02d}", count=30, base_value=10.0 + day)

    run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]

    # Advance well past the settlement window with no new rows arriving.
    repo.reset_counters()
    clock.set("2026-01-15T12:00:00Z")
    _force_drift_due(repo, clock)

    skipped = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert skipped.models == 0
    assert skipped.results[0].status == "skipped"
    assert repo.date_range_calls == 1
    assert repo.existing_window_key_calls == 1
    assert repo.profile_calls == 0
    assert repo.frame_load_calls == []


def test_drift_quality_tolerates_repository_without_get_existing_window_keys_attribute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-04T12:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    config = _rolling_config(n_days=2)
    base_repo = _SimulationRepository(config)
    for day in range(1, 5):
        base_repo.add_day_rows(f"2026-01-{day:02d}", count=20, base_value=10.0 + day)

    class _MinimalNoWindowKeysRepo:
        def __init__(self) -> None:
            self.appended: list[RefreshResult] = []
            self.state = MonitorRuntimeState(
                model_key=config.model_key,
                bootstrap_status="completed",
                last_drift_refresh_at="2026-01-04T06:00:00+00:00",
                next_drift_due_at="2026-01-04T11:00:00+00:00",
            )

        def list_monitor_configs(self, status: str = "active") -> list[MonitorConfig]:
            assert status == "active"
            return [config]

        def get_monitor_runtime_state(self, model_key: str) -> MonitorRuntimeState:
            assert model_key == config.model_key
            return self.state

        def upsert_monitor_runtime_state(self, state: MonitorRuntimeState) -> None:
            self.state = state

        def get_source_date_range(self, cfg: MonitorConfig) -> tuple[str | None, str | None]:
            return base_repo.get_source_date_range(cfg)

        def load_monitor_frame(self, cfg: MonitorConfig, **kwargs: object) -> pd.DataFrame:
            return base_repo.load_monitor_frame(cfg, **kwargs)  # type: ignore[arg-type]

        def get_current_incident_state(
            self, model_key: str
        ) -> dict[tuple[str, str, str], dict[str, object]]:
            del model_key
            return {}

        def start_refresh_run(self, **kwargs: object) -> str:
            del kwargs
            return "run-minimal-1"

        def complete_refresh_run(self, run_id: str, **kwargs: object) -> None:
            del run_id, kwargs

        def append_refresh_result(
            self,
            model_key: str,
            result: RefreshResult,
            source_run_id: str | None = None,
        ) -> None:
            del model_key, source_run_id
            self.appended.append(result)

    minimal_repo = _MinimalNoWindowKeysRepo()
    assert not hasattr(minimal_repo, "get_existing_window_keys")

    result = run_refresh_cycle(minimal_repo, scope="drift_quality")  # type: ignore[arg-type]

    assert result.models == 1
    assert len(minimal_repo.appended) == 1


def test_provisional_drifting_day_re_scored_twice_retains_opened_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 12h settle window makes only the active calendar day provisional after 12:00 UTC.
    monkeypatch.setattr(
        refresh_runner_module,
        "settings",
        replace(refresh_runner_module.settings, refresh_window_settle_hours=12),
    )
    clock = _SimulatedClock("2026-01-04T12:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2))
    for day in (1, 2, 3, 4):
        repo.add_day_rows(f"2026-01-{day:02d}", count=100, base_value=10.0)

    run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert repo.incident_rows == []
    assert repo.incident_history_rows == []

    # Morning drift on provisional day 5 opens incidents for window_end=2026-01-05.
    repo.add_day_rows("2026-01-05", count=50, base_value=80.0, start_hour=9)
    clock.set("2026-01-05T13:00:00Z")
    _force_drift_due(repo, clock)
    run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    day5_morning = [
        row for row in repo.incident_history_rows if str(row["window_end"]) == "2026-01-05"
    ]
    assert day5_morning
    assert all(row["event_type"] == "opened" for row in day5_morning)

    # Evening re-score of the same provisional day must retain event_type="opened", not "ongoing".
    repo.add_day_rows("2026-01-05", count=50, base_value=80.0, start_hour=20)
    clock.set("2026-01-05T21:00:00Z")
    _force_drift_due(repo, clock)
    run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    day5_evening = [
        row for row in repo.incident_history_rows if str(row["window_end"]) == "2026-01-05"
    ]
    assert len(day5_evening) == len(day5_morning)
    assert all(row["event_type"] == "opened" for row in day5_evening)
    assert all(str(row["window_end"]) == "2026-01-05" for row in repo.incident_rows)

    # Next day (2026-01-06) continuing critical drift records "ongoing" on both morning & evening.
    repo.add_day_rows("2026-01-06", count=50, base_value=80.0, start_hour=9)
    clock.set("2026-01-06T13:00:00Z")
    _force_drift_due(repo, clock)
    run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    repo.add_day_rows("2026-01-06", count=50, base_value=80.0, start_hour=20)
    clock.set("2026-01-06T21:00:00Z")
    _force_drift_due(repo, clock)
    run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    day6_history = [
        row for row in repo.incident_history_rows if str(row["window_end"]) == "2026-01-06"
    ]
    assert day6_history
    assert all(row["event_type"] == "ongoing" for row in day6_history)
    assert all(
        row["event_type"] == "opened"
        for row in repo.incident_history_rows
        if str(row["window_end"]) == "2026-01-05"
    )


def test_provisional_morning_false_alarm_clears_incidents_and_history_on_evening_rescore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        refresh_runner_module,
        "settings",
        replace(refresh_runner_module.settings, refresh_window_settle_hours=12),
    )
    clock = _SimulatedClock("2026-01-04T12:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2))
    for day in (1, 2, 3, 4):
        repo.add_day_rows(f"2026-01-{day:02d}", count=100, base_value=10.0)

    run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert repo.incident_rows == []

    # Skewed morning batch (all values at 19.0 inside normal 10..19 support) opens an incident.
    repo.add_day_values("2026-01-05", [19.0] * 100, start_hour=9)
    clock.set("2026-01-05T13:00:00Z")
    _force_drift_due(repo, clock)
    run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert repo.incident_rows
    assert any(
        row["event_type"] == "opened" and str(row["window_end"]) == "2026-01-05"
        for row in repo.incident_history_rows
    )

    # Evening batches restore exact uniform 10..19 distribution (PSI=KL=JS=0.0).
    balanced_evening = [float(value) for value in range(10, 19) for _ in range(100)]
    repo.add_day_values("2026-01-05", balanced_evening, start_hour=20)
    clock.set("2026-01-05T21:00:00Z")
    _force_drift_due(repo, clock)
    run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert repo.incident_rows == []
    assert [
        row for row in repo.incident_history_rows if str(row["window_end"]) == "2026-01-05"
    ] == []


def test_interior_gap_heal_preserves_current_open_incidents_from_latest_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-12T12:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2, max_comparison_days=30))
    for day in range(1, 9):
        repo.add_day_rows(f"2026-01-{day:02d}", count=40, base_value=10.0)
    for day in (9, 10):
        repo.add_day_rows(f"2026-01-{day:02d}", count=40, base_value=80.0)

    run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert repo.incident_rows
    assert all(str(row["window_end"]) == "2026-01-10" for row in repo.incident_rows)
    original_incidents = [dict(row) for row in repo.incident_rows]
    original_history = [dict(row) for row in repo.incident_history_rows]

    # Remove interior window 2026-01-06 and run a settled refresh to heal it.
    gap_window_id = next(
        window_id
        for window_id, row in repo.window_rows.items()
        if str(row["window_end"]) == "2026-01-06"
    )
    del repo.window_rows[gap_window_id]
    clock.set("2026-01-15T12:00:00Z")
    _force_drift_due(repo, clock)
    healed = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert healed.models == 1
    assert "2026-01-06" in repo.persisted_window_ends()
    assert repo.incident_rows == original_incidents
    assert repo.incident_history_rows == original_history


def test_unsettled_fixed_baseline_rescores_baseline_dates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-04T12:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    config = _fixed_config(baseline_start="2026-01-03", baseline_end="2026-01-03")
    repo = _SimulationRepository(config)
    repo.add_day_rows("2026-01-03", count=30, base_value=10.0)
    repo.add_day_rows("2026-01-04", count=30, base_value=20.0)

    run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    existing_keys = repo.get_existing_window_keys(config.model_key)

    # At 2026-01-04T18:00Z with 24h settle window, baseline_end 2026-01-03 is still unsettled.
    clock.set("2026-01-04T18:00:00Z")
    assert not _has_persisted_fixed_baseline_profiles(
        repo,
        config,
        existing_keys,
        now=clock.now(),
        existing_window_observations=repo.get_existing_window_observations(config.model_key),
    )
    repo.reset_counters()
    repo.add_day_rows("2026-01-03", count=20, base_value=12.0, start_hour=15)
    _force_drift_due(repo, clock)
    unsettled_run = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert unsettled_run.models == 1
    assert repo.frame_load_calls == [("2026-01-03", "2026-01-04")]
    assert repo.daily_quality_rows["2026-01-03"]["row_count"] == 50

    # Even after the boundary passes, a baseline only observed pre-boundary must rescan once.
    clock.set("2026-01-06T12:00:00Z")
    assert not _has_persisted_fixed_baseline_profiles(
        repo,
        config,
        existing_keys,
        now=clock.now(),
        existing_window_observations=repo.get_existing_window_observations(config.model_key),
    )
    repo.reset_counters()
    repo.add_day_rows("2026-01-03", count=10, base_value=14.0, start_hour=23)
    _force_drift_due(repo, clock)
    settling_run = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]
    assert settling_run.models == 1
    assert repo.frame_load_calls == [("2026-01-03", "2026-01-04")]
    assert repo.daily_quality_rows["2026-01-03"]["row_count"] == 60

    # Once observed at/after the baseline settlement boundary, incremental skips baseline dates.
    clock.set("2026-01-06T13:00:00Z")
    assert _has_persisted_fixed_baseline_profiles(
        repo,
        config,
        repo.get_existing_window_keys(config.model_key),
        now=clock.now(),
        existing_window_observations=repo.get_existing_window_observations(config.model_key),
    )
    repo.reset_counters()
    repo.add_day_rows("2026-01-05", count=30, base_value=40.0)
    _force_drift_due(repo, clock)
    settled_run = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert settled_run.models == 1
    assert repo.frame_load_calls == [("2026-01-05", "2026-01-05")]


def test_late_data_before_settlement_boundary_rescored_on_first_post_boundary_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-11T23:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2))
    for day in range(1, 11):
        repo.add_day_rows(f"2026-01-{day:02d}", count=100, base_value=10.0)

    bootstrap = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert bootstrap.models == 1
    assert repo.psi_row_for_window_end("2026-01-10")["cur_count"] == 200
    jan10_window = next(
        row for row in repo.window_rows.values() if str(row["window_end"]) == "2026-01-10"
    )
    assert jan10_window["source_observed_at"] == "2026-01-11T23:00:00+00:00"

    # Late rows for 2026-01-10 arrive at 2026-01-11T23:30Z (before boundary 2026-01-12T00:00Z).
    repo.add_day_rows("2026-01-10", count=100, base_value=80.0, start_hour=23)

    # First refresh after the settlement boundary must run the final settling observation.
    repo.reset_counters()
    clock.set("2026-01-12T00:01:00Z")
    _force_drift_due(repo, clock)
    settling_run = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert settling_run.models == 1
    assert repo.psi_row_for_window_end("2026-01-10")["cur_count"] == 300
    assert float(repo.psi_row_for_window_end("2026-01-10")["metric_value"]) > 0.25
    jan10_settled = next(
        row for row in repo.window_rows.values() if str(row["window_end"]) == "2026-01-10"
    )
    assert jan10_settled["source_observed_at"] == "2026-01-12T00:01:00+00:00"

    # Subsequent unchanged refresh skips cleanly with zero source scans and one window lookup.
    repo.reset_counters()
    clock.set("2026-01-12T01:00:00Z")
    _force_drift_due(repo, clock)
    skipped = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert skipped.models == 0
    assert skipped.results[0].status == "skipped"
    assert repo.existing_window_key_calls == 1
    assert repo.profile_calls == 0
    assert repo.frame_load_calls == []


def test_late_data_strictly_after_post_boundary_observation_remains_settled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-12T00:01:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2))
    for day in range(1, 11):
        repo.add_day_rows(f"2026-01-{day:02d}", count=100, base_value=10.0)

    run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert repo.psi_row_for_window_end("2026-01-10")["cur_count"] == 200

    # Rows arriving strictly after a confirmed post-boundary observation do not reopen the window.
    repo.add_day_rows("2026-01-10", count=100, base_value=80.0, start_hour=23)
    repo.reset_counters()
    clock.set("2026-01-12T03:00:00Z")
    _force_drift_due(repo, clock)
    skipped = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert skipped.models == 0
    assert skipped.results[0].status == "skipped"
    assert repo.frame_load_calls == []
    assert repo.psi_row_for_window_end("2026-01-10")["cur_count"] == 200


def test_extended_scheduler_downtime_runs_single_final_settling_pass_then_skips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-11T23:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2))
    for day in range(1, 11):
        repo.add_day_rows(f"2026-01-{day:02d}", count=100, base_value=10.0)

    run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert repo.psi_row_for_window_end("2026-01-10")["cur_count"] == 200

    # Data arrives just before boundary, then scheduler is offline for 5 days.
    repo.add_day_rows("2026-01-10", count=100, base_value=50.0, start_hour=23)
    repo.reset_counters()
    clock.set("2026-01-17T00:00:00Z")
    _force_drift_due(repo, clock)
    settling_run = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert settling_run.models == 1
    assert repo.psi_row_for_window_end("2026-01-10")["cur_count"] == 300

    # Immediately following run skips with zero source scans.
    repo.reset_counters()
    clock.set("2026-01-17T01:00:00Z")
    _force_drift_due(repo, clock)
    skipped = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert skipped.models == 0
    assert skipped.results[0].status == "skipped"
    assert repo.frame_load_calls == []
    assert repo.existing_window_key_calls == 1


def test_multiple_provisional_refreshes_followed_by_exact_boundary_settlement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-10T06:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2))
    for day in range(1, 10):
        repo.add_day_rows(f"2026-01-{day:02d}", count=100, base_value=10.0)
    repo.add_day_rows("2026-01-10", count=40, base_value=10.0, start_hour=1)

    run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert repo.psi_row_for_window_end("2026-01-10")["cur_count"] == 140

    provisional_steps = [
        ("2026-01-10T18:00:00Z", 30, 170),
        ("2026-01-11T12:00:00Z", 30, 200),
        ("2026-01-11T23:50:00Z", 50, 250),
    ]
    for timestamp, added_rows, expected_count in provisional_steps:
        repo.add_day_rows("2026-01-10", count=added_rows, base_value=12.0, start_hour=20)
        clock.set(timestamp)
        _force_drift_due(repo, clock)
        provisional = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]
        assert provisional.models == 1
        assert repo.psi_row_for_window_end("2026-01-10")["cur_count"] == expected_count

    # Final pre-boundary batch is captured at the exact boundary timestamp, then settles.
    repo.add_day_rows("2026-01-10", count=50, base_value=20.0, start_hour=23)
    clock.set("2026-01-12T00:00:00Z")
    _force_drift_due(repo, clock)
    confirmed = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]
    assert confirmed.models == 1
    assert repo.psi_row_for_window_end("2026-01-10")["cur_count"] == 300

    repo.reset_counters()
    clock.set("2026-01-12T01:00:00Z")
    _force_drift_due(repo, clock)
    skipped = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]
    assert skipped.models == 0
    assert repo.frame_load_calls == []


def test_pure_interior_gap_heal_preserves_opened_incident_history_for_deleted_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-12T12:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2, max_comparison_days=30))
    for day in range(1, 9):
        repo.add_day_rows(f"2026-01-{day:02d}", count=40, base_value=10.0)
    for day in (9, 10):
        repo.add_day_rows(f"2026-01-{day:02d}", count=40, base_value=80.0)

    run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]

    def _psi_events() -> list[tuple[str, str]]:
        return [
            (str(row["window_end"]), str(row["event_type"]))
            for row in sorted(
                repo.incident_history_rows,
                key=lambda item: (str(item["window_end"]), str(item["observed_at"])),
            )
            if str(row["metric_name"]) == "psi"
        ]

    assert _psi_events() == [("2026-01-09", "opened"), ("2026-01-10", "ongoing")]
    original_incidents = [dict(row) for row in repo.incident_rows]

    # Delete window metadata for 2026-01-09 (the window that opened the incident).
    jan9_window_id = next(
        window_id
        for window_id, row in repo.window_rows.items()
        if str(row["window_end"]) == "2026-01-09"
    )
    del repo.window_rows[jan9_window_id]

    clock.set("2026-01-15T12:00:00Z")
    _force_drift_due(repo, clock)
    healed = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert healed.models == 1
    assert "2026-01-09" in repo.persisted_window_ends()
    assert _psi_events() == [("2026-01-09", "opened"), ("2026-01-10", "ongoing")]
    assert repo.incident_rows == original_incidents


def test_mixed_interior_gap_and_provisional_rescore_avoids_duplicate_opened_and_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-11T01:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2, max_comparison_days=30))
    for day in range(1, 9):
        repo.add_day_rows(f"2026-01-{day:02d}", count=40, base_value=10.0)
    repo.add_day_rows("2026-01-09", count=40, base_value=80.0)

    # Bootstrap after 2026-01-09 has settled (boundary 2026-01-11T00:00Z).
    run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]

    def _psi_events() -> list[tuple[str, str]]:
        return [
            (str(row["window_end"]), str(row["event_type"]))
            for row in sorted(
                repo.incident_history_rows,
                key=lambda item: (str(item["window_end"]), str(item["observed_at"])),
            )
            if str(row["metric_name"]) == "psi"
        ]

    assert _psi_events() == [("2026-01-09", "opened")]

    # Add provisional drifting 2026-01-10 and score it on 2026-01-11T06:00Z.
    repo.add_day_rows("2026-01-10", count=40, base_value=80.0, start_hour=4)
    clock.set("2026-01-11T06:00:00Z")
    _force_drift_due(repo, clock)
    run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]
    assert _psi_events() == [("2026-01-09", "opened"), ("2026-01-10", "ongoing")]

    # Delete settled interior window 2026-01-06 while 2026-01-10 is still provisional.
    jan6_window_id = next(
        window_id
        for window_id, row in repo.window_rows.items()
        if str(row["window_end"]) == "2026-01-06"
    )
    del repo.window_rows[jan6_window_id]
    repo.add_day_rows("2026-01-10", count=20, base_value=80.0, start_hour=10)

    clock.set("2026-01-11T12:00:00Z")
    _force_drift_due(repo, clock)
    mixed_run = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert mixed_run.models == 1
    assert "2026-01-06" in repo.persisted_window_ends()
    assert _psi_events() == [("2026-01-09", "opened"), ("2026-01-10", "ongoing")]
    assert any(
        str(row["metric_name"]) == "psi" and str(row["window_end"]) == "2026-01-10"
        for row in repo.incident_rows
    )

    # Repeating provisional refresh remains idempotent with no duplicate opened events.
    clock.set("2026-01-11T18:00:00Z")
    _force_drift_due(repo, clock)
    replay = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert replay.models == 1
    assert _psi_events() == [("2026-01-09", "opened"), ("2026-01-10", "ongoing")]


def test_mixed_interior_gap_and_provisional_false_alarm_still_clears_incident(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-11T01:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2, max_comparison_days=30))
    for day in range(1, 10):
        repo.add_day_rows(f"2026-01-{day:02d}", count=100, base_value=10.0)

    run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert repo.incident_rows == []
    assert repo.incident_history_rows == []

    # Morning skewed batch on provisional 2026-01-10 opens a false alarm.
    repo.add_day_values("2026-01-10", [19.0] * 100, start_hour=4)
    clock.set("2026-01-11T06:00:00Z")
    _force_drift_due(repo, clock)
    run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]
    assert repo.incident_rows
    assert any(str(row["window_end"]) == "2026-01-10" for row in repo.incident_history_rows)

    # Delete settled interior window 2026-01-06 and balance provisional 2026-01-10 back to healthy.
    jan6_window_id = next(
        window_id
        for window_id, row in repo.window_rows.items()
        if str(row["window_end"]) == "2026-01-06"
    )
    del repo.window_rows[jan6_window_id]
    balanced = [float(value) for value in range(10, 19) for _ in range(100)]
    repo.add_day_values("2026-01-10", balanced, start_hour=10)

    clock.set("2026-01-11T12:00:00Z")
    _force_drift_due(repo, clock)
    healed = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert healed.models == 1
    assert "2026-01-06" in repo.persisted_window_ends()
    assert repo.incident_rows == []
    assert repo.incident_history_rows == []


def test_is_window_settled_applies_arrival_window_only_to_recent_late_windows() -> None:
    # Recent late-arriving window (3 days old) waits settle_hours past first_created_at.
    assert (
        _is_window_settled(
            "2026-01-10",
            observed_at="2026-01-13T06:00:00+00:00",
            first_created_at="2026-01-13T06:00:00+00:00",
            now=pd.Timestamp("2026-01-13T18:00:00Z"),
            settle_hours=24,
        )
        is False
    )
    assert (
        _is_window_settled(
            "2026-01-10",
            observed_at="2026-01-13T18:00:00+00:00",
            first_created_at="2026-01-13T06:00:00+00:00",
            now=pd.Timestamp("2026-01-14T06:00:00Z"),
            settle_hours=24,
        )
        is False
    )
    assert (
        _is_window_settled(
            "2026-01-10",
            observed_at="2026-01-14T06:00:00+00:00",
            first_created_at="2026-01-13T06:00:00+00:00",
            now=pd.Timestamp("2026-01-14T06:00:00Z"),
            settle_hours=24,
        )
        is True
    )
    # Without observed_at, a late recent window stays unsettled until rescored past boundary.
    assert (
        _is_window_settled(
            "2026-01-10",
            observed_at=None,
            first_created_at="2026-01-13T06:00:00+00:00",
            now=pd.Timestamp("2026-01-14T12:00:00Z"),
            settle_hours=24,
        )
        is False
    )
    # Older historical window (> 7 days arrival lag) settles on event_boundary without waiting 24h.
    assert (
        _is_window_settled(
            "2026-01-01",
            observed_at="2026-01-13T06:00:00+00:00",
            first_created_at="2026-01-13T06:00:00+00:00",
            now=pd.Timestamp("2026-01-13T12:00:00Z"),
            settle_hours=24,
        )
        is True
    )
    # A lag=7d late arrival crossing midnight retains its full arrival-time settle window.
    assert (
        _is_window_settled(
            "2026-01-10",
            observed_at="2026-01-17T18:00:00+00:00",
            first_created_at="2026-01-17T18:00:00+00:00",
            now=pd.Timestamp("2026-01-18T06:00:00Z"),
            settle_hours=24,
        )
        is False
    )
    # A lag=2d late arrival remains unsettled after a 6-day outage until re-scored past boundary.
    assert (
        _is_window_settled(
            "2026-01-11",
            observed_at="2026-01-13T06:00:00+00:00",
            first_created_at="2026-01-13T06:00:00+00:00",
            now=pd.Timestamp("2026-01-19T12:00:00Z"),
            settle_hours=24,
        )
        is False
    )


@pytest.mark.parametrize("n_days", [1, 7])
@pytest.mark.parametrize("lag_days", [1, 2, 3])
def test_late_multi_batch_arrival_settles_with_zero_partial_windows(
    monkeypatch: pytest.MonkeyPatch,
    n_days: int,
    lag_days: int,
) -> None:
    bootstrap_day = date(2026, 1, 24) + timedelta(days=lag_days)
    clock = _SimulatedClock(f"{bootstrap_day.isoformat()}T18:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=n_days, drift_cadence_preset="6h"))
    for offset in range(24):
        day_iso = (date(2026, 1, 1) + timedelta(days=offset)).isoformat()
        repo.add_day_rows(day_iso, count=100, base_value=10.0)

    bootstrap = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert bootstrap.models == 1

    bootstrap_observed_by_end = {
        str(row["window_end"]): str(row["source_observed_at"]) for row in repo.window_rows.values()
    }
    historical_old_ends = sorted(
        window_end for window_end in bootstrap_observed_by_end if window_end <= "2026-01-16"
    )
    assert historical_old_ends

    new_event_days = {date(2026, 1, 25) + timedelta(days=offset) for offset in range(4)}
    sim_start = date(2026, 1, 25) + timedelta(days=lag_days)
    sim_end = date(2026, 1, 28) + timedelta(days=lag_days + 2)
    expected_first_created: dict[str, str] = {}
    last_batch = bootstrap

    for offset in range((sim_end - sim_start).days + 1):
        arrival_day = sim_start + timedelta(days=offset)
        event_day = arrival_day - timedelta(days=lag_days)

        clock.set(f"{arrival_day.isoformat()}T00:00:00Z")
        last_batch = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

        if event_day in new_event_days:
            repo.add_day_rows(event_day.isoformat(), count=50, base_value=10.0, start_hour=2)

        clock.set(f"{arrival_day.isoformat()}T06:00:00Z")
        last_batch = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]
        if event_day in new_event_days:
            first_created = f"{arrival_day.isoformat()}T06:00:00+00:00"
            expected_first_created[event_day.isoformat()] = first_created
            assert last_batch.models == 1

        clock.set(f"{arrival_day.isoformat()}T12:00:00Z")
        last_batch = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

        if event_day in new_event_days:
            repo.add_day_rows(event_day.isoformat(), count=50, base_value=80.0, start_hour=14)

        clock.set(f"{arrival_day.isoformat()}T18:00:00Z")
        last_batch = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]
        if event_day in new_event_days:
            assert last_batch.models == 1
            assert repo.daily_quality_rows[event_day.isoformat()]["row_count"] == 100

    # All newly arrived days settle with both batches reflected (zero partial windows).
    partial_windows = [
        day.isoformat()
        for day in sorted(new_event_days)
        if repo.psi_row_for_window_end(day.isoformat())["cur_count"] != n_days * 100
    ]
    assert partial_windows == []

    for day in sorted(new_event_days):
        day_iso = day.isoformat()
        assert repo.daily_quality_rows[day_iso]["row_count"] == 100
        psi_row = repo.psi_row_for_window_end(day_iso)
        assert psi_row["cur_count"] == n_days * 100
        assert float(psi_row["cur_mean"]) > 18.0
        window_row = next(
            row for row in repo.window_rows.values() if str(row["window_end"]) == day_iso
        )
        assert window_row["created_at"] == expected_first_created[day_iso]
        created_ts = pd.Timestamp(str(window_row["created_at"]))
        observed_ts = pd.Timestamp(str(window_row["source_observed_at"]))
        assert observed_ts > created_ts
        if lag_days >= 2:
            assert observed_ts >= created_ts + timedelta(hours=24)

    assert float(repo.psi_row_for_window_end("2026-01-25")["metric_value"]) > 0.02

    # Historical bootstrap windows (> 7 days old) are never re-scored.
    for window_end in historical_old_ends:
        window_row = next(
            row for row in repo.window_rows.values() if str(row["window_end"]) == window_end
        )
        assert str(window_row["source_observed_at"]) == bootstrap_observed_by_end[window_end]

    # Once all late windows settle, trailing unchanged ticks skip cleanly.
    assert last_batch.models == 0
    assert last_batch.results[0].status == "skipped"


def test_gap_healing_with_trailing_due_windows_preserves_operator_acknowledgement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-12T12:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2, max_comparison_days=30))
    for day in range(1, 9):
        repo.add_day_rows(f"2026-01-{day:02d}", count=40, base_value=10.0)
    for day in (9, 10):
        repo.add_day_rows(f"2026-01-{day:02d}", count=40, base_value=80.0)

    bootstrap = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert bootstrap.models == 1

    def _psi_history() -> list[dict[str, object]]:
        return [
            row
            for row in sorted(
                repo.incident_history_rows,
                key=lambda item: (str(item["window_end"]), str(item["observed_at"])),
            )
            if str(row["metric_name"]) == "psi"
        ]

    def _open_episodes() -> dict[tuple[str, str, str], str]:
        opened_by_key: dict[tuple[str, str, str], str] = {}
        for row in repo.incident_history_rows:
            if str(row.get("event_type")) == "opened":
                key = incident_key(row)
                window_end = str(row.get("window_end") or "")[:10]
                if key not in opened_by_key or window_end > opened_by_key[key]:
                    opened_by_key[key] = window_end
        return {
            incident_key(row): opened_by_key.get(
                incident_key(row), str(row.get("window_end") or "")[:10]
            )
            for row in repo.incident_rows
            if str(row.get("status") or "open") == "open"
        }

    psi_key = (repo.config.model_key, "amount", "psi")
    assert [(str(r["window_end"]), str(r["event_type"])) for r in _psi_history()] == [
        ("2026-01-09", "opened"),
        ("2026-01-10", "ongoing"),
    ]
    assert _open_episodes()[psi_key] == "2026-01-09"

    actions = [
        {
            "action_id": "ack-1",
            "model_key": repo.config.model_key,
            "feature_name": "amount",
            "metric_name": "psi",
            "episode_window_end": "2026-01-09",
            "action": ACTION_ACKNOWLEDGE,
            "actor": "oncall@example.com",
            "assignee": "",
            "note": "",
            "created_at": "2026-01-12T13:00:00+00:00",
        }
    ]
    triage_before = build_triage_state(actions, _open_episodes())
    assert triage_before[psi_key].acknowledged is True
    assert triage_before[psi_key].acknowledged_by == "oncall@example.com"

    # Delete an older interior window (before drift opened) while trailing drifting windows are due.
    gap_window_id = next(
        window_id
        for window_id, row in repo.window_rows.items()
        if str(row["window_end"]) == "2026-01-06"
    )
    del repo.window_rows[gap_window_id]
    repo.add_day_rows("2026-01-11", count=40, base_value=80.0)
    repo.add_day_rows("2026-01-12", count=40, base_value=150.0)

    clock.set("2026-01-14T12:00:00Z")
    _force_drift_due(repo, clock)
    healed = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]

    assert healed.models == 1
    assert "2026-01-06" in repo.persisted_window_ends()

    psi_events = _psi_history()
    opened_events = [row for row in psi_events if str(row["event_type"]) == "opened"]
    assert len(opened_events) == 1
    assert str(opened_events[0]["window_end"]) == "2026-01-09"
    assert [(str(r["window_end"]), str(r["event_type"])) for r in psi_events] == [
        ("2026-01-09", "opened"),
        ("2026-01-10", "ongoing"),
        ("2026-01-11", "ongoing"),
        ("2026-01-12", "ongoing"),
    ]

    triage_after = build_triage_state(actions, _open_episodes())
    assert triage_after[psi_key].acknowledged is True
    assert triage_after[psi_key].acknowledged_by == "oncall@example.com"


def test_late_arrival_batch_1_survives_six_day_outage_and_captures_batch_2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-12T18:00:00Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2, drift_cadence_preset="6h"))
    for day in range(1, 11):
        repo.add_day_rows(f"2026-01-{day:02d}", count=100, base_value=10.0)

    bootstrap = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert bootstrap.models == 1

    # Batch 1 for 2026-01-11 arrives at lag=2 days and is scored on the 06:00 UTC tick.
    repo.add_day_rows("2026-01-11", count=50, base_value=10.0, start_hour=2)
    clock.set("2026-01-13T06:00:00Z")
    first_pass = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]
    assert first_pass.models == 1
    assert repo.daily_quality_rows["2026-01-11"]["row_count"] == 50
    assert repo.psi_row_for_window_end("2026-01-11")["cur_count"] == 150

    # Batch 2 arrives later the same day, followed by a 6-day scheduler outage.
    repo.add_day_rows("2026-01-11", count=50, base_value=80.0, start_hour=14)
    clock.set("2026-01-19T12:00:00Z")
    post_outage = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]
    assert post_outage.models == 1
    assert repo.daily_quality_rows["2026-01-11"]["row_count"] == 100
    psi_row = repo.psi_row_for_window_end("2026-01-11")
    assert psi_row["cur_count"] == 200
    assert float(psi_row["cur_mean"]) > 25.0

    window_row = next(
        row for row in repo.window_rows.values() if str(row["window_end"]) == "2026-01-11"
    )
    assert window_row["created_at"] == "2026-01-13T06:00:00+00:00"
    assert window_row["source_observed_at"] == "2026-01-19T12:00:00+00:00"

    # Subsequent tick skips cleanly once the post-arrival settling pass has completed.
    clock.set("2026-01-19T18:00:00Z")
    after_settle = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]
    assert after_settle.models == 0
    assert after_settle.results[0].status == "skipped"


def test_same_second_rescore_preserves_microsecond_created_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _SimulatedClock("2026-01-06T12:00:00.400000Z")
    monkeypatch.setattr(refresh_runner_module, "_utc_now", clock.now)

    repo = _SimulationRepository(_rolling_config(n_days=2))
    for day in range(1, 7):
        repo.add_day_rows(f"2026-01-{day:02d}", count=40, base_value=10.0)

    bootstrap = run_refresh_cycle(repo, scope="bootstrap")  # type: ignore[arg-type]
    assert bootstrap.models == 1
    expected_created = "2026-01-06T12:00:00.400000+00:00"
    assert all(row["created_at"] == expected_created for row in repo.window_rows.values())

    # Re-score unsettled trailing windows within the same wall-clock second.
    repo.add_day_rows("2026-01-06", count=20, base_value=20.0, start_hour=12)
    clock.set("2026-01-06T12:00:00.800000Z")
    _force_drift_due(repo, clock)
    rescore = run_refresh_cycle(repo, scope="drift_quality")  # type: ignore[arg-type]
    assert rescore.models == 1

    by_end = {str(row["window_end"]): row for row in repo.window_rows.values()}
    assert by_end["2026-01-04"]["created_at"] == expected_created
    assert by_end["2026-01-05"]["created_at"] == expected_created
    assert by_end["2026-01-06"]["created_at"] == expected_created
    assert by_end["2026-01-04"]["source_observed_at"] == expected_created
    assert by_end["2026-01-05"]["source_observed_at"] == "2026-01-06T12:00:00.800000+00:00"
    assert by_end["2026-01-06"]["source_observed_at"] == "2026-01-06T12:00:00.800000+00:00"
    timestamps = repo.get_existing_window_timestamps(repo.config.model_key)
    assert _bootstrap_cohort_created_timestamp(timestamps) == pd.Timestamp(expected_created)
