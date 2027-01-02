from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pandas as pd
import psycopg
import pytest
from databricks import sdk

from model_landscape import callbacks as callbacks_module
from model_landscape.config import Settings
from model_landscape.domain.models import InferenceContract, MonitorConfig
from model_landscape.services import control_plane as control_plane_module
from model_landscape.services.control_plane import ControlPlaneRepository, _build_read_model
from model_landscape.services.lakebase import (
    CREDENTIAL_TTL_SECONDS,
    LakebaseConnection,
    LakebaseReadModel,
    _lakebase_registry_key,
    close_all_lakebase_connections,
    get_lakebase_connection,
    reset_lakebase_cache,
)
from model_landscape.services.table_names import TableNames


@pytest.fixture(autouse=True)
def _clean_lakebase_registry():
    reset_lakebase_cache()
    yield
    reset_lakebase_cache()


class FakeLakebaseConnection:
    def __init__(self) -> None:
        self.configured = True
        self.executed: list[tuple[str, tuple]] = []
        self.executed_many: list[tuple[str, list[tuple]]] = []

    def execute(self, sql: str, params: tuple = ()) -> None:
        self.executed.append((sql, params))

    def execute_many(self, sql: str, rows: list[tuple]) -> None:
        self.executed_many.append((sql, rows))

    def query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        del sql, params
        return pd.DataFrame()


def _sample_config(model_key: str = "payments_risk_v1") -> MonitorConfig:
    return MonitorConfig(
        model_key=model_key,
        display_name="Payments Risk",
        source_table="catalog.schema.inference_logs",
        contract=InferenceContract(
            timestamp_col="event_ts",
            model_id_col="model_id",
            prediction_col="prediction",
            feature_columns=("amount",),
        ),
    )


def _sample_summary(model_key: str = "payments_risk_v1", max_psi: float = 0.42) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model_key": model_key,
                "display_name": "Payments Risk",
                "max_psi": max_psi,
                "feature_count": 1,
                "latest_window_end": "2026-01-21",
                "total_rows": 500,
                "latest_data_date": "2026-01-21",
                "last_refresh_at": "2026-01-21T12:00:00+00:00",
                "open_incident_count": 0,
            }
        ]
    )


def _sample_incidents(model_key: str = "payments_risk_v1") -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model_key": model_key,
                "feature_name": "amount",
                "metric_name": "psi",
                "severity": "critical",
                "metric_value": 0.42,
                "window_end": "2026-01-21",
                "observed_at": "2026-01-21T12:00:00+00:00",
            }
        ]
    )


class _AuthError(RuntimeError):
    def __init__(self, message: str, *, sqlstate: str = "28P01") -> None:
        super().__init__(message)
        self.sqlstate = sqlstate


class _MissingRelationError(RuntimeError):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.sqlstate = "42P01"


class _MissingColumnError(RuntimeError):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.sqlstate = "42703"


class _TrackedPsycopgCursor:
    def __init__(self, conn: _TrackedPsycopgConnection) -> None:
        self._conn = conn
        self.description = None
        self._rows: list[tuple] = []

    def __enter__(self) -> _TrackedPsycopgCursor:
        return self

    def __exit__(self, *exc) -> None:
        return None

    def execute(self, sql: str, params: tuple = ()) -> None:
        self._conn.record_operation("execute", sql, params)
        if self._conn.execute_hook is not None:
            result = self._conn.execute_hook(self, sql, params)
            if result is not None:
                columns, rows = result
                self.description = [SimpleNamespace(name=col) for col in columns]
                self._rows = list(rows)
                return
        self.description = [SimpleNamespace(name="val")]
        self._rows = [(1,)]

    def executemany(self, sql: str, rows: list[tuple]) -> None:
        self._conn.record_operation("executemany", sql, rows)
        if self._conn.executemany_hook is not None:
            self._conn.executemany_hook(self, sql, rows)

    def fetchall(self) -> list[tuple]:
        return list(self._rows)


class _TrackedPsycopgConnection:
    def __init__(
        self,
        *,
        conn_id: int,
        autocommit: bool = True,
        execute_hook=None,
        executemany_hook=None,
    ) -> None:
        self.conn_id = conn_id
        self.autocommit = autocommit
        self.execute_hook = execute_hook
        self.executemany_hook = executemany_hook
        self.closed = False
        self.broken = False
        self.close_count = 0
        self.commits = 0
        self.rollbacks = 0
        self.operations: list[tuple[str, bool, str, object]] = []
        self._lock = threading.Lock()
        self.active_users = 0
        self.max_concurrent_users = 0

    def record_operation(self, kind: str, sql: str, payload: object) -> None:
        with self._lock:
            self.active_users += 1
            self.max_concurrent_users = max(self.max_concurrent_users, self.active_users)
            self.operations.append((kind, self.autocommit, sql, payload))
            self.active_users -= 1

    def cursor(self) -> _TrackedPsycopgCursor:
        assert not self.closed, "cannot open cursor on closed connection"
        return _TrackedPsycopgCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1

    def close(self) -> None:
        self.closed = True
        self.close_count += 1


class _TransactionalProjectionStore:
    """In-memory PostgreSQL-like store that isolates writes until commit()."""

    def __init__(self, *, fail_on_sql_substring: str | None = None) -> None:
        self.fail_on_sql_substring = fail_on_sql_substring
        self.committed: dict[str, dict[tuple, tuple]] = {
            "monitor_inventory": {},
            "monitor_summary": {},
            "open_incidents": {},
            "projection_metadata": {},
        }
        self.metadata_table_missing = False
        self.metadata_legacy_columns = False
        self.inventory_table_missing = False
        self.connections: list[_TransactionalFakeConnection] = []
        self._store_lock = threading.RLock()
        self._row_lock = threading.RLock()
        self.on_sql = None

    def connect(self, **_kwargs) -> _TransactionalFakeConnection:
        with self._store_lock:
            conn = _TransactionalFakeConnection(self, conn_id=len(self.connections) + 1)
            self.connections.append(conn)
            return conn


class _TransactionalFakeCursor:
    def __init__(self, conn: _TransactionalFakeConnection) -> None:
        self._conn = conn
        self.description = None
        self._rows: list[tuple] = []

    def __enter__(self) -> _TransactionalFakeCursor:
        return self

    def __exit__(self, *exc) -> None:
        return None

    def execute(self, sql: str, params: tuple = ()) -> None:
        self._conn.execute_sql(self, sql, params)

    def executemany(self, sql: str, rows: list[tuple]) -> None:
        for row in rows:
            self._conn.execute_sql(self, sql, row)

    def fetchall(self) -> list[tuple]:
        return list(self._rows)


class _TransactionalFakeConnection:
    def __init__(self, store: _TransactionalProjectionStore, *, conn_id: int) -> None:
        self._store = store
        self.conn_id = conn_id
        self.autocommit = True
        self.closed = False
        self.broken = False
        self.commits = 0
        self.rollbacks = 0
        self.seen_autocommit_modes: list[bool] = []
        self._pending: dict[str, dict[tuple, tuple]] | None = None
        self._holds_row_lock = False

    def _release_row_lock(self) -> None:
        if self._holds_row_lock:
            self._holds_row_lock = False
            self._store._row_lock.release()

    def _active_tables(self) -> dict[str, dict[tuple, tuple]]:
        if self.autocommit:
            return self._store.committed
        if self._pending is None:
            with self._store._store_lock:
                self._pending = {name: dict(rows) for name, rows in self._store.committed.items()}
        return self._pending

    def execute_sql(self, cursor: _TransactionalFakeCursor, sql: str, params: tuple) -> None:
        self.seen_autocommit_modes.append(self.autocommit)
        normalized = " ".join(sql.split())
        if callable(self._store.on_sql):
            self._store.on_sql(normalized, params)
        if self._store.fail_on_sql_substring and self._store.fail_on_sql_substring in normalized:
            raise RuntimeError(f"simulated failure on {self._store.fail_on_sql_substring}")

        if normalized.startswith(("CREATE SCHEMA", "CREATE TABLE", "ALTER TABLE")):
            return

        if 'UPDATE "model_landscape_ui"."projection_metadata"' in normalized:
            with self._store._store_lock:
                tables = self._active_tables()
                if len(params) == 4:
                    sync_status, last_error, projection_name, max_watermark_us = params
                else:
                    sync_status, last_error, projection_name = params
                    max_watermark_us = None
                existing = tables["projection_metadata"].get((projection_name,))
                if existing is not None:
                    if max_watermark_us is not None and int(existing[6]) > int(max_watermark_us):
                        return
                    updated = list(existing)
                    while len(updated) < 9:
                        updated.append("")
                    updated[7] = sync_status
                    updated[8] = last_error
                    tables["projection_metadata"][(projection_name,)] = tuple(updated)
            return

        if 'INSERT INTO "model_landscape_ui"."projection_metadata"' in normalized:
            if "ON CONFLICT (projection_name) DO NOTHING" in normalized:
                if not self.autocommit and not self._holds_row_lock:
                    self._store._row_lock.acquire()
                    self._holds_row_lock = True
                    with self._store._store_lock:
                        self._pending = {
                            name: dict(rows) for name, rows in self._store.committed.items()
                        }
                with self._store._store_lock:
                    tables = self._active_tables()
                    if (params[0],) not in tables["projection_metadata"]:
                        tables["projection_metadata"][(params[0],)] = params
                return
            with self._store._store_lock:
                tables = self._active_tables()
                existing = tables["projection_metadata"].get((params[0],))
                if (
                    existing is not None
                    and "source_watermark_us <= EXCLUDED.source_watermark_us" in normalized
                ):
                    existing_status = str(existing[7]).strip().lower()
                    if existing_status != "initializing" and int(existing[6]) > int(params[6]):
                        return
                tables["projection_metadata"][(params[0],)] = params
            return

        if 'FROM "model_landscape_ui"."projection_metadata"' in normalized:
            if self._store.metadata_table_missing:
                raise _MissingRelationError(
                    'relation "model_landscape_ui"."projection_metadata" does not exist'
                )
            if "FOR UPDATE" in normalized and not self.autocommit and not self._holds_row_lock:
                with self._store._store_lock:
                    row_key = (params[0],)
                    active_meta = self._active_tables()["projection_metadata"]
                    committed_meta = self._store.committed["projection_metadata"]
                    row_exists = row_key in active_meta or row_key in committed_meta
                if row_exists:
                    self._store._row_lock.acquire()
                    self._holds_row_lock = True
                    with self._store._store_lock:
                        self._pending = {
                            name: dict(rows) for name, rows in self._store.committed.items()
                        }
            with self._store._store_lock:
                tables = self._active_tables()
                row = tables["projection_metadata"].get((params[0],))
            if "FOR UPDATE" in normalized:
                cursor.description = [
                    SimpleNamespace(name=col)
                    for col in ("source_watermark_us", "source_revision", "sync_status")
                ]
                cursor._rows = [(row[6], row[5], row[7])] if row is not None else []
                return
            if "source_revision" in normalized:
                if self._store.metadata_legacy_columns:
                    raise _MissingColumnError('column "source_revision" does not exist')
                cursor.description = [
                    SimpleNamespace(name=col)
                    for col in (
                        "projection_name",
                        "last_synced_at",
                        "sync_generation",
                        "monitor_count",
                        "incident_count",
                        "source_revision",
                        "source_watermark_us",
                        "sync_status",
                        "last_error",
                    )
                ]
                cursor._rows = [row] if row is not None else []
                return
            if "sync_generation" in normalized:
                cursor.description = [
                    SimpleNamespace(name=col)
                    for col in (
                        "projection_name",
                        "last_synced_at",
                        "sync_generation",
                        "monitor_count",
                        "incident_count",
                    )
                ]
                cursor._rows = [row[:5]] if row is not None else []
                return
            cursor.description = [SimpleNamespace(name="synced")]
            cursor._rows = [(1,)] if row is not None else []
            return

        with self._store._store_lock:
            tables = self._active_tables()
            if 'INSERT INTO "model_landscape_ui"."monitor_inventory"' in normalized:
                tables["monitor_inventory"][(params[0],)] = params
                return
            if 'INSERT INTO "model_landscape_ui"."monitor_summary"' in normalized:
                tables["monitor_summary"][(params[0],)] = params
                return
            if 'INSERT INTO "model_landscape_ui"."open_incidents"' in normalized:
                tables["open_incidents"][(params[0], params[1], params[2])] = params
                return

            if 'DELETE FROM "model_landscape_ui"."monitor_inventory"' in normalized:
                if "WHERE updated_at <> %s" in normalized:
                    cutoff = params[0]
                    tables["monitor_inventory"] = {
                        k: v for k, v in tables["monitor_inventory"].items() if v[-1] == cutoff
                    }
                else:
                    tables["monitor_inventory"] = {}
                return
            if 'DELETE FROM "model_landscape_ui"."monitor_summary"' in normalized:
                if "WHERE updated_at <> %s" in normalized:
                    cutoff = params[0]
                    tables["monitor_summary"] = {
                        k: v for k, v in tables["monitor_summary"].items() if v[-1] == cutoff
                    }
                else:
                    tables["monitor_summary"] = {}
                return
            if 'DELETE FROM "model_landscape_ui"."open_incidents"' in normalized:
                if "WHERE updated_at <> %s" in normalized:
                    cutoff = params[0]
                    tables["open_incidents"] = {
                        k: v for k, v in tables["open_incidents"].items() if v[-1] == cutoff
                    }
                else:
                    tables["open_incidents"] = {}
                return

            if 'FROM "model_landscape_ui"."monitor_inventory"' in normalized:
                if self._store.inventory_table_missing:
                    raise _MissingRelationError(
                        'relation "model_landscape_ui"."monitor_inventory" does not exist'
                    )
                cursor.description = [SimpleNamespace(name="present")]
                cursor._rows = [(1,)] if tables["monitor_inventory"] else []
                return
            if 'FROM "model_landscape_ui"."monitor_summary"' in normalized:
                cursor.description = [
                    SimpleNamespace(name=col)
                    for col in (
                        "model_key",
                        "display_name",
                        "max_psi",
                        "feature_count",
                        "latest_window_end",
                        "total_rows",
                        "latest_data_date",
                        "last_refresh_at",
                        "open_incident_count",
                    )
                ]
                cursor._rows = [row[:-1] for row in tables["monitor_summary"].values()]
                return
            if 'FROM "model_landscape_ui"."open_incidents"' in normalized:
                cursor.description = [
                    SimpleNamespace(name=col)
                    for col in (
                        "model_key",
                        "feature_name",
                        "metric_name",
                        "severity",
                        "metric_value",
                        "window_end",
                        "observed_at",
                    )
                ]
                cursor._rows = [row[:-1] for row in tables["open_incidents"].values()]
                return
        raise AssertionError(f"Unexpected SQL in fake store: {normalized}")

    def cursor(self) -> _TransactionalFakeCursor:
        return _TransactionalFakeCursor(self)

    def commit(self) -> None:
        self.commits += 1
        try:
            if self._pending is not None:
                with self._store._store_lock:
                    self._store.committed = {
                        name: dict(rows) for name, rows in self._pending.items()
                    }
                    self._pending = None
        finally:
            self._release_row_lock()

    def rollback(self) -> None:
        self.rollbacks += 1
        self._pending = None
        self._release_row_lock()

    def close(self) -> None:
        self.closed = True
        self._release_row_lock()


def test_replace_dashboard_projection_uses_upserts_before_pruning() -> None:
    connection = FakeLakebaseConnection()
    read_model = LakebaseReadModel(connection=connection, schema="model_landscape_ui")
    config = _sample_config()

    applied = read_model.replace_dashboard_projection(
        configs=[config],
        summary=_sample_summary(),
        incidents=pd.DataFrame(),
    )

    assert applied is True
    inventory_insert = connection.executed_many[0][0]
    summary_insert = connection.executed_many[1][0]
    assert "ON CONFLICT (model_key) DO UPDATE" in inventory_insert
    assert "ON CONFLICT (model_key) DO UPDATE" in summary_insert
    alter_prefix = 'ALTER TABLE "model_landscape_ui"."projection_metadata" ADD COLUMN IF NOT EXISTS'
    for column_name in ("source_revision", "source_watermark_us", "sync_status", "last_error"):
        assert any(alter_prefix in sql and column_name in sql for sql, _ in connection.executed)
    assert any(
        'DELETE FROM "model_landscape_ui"."monitor_inventory" WHERE updated_at <> %s' in sql
        for sql, _ in connection.executed
    )
    assert any(
        'DELETE FROM "model_landscape_ui"."monitor_summary" WHERE updated_at <> %s' in sql
        for sql, _ in connection.executed
    )
    assert any(
        'INSERT INTO "model_landscape_ui"."projection_metadata"' in sql
        and "source_revision" in sql
        and "source_watermark_us" in sql
        and "sync_status" in sql
        for sql, _ in connection.executed
    )


def test_lakebase_caches_host_user_and_credentials_within_ttl(monkeypatch) -> None:
    clock_now = [1000.0]
    sdk_counts = {"client": 0, "host": 0, "user": 0, "token": 0}
    tokens = iter(["tok-1", "tok-2"])
    connect_calls: list[dict[str, object]] = []
    opened: list[_TrackedPsycopgConnection] = []

    class _FakeWorkspaceClient:
        def __init__(self) -> None:
            sdk_counts["client"] += 1
            self.database = self
            self.current_user = self

        def get_database_instance(self, name: str):
            assert name == "lb-instance"
            sdk_counts["host"] += 1
            return SimpleNamespace(read_write_dns="lb.example.internal", read_only_dns="")

        def me(self):
            sdk_counts["user"] += 1
            return SimpleNamespace(user_name="sp-app")

        def generate_database_credential(self, instance_names: list[str]):
            assert instance_names == ["lb-instance"]
            sdk_counts["token"] += 1
            return SimpleNamespace(token=next(tokens))

    def fake_connect(**kwargs):
        connect_calls.append(dict(kwargs))
        conn = _TrackedPsycopgConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    monkeypatch.setattr(sdk, "WorkspaceClient", _FakeWorkspaceClient)
    monkeypatch.setattr(psycopg, "connect", fake_connect)

    connection = LakebaseConnection(
        instance_name="lb-instance",
        database_name="obs_db",
        clock=lambda: clock_now[0],
    )

    for _ in range(15):
        frame = connection.query("SELECT 1")
        assert len(frame) == 1

    # 15 queries reuse 1 pooled connection and issue only 1 WorkspaceClient resolution batch.
    assert len(opened) == 1
    assert sdk_counts == {"client": 1, "host": 1, "user": 1, "token": 1}
    assert connect_calls[0]["password"] == "tok-1"

    # Closing the pool forces a new connection, but cached host/user/token stay valid within TTL.
    connection.close()
    assert opened[0].closed is True
    clock_now[0] += CREDENTIAL_TTL_SECONDS - 10.0
    connection.query("SELECT 2")

    assert len(opened) == 2
    assert sdk_counts == {"client": 1, "host": 1, "user": 1, "token": 1}
    assert connect_calls[1]["password"] == "tok-1"

    # Advancing past TTL refreshes host/user/token from the SDK on the next new connection.
    connection.close()
    clock_now[0] += 20.0
    connection.query("SELECT 3")

    assert len(opened) == 3
    assert sdk_counts == {"client": 2, "host": 2, "user": 2, "token": 2}
    assert connect_calls[2]["password"] == "tok-2"
    connection.close()


def test_lakebase_invalidates_cached_credential_and_reconnects_on_auth_failure(monkeypatch) -> None:
    clock_now = [500.0]
    tokens = iter(["tok-stale", "tok-fresh"])
    token_rpc_count = [0]
    connect_passwords: list[str] = []
    accept_only = ["tok-stale"]

    class _FakeWorkspaceClient:
        def __init__(self) -> None:
            self.database = self
            self.current_user = self

        def get_database_instance(self, name: str):
            del name
            return SimpleNamespace(read_write_dns="lb.example.internal", read_only_dns="")

        def me(self):
            return SimpleNamespace(user_name="sp-app")

        def generate_database_credential(self, instance_names: list[str]):
            del instance_names
            token_rpc_count[0] += 1
            return SimpleNamespace(token=next(tokens))

    def fake_connect(**kwargs):
        password = str(kwargs.get("password") or "")
        connect_passwords.append(password)
        if password != accept_only[0]:
            raise _AuthError("FATAL: password authentication failed for user sp-app")
        return _TrackedPsycopgConnection(conn_id=len(connect_passwords))

    monkeypatch.setattr(sdk, "WorkspaceClient", _FakeWorkspaceClient)
    monkeypatch.setattr(psycopg, "connect", fake_connect)

    connection = LakebaseConnection(
        instance_name="lb-instance",
        database_name="obs_db",
        clock=lambda: clock_now[0],
    )
    assert len(connection.query("SELECT 1")) == 1
    assert token_rpc_count[0] == 1

    # Simulate early token rotation on the server before TTL expires.
    connection.close()
    accept_only[0] = "tok-fresh"
    clock_now[0] += 60.0

    frame = connection.query("SELECT 2")

    assert len(frame) == 1
    assert connect_passwords == ["tok-stale", "tok-stale", "tok-fresh"]
    assert token_rpc_count[0] == 2

    # Subsequent connection within TTL reuses the refreshed token without another SDK RPC.
    connection.close()
    assert len(connection.query("SELECT 3")) == 1
    assert connect_passwords == ["tok-stale", "tok-stale", "tok-fresh", "tok-fresh"]
    assert token_rpc_count[0] == 2
    connection.close()


def test_lakebase_bounded_connection_pool_concurrency_timeout_and_close(monkeypatch) -> None:
    opened: list[_TrackedPsycopgConnection] = []
    opened_lock = threading.Lock()
    active_global = 0
    max_active_global = 0
    active_per_conn: dict[int, int] = {}
    violations: list[int] = []

    def slow_hook(_cursor, sql: str, _params):
        nonlocal active_global, max_active_global
        conn_id = _cursor._conn.conn_id
        with opened_lock:
            active_global += 1
            max_active_global = max(max_active_global, active_global)
            active_per_conn[conn_id] = active_per_conn.get(conn_id, 0) + 1
            if active_per_conn[conn_id] > 1:
                violations.append(conn_id)
        try:
            time.sleep(0.015)
            return (["val"], [(int(sql.split()[-1]),)])
        finally:
            with opened_lock:
                active_global -= 1
                active_per_conn[conn_id] -= 1

    def fake_connect(**_kwargs):
        with opened_lock:
            conn = _TrackedPsycopgConnection(conn_id=len(opened) + 1, execute_hook=slow_hook)
            opened.append(conn)
            return conn

    monkeypatch.setattr(psycopg, "connect", fake_connect)

    connection = LakebaseConnection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="secret-pg-password",
        max_connections=3,
        pool_timeout_seconds=5.0,
    )
    assert "secret-pg-password" not in repr(connection)

    def worker(idx: int) -> int:
        return int(connection.query(f"SELECT {idx}")["val"].iloc[0])

    with ThreadPoolExecutor(max_workers=10) as executor:
        results = list(executor.map(worker, range(18)))

    assert results == list(range(18))
    assert violations == []
    assert 1 <= len(opened) <= 3
    assert max_active_global <= 3

    connection.close()
    assert all(conn.closed for conn in opened)
    assert connection._open_count == 0


def test_lakebase_pool_times_out_when_all_connections_busy(monkeypatch) -> None:
    started = threading.Event()
    release = threading.Event()

    def blocking_hook(_cursor, _sql, _params):
        started.set()
        release.wait(timeout=2.0)
        return (["val"], [(1,)])

    def fake_connect(**_kwargs):
        return _TrackedPsycopgConnection(conn_id=1, execute_hook=blocking_hook)

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    connection = LakebaseConnection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
        max_connections=1,
        pool_timeout_seconds=0.05,
    )
    errors: list[BaseException] = []

    def holder() -> None:
        try:
            connection.query("SELECT 1")
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    thread = threading.Thread(target=holder)
    thread.start()
    assert started.wait(timeout=2.0)
    try:
        with pytest.raises(TimeoutError, match="Timed out waiting"):
            connection.query("SELECT 2")
    finally:
        release.set()
        thread.join(timeout=2.0)

    assert errors == []
    connection.close()


def test_lakebase_registry_reuses_pooled_connection_and_closes_on_reset(monkeypatch) -> None:
    opened: list[_TrackedPsycopgConnection] = []

    def fake_connect(**_kwargs):
        conn = _TrackedPsycopgConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    monkeypatch.setattr(psycopg, "connect", fake_connect)

    first = get_lakebase_connection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
    )
    second = get_lakebase_connection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
    )

    assert first is second
    first.query("SELECT 1")
    second.query("SELECT 2")
    assert len(opened) == 1

    close_all_lakebase_connections()
    assert opened[0].closed is True
    assert (
        get_lakebase_connection(
            host="lb.example.internal",
            database_name="obs_db",
            user="pguser",
            password="pw",
        )
        is not first
    )


def test_replace_dashboard_projection_is_atomic_and_rolls_back_on_mid_sync_error(
    monkeypatch,
) -> None:
    store = _TransactionalProjectionStore()
    monkeypatch.setattr(psycopg, "connect", store.connect)

    connection = LakebaseConnection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
    )
    read_model = LakebaseReadModel(connection=connection, schema="model_landscape_ui")

    read_model.replace_dashboard_projection(
        configs=[_sample_config("model_a")],
        summary=_sample_summary("model_a", max_psi=0.31),
        incidents=_sample_incidents("model_a"),
    )

    # Single pooled connection handled schema + data transaction with autocommit=False.
    assert len(store.connections) == 1
    conn = store.connections[0]
    assert conn.autocommit is True
    assert conn.commits == 2  # ensure_schema transaction + projection replace transaction
    assert conn.rollbacks == 0
    assert False in conn.seen_autocommit_modes
    assert set(store.committed["monitor_summary"].keys()) == {("model_a",)}
    assert set(store.committed["open_incidents"].keys()) == {("model_a", "amount", "psi")}
    assert ("dashboard",) in store.committed["projection_metadata"]

    # Inject a mid-sync failure after monitor_inventory & monitor_summary upserts run.
    store.fail_on_sql_substring = 'DELETE FROM "model_landscape_ui"."open_incidents"'
    with pytest.raises(RuntimeError, match="simulated failure"):
        read_model.replace_dashboard_projection(
            configs=[_sample_config("model_b")],
            summary=_sample_summary("model_b", max_psi=0.88),
            incidents=pd.DataFrame(),
        )

    # Transaction rolled back completely: committed state still reflects model_a untouched,
    # while projection_metadata records degraded status so readers fall back to warehouse.
    assert conn.rollbacks == 1
    assert conn.autocommit is True
    assert set(store.committed["monitor_inventory"].keys()) == {("model_a",)}
    assert set(store.committed["monitor_summary"].keys()) == {("model_a",)}
    assert set(store.committed["open_incidents"].keys()) == {("model_a", "amount", "psi")}
    store.fail_on_sql_substring = None
    metadata = read_model.get_projection_metadata()
    assert metadata is not None
    assert metadata["sync_status"] == "degraded"
    assert "simulated failure" in metadata["last_error"]
    assert read_model.has_synced_projection() is False
    connection.close()


def test_healthy_zero_incident_lakebase_projection_does_not_fall_back_to_warehouse(
    monkeypatch,
) -> None:
    store = _TransactionalProjectionStore()
    monkeypatch.setattr(psycopg, "connect", store.connect)

    class _CountingWarehouse:
        def __init__(self) -> None:
            self.queries: list[str] = []

        @property
        def fallback_queries(self) -> list[str]:
            return [q for q in self.queries if "config_state" not in q]

        def query(self, sql: str, cache: bool = False) -> pd.DataFrame:
            del cache
            self.queries.append(sql)
            return pd.DataFrame([{"model_key": "warehouse_fallback", "severity": "critical"}])

    connection = LakebaseConnection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
    )
    read_model = LakebaseReadModel(connection=connection, schema="model_landscape_ui")
    warehouse = _CountingWarehouse()
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
        read_model=read_model,
    )

    # Before the first projection sync, empty Lakebase tables fall back to SQL Warehouse.
    unsynced_incidents = repository.get_open_incidents()
    assert unsynced_incidents.iloc[0]["model_key"] == "warehouse_fallback"
    assert len(warehouse.fallback_queries) == 1

    # Sync a healthy monitor with 0 open incidents.
    read_model.replace_dashboard_projection(
        configs=[_sample_config("model_a")],
        summary=_sample_summary("model_a", max_psi=0.05),
        incidents=pd.DataFrame(),
    )
    warehouse.queries.clear()

    incidents = repository.get_open_incidents()
    assert incidents.empty
    assert list(incidents.columns) == [
        "model_key",
        "feature_name",
        "metric_name",
        "severity",
        "metric_value",
        "window_end",
        "observed_at",
    ]
    assert warehouse.fallback_queries == []

    # Even 0 active monitors synced should not fall back to warehouse.
    read_model.replace_dashboard_projection(
        configs=[],
        summary=pd.DataFrame(),
        incidents=pd.DataFrame(),
    )
    summary = repository.get_monitor_summary()
    assert summary.empty
    assert warehouse.fallback_queries == []

    # Pre-upgrade Lakebase schemas lacking projection_metadata still detect synced inventory.
    read_model.replace_dashboard_projection(
        configs=[_sample_config("model_a")],
        summary=_sample_summary("model_a", max_psi=0.05),
        incidents=pd.DataFrame(),
    )
    store.metadata_table_missing = True
    legacy_incidents = repository.get_open_incidents()
    assert legacy_incidents.empty
    assert warehouse.fallback_queries == []

    # Actual Lakebase errors still fall back to SQL Warehouse cleanly.
    store.metadata_table_missing = False
    store.fail_on_sql_substring = 'FROM "model_landscape_ui"."open_incidents"'
    fallback_incidents = repository.get_open_incidents()
    assert fallback_incidents.iloc[0]["model_key"] == "warehouse_fallback"
    assert len(warehouse.fallback_queries) == 1
    connection.close()


def test_build_read_model_strictly_honors_use_lakebase_read_model_false(monkeypatch) -> None:
    monkeypatch.setenv("USE_LAKEBASE_READ_MODEL", "false")
    monkeypatch.setenv("LAKEBASE_INSTANCE_NAME", "lb-instance")
    monkeypatch.setenv("LAKEBASE_DATABASE_NAME", "obs_db")
    monkeypatch.setenv("PGHOST", "pg.example.internal")
    monkeypatch.setenv("PGDATABASE", "obs_db")
    disabled_settings = Settings()
    assert disabled_settings.use_lakebase_read_model is False

    # Explicit False always disables Lakebase even when connection args and settings are populated.
    enabled_settings = SimpleNamespace(
        use_lakebase_read_model=True,
        lakebase_instance_name="lb-instance",
        lakebase_database_name="obs_db",
        lakebase_host="pg.example.internal",
        lakebase_port=5432,
        lakebase_pguser="pguser",
        lakebase_password="",
        lakebase_sslmode="require",
        lakebase_schema="model_landscape_ui",
    )
    monkeypatch.setattr(control_plane_module, "settings", enabled_settings)
    assert (
        _build_read_model(
            use_lakebase_read_model=False,
            lakebase_instance_name="lb-instance",
            lakebase_database_name="obs_db",
            lakebase_host="pg.example.internal",
        )
        is None
    )

    # Implicit None honors settings.use_lakebase_read_model=False even when Lakebase args are set.
    monkeypatch.setattr(control_plane_module, "settings", disabled_settings)
    assert (
        _build_read_model(
            lakebase_instance_name="lb-instance",
            lakebase_database_name="obs_db",
            lakebase_host="pg.example.internal",
        )
        is None
    )

    # App callback backend builder also honors settings.use_lakebase_read_model=False.
    monkeypatch.setattr(callbacks_module, "settings", disabled_settings)
    monkeypatch.setattr(
        control_plane_module,
        "get_warehouse",
        lambda warehouse_id="": SimpleNamespace(_warehouse_id="wh-1", _host="ws.databricks.com"),
    )
    backend = callbacks_module._make_backend(
        {
            "control_plane_catalog": "cp_cat",
            "control_plane_schema": "cp_schema",
            "lakebase_instance_name": "lb-instance",
            "lakebase_database_name": "obs_db",
            "lakebase_schema": "model_landscape_ui",
        }
    )
    assert backend.repository._read_model is None
    mode_badge = callbacks_module._deployment_mode_prompt(
        {
            "control_plane_catalog": "cp_cat",
            "control_plane_schema": "cp_schema",
            "lakebase_instance_name": "lb-instance",
            "lakebase_database_name": "obs_db",
            "lakebase_schema": "model_landscape_ui",
        }
    )
    assert "Mode: Warehouse" in str(mode_badge)
    assert "Mode: Lakebase" not in str(mode_badge)


def test_stale_generation_auth_failure_does_not_evict_newer_cached_token(monkeypatch) -> None:
    tokens = iter(["tok-1", "tok-2"])
    token_rpc_count = [0]
    accept_only = ["tok-1"]
    both_entered = threading.Barrier(2, timeout=2.0)
    first_refreshed = threading.Event()
    attempt_lock = threading.Lock()
    stale_attempts = [0]

    class _FakeWorkspaceClient:
        def __init__(self) -> None:
            self.database = self
            self.current_user = self

        def get_database_instance(self, name: str):
            del name
            return SimpleNamespace(read_write_dns="lb.example.internal", read_only_dns="")

        def me(self):
            return SimpleNamespace(user_name="sp-app")

        def generate_database_credential(self, instance_names: list[str]):
            del instance_names
            token_rpc_count[0] += 1
            return SimpleNamespace(token=next(tokens))

    def fake_connect(**kwargs):
        password = str(kwargs.get("password") or "")
        if password == "tok-1" and accept_only[0] == "tok-2":
            with attempt_lock:
                stale_attempts[0] += 1
                attempt_num = stale_attempts[0]
            both_entered.wait()
            if attempt_num == 2:
                assert first_refreshed.wait(timeout=2.0)
            raise _AuthError("FATAL: password authentication failed")
        if password == "tok-2":
            first_refreshed.set()
        return _TrackedPsycopgConnection(conn_id=1)

    monkeypatch.setattr(sdk, "WorkspaceClient", _FakeWorkspaceClient)
    monkeypatch.setattr(psycopg, "connect", fake_connect)

    connection = LakebaseConnection(
        instance_name="lb-instance",
        database_name="obs_db",
        max_connections=2,
    )
    assert len(connection.query("SELECT 0")) == 1
    assert token_rpc_count[0] == 1

    # Rotate token and force two concurrent connect attempts with stale cached tok-1.
    connection.close()
    accept_only[0] = "tok-2"
    with ThreadPoolExecutor(max_workers=2) as executor:
        frames = list(executor.map(lambda _: connection.query("SELECT 1"), range(2)))

    assert all(len(frame) == 1 for frame in frames)
    assert token_rpc_count[0] == 2
    assert connection._cached_password == "tok-2"
    assert connection._password_generation == 2
    connection.close()

    # Also verify a stale-generation pooled connection failing mid-query does not evict tok-b.
    tokens2 = iter(["tok-a", "tok-b"])
    rpc_count2 = [0]
    opened2: list[_TrackedPsycopgConnection] = []

    class _FakeWorkspaceClient2(_FakeWorkspaceClient):
        def generate_database_credential(self, instance_names: list[str]):
            del instance_names
            rpc_count2[0] += 1
            return SimpleNamespace(token=next(tokens2))

    def fake_connect2(**kwargs):
        del kwargs
        conn = _TrackedPsycopgConnection(conn_id=len(opened2) + 1)
        opened2.append(conn)
        return conn

    monkeypatch.setattr(sdk, "WorkspaceClient", _FakeWorkspaceClient2)
    monkeypatch.setattr(psycopg, "connect", fake_connect2)

    conn_pool = LakebaseConnection(instance_name="lb-instance", database_name="obs_db")
    assert len(conn_pool.query("SELECT 1")) == 1
    assert rpc_count2[0] == 1

    # Refresh cache ahead of an auth error raised on the older gen-1 pooled connection.
    assert conn_pool._resolve_password(force_refresh=True) == "tok-b"
    assert rpc_count2[0] == 2
    assert conn_pool._password_generation == 2

    def _raise_auth(_cursor, _sql, _params):
        raise _AuthError("FATAL: oauth token expired")

    opened2[0].execute_hook = _raise_auth
    assert len(conn_pool.query("SELECT 2")) == 1
    assert rpc_count2[0] == 2
    assert conn_pool._cached_password == "tok-b"
    assert opened2[0].closed is True
    conn_pool.close()


def test_transaction_discards_connection_when_rollback_fails(monkeypatch) -> None:
    opened: list[_TrackedPsycopgConnection] = []

    class _BrokenRollbackConnection(_TrackedPsycopgConnection):
        def rollback(self) -> None:
            self.rollbacks += 1
            raise RuntimeError("socket closed during rollback")

    def fake_connect(**_kwargs):
        conn = _BrokenRollbackConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    connection = LakebaseConnection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
    )

    with pytest.raises(RuntimeError, match="mid-tx error"):
        with connection.transaction() as tx:
            tx.execute("SELECT 1")
            raise RuntimeError("mid-tx error")

    assert len(opened) == 1
    assert opened[0].rollbacks == 1
    assert opened[0].closed is True
    assert connection._open_count == 0
    assert connection._idle_connections == []
    assert connection._connection_password_generations == {}


def test_close_while_lakebase_query_in_flight_closes_on_checkin_without_leaking(
    monkeypatch,
) -> None:
    entered = threading.Event()
    proceed = threading.Event()
    opened: list[_TrackedPsycopgConnection] = []

    def blocking_hook(_cursor, _sql, _params):
        entered.set()
        proceed.wait(timeout=2.0)
        return (["val"], [(42,)])

    def fake_connect(**_kwargs):
        conn = _TrackedPsycopgConnection(conn_id=len(opened) + 1, execute_hook=blocking_hook)
        opened.append(conn)
        return conn

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    connection = LakebaseConnection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
    )
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            connection.query("SELECT 42")
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    assert entered.wait(timeout=2.0)

    connection.close()
    assert opened[0].closed is False

    proceed.set()
    thread.join(timeout=2.0)

    assert not thread.is_alive()
    assert errors == []
    assert opened[0].closed is True
    assert connection._open_count == 0
    assert connection._idle_connections == []
    assert connection._connection_password_generations == {}


def test_lakebase_registry_key_isolates_every_connection_field_and_redacts_password() -> None:
    base = {
        "instance_name": "lb-a",
        "database_name": "db-a",
        "host": "a.example.internal",
        "port": 5432,
        "user": "user-a",
        "password": "super-secret-password",
        "sslmode": "require",
    }
    base_key = _lakebase_registry_key(**base)
    assert "super-secret-password" not in str(base_key)
    assert base_key == _lakebase_registry_key(**base)

    overrides = [
        {"instance_name": "lb-b"},
        {"database_name": "db-b"},
        {"host": "b.example.internal"},
        {"port": 5433},
        {"user": "user-b"},
        {"password": "different-password"},
        {"sslmode": "verify-full"},
    ]
    base_conn = get_lakebase_connection(**base)
    for override in overrides:
        variant = {**base, **override}
        assert _lakebase_registry_key(**variant) != base_key
        assert get_lakebase_connection(**variant) is not base_conn


def test_has_synced_projection_returns_false_when_both_metadata_and_inventory_missing(
    monkeypatch,
) -> None:
    store = _TransactionalProjectionStore()
    store.metadata_table_missing = True
    store.inventory_table_missing = True
    monkeypatch.setattr(psycopg, "connect", store.connect)

    connection = LakebaseConnection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
    )
    read_model = LakebaseReadModel(connection=connection, schema="model_landscape_ui")

    assert read_model.has_synced_projection() is False
    connection.close()


class _StatefulControlPlaneWarehouse:
    """In-memory warehouse test double serving configs, revision metadata, summary, and incidents."""

    def __init__(self) -> None:
        self.configs: list[dict[str, object]] = []
        self.published_runs: list[dict[str, object]] = []
        self.summary_rows: list[dict[str, object]] = []
        self.incident_rows: list[dict[str, object]] = []
        self.summary_queries = 0
        self.incident_queries = 0
        self.revision_queries = 0

    def add_monitor(
        self,
        model_key: str,
        *,
        status: str = "active",
        updated_at: str = "2026-01-21T10:00:00+00:00",
        display_name: str = "Payments Risk",
    ) -> None:
        self.configs = [row for row in self.configs if row["model_key"] != model_key]
        self.configs.append(
            {
                "model_key": model_key,
                "display_name": display_name,
                "source_table": "catalog.schema.inference_logs",
                "timestamp_col": "event_ts",
                "model_id_col": "model_id",
                "prediction_col": "prediction",
                "feature_columns": '["amount"]',
                "slice_columns": "[]",
                "categorical_columns": "[]",
                "status": status,
                "updated_at": updated_at,
            }
        )

    def publish_generation(
        self,
        model_key: str,
        generation_id: str,
        *,
        published_at: str,
        summary_rows: list[dict[str, object]] | None = None,
        incident_rows: list[dict[str, object]] | None = None,
    ) -> None:
        self.published_runs = [row for row in self.published_runs if row["model_key"] != model_key]
        self.published_runs.append(
            {
                "model_key": model_key,
                "generation_id": generation_id,
                "published_at": published_at,
            }
        )
        if summary_rows is not None:
            self.summary_rows = list(summary_rows)
        if incident_rows is not None:
            self.incident_rows = list(incident_rows)

    def reset_query_counts(self) -> None:
        self.summary_queries = 0
        self.incident_queries = 0
        self.revision_queries = 0

    def query_params(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        if "monitor_configs" in sql and "WHERE status = %s" in sql:
            requested = str(params[0]).strip().lower()
            rows = [row for row in self.configs if str(row["status"]).lower() == requested]
            return pd.DataFrame(rows)
        return self.query(sql)

    def query(self, sql: str, cache: bool = False) -> pd.DataFrame:
        del cache
        if "config_state" in sql and "latest_published" in sql:
            self.revision_queries += 1
            rows: list[dict[str, object]] = []
            for cfg in self.configs:
                rows.append(
                    {
                        "source_kind": "config",
                        "model_key": cfg["model_key"],
                        "state_value": cfg["status"],
                        "watermark_ts": cfg["updated_at"],
                    }
                )
            for run in self.published_runs:
                rows.append(
                    {
                        "source_kind": "published",
                        "model_key": run["model_key"],
                        "state_value": run["generation_id"],
                        "watermark_ts": run["published_at"],
                    }
                )
            return pd.DataFrame(
                rows, columns=["source_kind", "model_key", "state_value", "watermark_ts"]
            )
        if "historical_drift AS" in sql:
            self.summary_queries += 1
            return pd.DataFrame(self.summary_rows)
        if "incidents.status = 'open'" in sql:
            self.incident_queries += 1
            return pd.DataFrame(self.incident_rows)
        if "monitor_configs" in sql:
            return pd.DataFrame(self.configs)
        raise AssertionError(f"Unexpected warehouse SQL: {sql}")


def _new_repository(
    warehouse: _StatefulControlPlaneWarehouse,
    *,
    max_connections: int = 4,
) -> tuple[ControlPlaneRepository, LakebaseConnection, LakebaseReadModel]:
    connection = LakebaseConnection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
        max_connections=max_connections,
    )
    read_model = LakebaseReadModel(connection=connection, schema="model_landscape_ui")
    repository = ControlPlaneRepository(
        warehouse=warehouse,
        table_names=TableNames("model_observability", "control_plane"),
        read_model=read_model,
    )
    return repository, connection, read_model


def test_healthy_zero_row_projection_with_matching_source_revision_skips_warehouse_scans(
    monkeypatch,
) -> None:
    store = _TransactionalProjectionStore()
    monkeypatch.setattr(psycopg, "connect", store.connect)
    warehouse = _StatefulControlPlaneWarehouse()
    warehouse.add_monitor("model_a", updated_at="2026-01-21T10:00:00+00:00")
    warehouse.publish_generation(
        "model_a",
        "gen-1",
        published_at="2026-01-21T10:05:00+00:00",
        summary_rows=_sample_summary("model_a", max_psi=0.04).to_dict("records"),
        incident_rows=[],
    )

    repo, conn, read_model = _new_repository(warehouse)
    repo._sync_read_model()
    warehouse.reset_query_counts()

    metadata = read_model.get_projection_metadata()
    assert metadata is not None
    assert metadata["sync_status"] == "ready"
    assert metadata["source_revision"]

    incidents = repo.get_open_incidents()
    summary = repo.get_monitor_summary()
    assert incidents.empty
    assert list(summary["model_key"]) == ["model_a"]
    assert warehouse.incident_queries == 0
    assert warehouse.summary_queries == 0
    assert warehouse.revision_queries == 2

    # Even a completely empty warehouse (0 active monitors) serves from Lakebase when current.
    warehouse.configs.clear()
    warehouse.published_runs.clear()
    warehouse.summary_rows.clear()
    warehouse.incident_rows.clear()
    repo._sync_read_model()
    warehouse.reset_query_counts()

    assert repo.get_monitor_summary().empty
    assert repo.get_open_incidents().empty
    assert warehouse.summary_queries == 0
    assert warehouse.incident_queries == 0
    conn.close()


def test_failed_initial_sync_falls_back_to_warehouse(monkeypatch) -> None:
    store = _TransactionalProjectionStore(
        fail_on_sql_substring='INSERT INTO "model_landscape_ui"."projection_metadata"'
    )
    monkeypatch.setattr(psycopg, "connect", store.connect)
    warehouse = _StatefulControlPlaneWarehouse()
    warehouse.add_monitor("model_a", updated_at="2026-01-21T10:00:00+00:00")
    warehouse.publish_generation(
        "model_a",
        "gen-1",
        published_at="2026-01-21T10:05:00+00:00",
        summary_rows=_sample_summary("model_a", max_psi=0.45).to_dict("records"),
        incident_rows=_sample_incidents("model_a").to_dict("records"),
    )

    repo, conn, _read_model = _new_repository(warehouse)
    repo._sync_read_model()
    store.fail_on_sql_substring = None
    warehouse.reset_query_counts()

    incidents = repo.get_open_incidents()
    summary = repo.get_monitor_summary()
    assert list(incidents["severity"]) == ["critical"]
    assert list(summary["model_key"]) == ["model_a"]
    assert warehouse.incident_queries == 1
    assert warehouse.summary_queries == 1
    conn.close()


def test_failed_sync_after_empty_projection_falls_back_to_warehouse_across_workers(
    monkeypatch,
) -> None:
    store = _TransactionalProjectionStore()
    monkeypatch.setattr(psycopg, "connect", store.connect)
    warehouse = _StatefulControlPlaneWarehouse()

    # Initial empty projection sync succeeds.
    worker_a, conn_a, _read_model_a = _new_repository(warehouse)
    worker_a._sync_read_model()

    # Warehouse now publishes a critical incident, while the next Lakebase sync rolls back.
    warehouse.add_monitor("model_a", updated_at="2026-01-21T11:00:00+00:00")
    warehouse.publish_generation(
        "model_a",
        "gen-crit",
        published_at="2026-01-21T11:05:00+00:00",
        summary_rows=_sample_summary("model_a", max_psi=0.61).to_dict("records"),
        incident_rows=_sample_incidents("model_a").to_dict("records"),
    )
    store.fail_on_sql_substring = 'DELETE FROM "model_landscape_ui"."open_incidents"'
    worker_a._sync_read_model()
    store.fail_on_sql_substring = None

    # A brand-new repository (second worker sharing Lakebase) must NOT return stale empty [].
    worker_b, conn_b, read_model_b = _new_repository(warehouse)
    warehouse.reset_query_counts()
    incidents = worker_b.get_open_incidents()
    assert list(incidents["severity"]) == ["critical"]
    assert warehouse.incident_queries == 1

    # Also verify fallback when Lakebase was completely unreachable during the failed sync,
    # leaving sync_status == 'ready' with the older source_revision.
    worker_b._sync_read_model()
    warehouse.publish_generation(
        "model_a",
        "gen-crit-2",
        published_at="2026-01-21T12:05:00+00:00",
        summary_rows=_sample_summary("model_a", max_psi=0.77).to_dict("records"),
        incident_rows=[
            {
                **_sample_incidents("model_a").iloc[0].to_dict(),
                "feature_name": "velocity_7d",
                "metric_value": 0.77,
            }
        ],
    )
    store.fail_on_sql_substring = '"model_landscape_ui"'
    worker_a._sync_read_model()
    store.fail_on_sql_substring = None

    meta_after_outage = read_model_b.get_projection_metadata()
    assert meta_after_outage is not None
    assert meta_after_outage["sync_status"] == "ready"
    warehouse.reset_query_counts()

    incidents_after_outage = worker_b.get_open_incidents()
    assert list(incidents_after_outage["feature_name"]) == ["velocity_7d"]
    assert warehouse.incident_queries == 1

    # Once sync succeeds again, Lakebase recovers and serves without warehouse incident scans.
    worker_a._sync_read_model()
    warehouse.reset_query_counts()
    recovered = worker_b.get_open_incidents()
    assert list(recovered["feature_name"]) == ["velocity_7d"]
    assert warehouse.incident_queries == 0
    conn_a.close()
    conn_b.close()


def test_failed_sync_after_non_empty_projection_falls_back_to_warehouse(monkeypatch) -> None:
    store = _TransactionalProjectionStore()
    monkeypatch.setattr(psycopg, "connect", store.connect)
    warehouse = _StatefulControlPlaneWarehouse()
    warehouse.add_monitor("model_a", updated_at="2026-01-21T10:00:00+00:00")
    warning_incident = {
        **_sample_incidents("model_a").iloc[0].to_dict(),
        "severity": "warning",
        "metric_value": 0.14,
    }
    warehouse.publish_generation(
        "model_a",
        "gen-warn",
        published_at="2026-01-21T10:05:00+00:00",
        summary_rows=_sample_summary("model_a", max_psi=0.14).to_dict("records"),
        incident_rows=[warning_incident],
    )

    repo, conn, _read_model = _new_repository(warehouse)
    repo._sync_read_model()

    # Publish a new critical incident while Lakebase sync fails.
    warehouse.publish_generation(
        "model_a",
        "gen-crit",
        published_at="2026-01-21T11:05:00+00:00",
        summary_rows=_sample_summary("model_a", max_psi=0.55).to_dict("records"),
        incident_rows=_sample_incidents("model_a").to_dict("records"),
    )
    store.fail_on_sql_substring = 'INSERT INTO "model_landscape_ui"."open_incidents"'
    repo._sync_read_model()
    store.fail_on_sql_substring = None
    warehouse.reset_query_counts()

    # Non-empty stale Lakebase projection (1 warning) must NOT mask the newer critical incident.
    incidents = repo.get_open_incidents()
    assert list(incidents["severity"]) == ["critical"]
    assert warehouse.incident_queries == 1
    conn.close()


def test_out_of_order_concurrent_sync_rejects_older_snapshot(monkeypatch) -> None:
    store = _TransactionalProjectionStore()
    monkeypatch.setattr(psycopg, "connect", store.connect)
    warehouse = _StatefulControlPlaneWarehouse()

    # First verify monotonic rejection at LakebaseReadModel directly.
    worker_a, conn_a, read_model_a = _new_repository(warehouse)
    worker_b, conn_b, read_model_b = _new_repository(warehouse)

    applied_newer = read_model_b.replace_dashboard_projection(
        configs=[_sample_config("model_a")],
        summary=_sample_summary("model_a", max_psi=0.42),
        incidents=_sample_incidents("model_a"),
        source_revision="rev-newer",
        source_watermark_us=2_000_000,
    )
    assert applied_newer is True

    applied_older = read_model_a.replace_dashboard_projection(
        configs=[],
        summary=pd.DataFrame(),
        incidents=pd.DataFrame(),
        source_revision="rev-older",
        source_watermark_us=1_000_000,
    )
    assert applied_older is False
    assert list(read_model_b.get_open_incidents()["severity"]) == ["critical"]
    meta = read_model_b.get_projection_metadata()
    assert meta is not None
    assert meta["source_revision"] == "rev-newer"
    assert meta["source_watermark_us"] == 2_000_000

    # Now simulate two concurrent workers where Sync A captures empty snapshot, pauses before
    # commit, Sync B publishes & commits a critical incident, and Sync A resumes last.
    store.committed = {name: {} for name in store.committed}
    sync_a_paused = threading.Event()
    allow_sync_a_commit = threading.Event()
    sync_a_results: list[bool] = []
    real_replace_a = read_model_a.replace_dashboard_projection

    def _delayed_replace_a(**kwargs) -> bool:
        sync_a_paused.set()
        assert allow_sync_a_commit.wait(timeout=2.0)
        result = real_replace_a(**kwargs)
        sync_a_results.append(result)
        return result

    monkeypatch.setattr(read_model_a, "replace_dashboard_projection", _delayed_replace_a)

    thread_a = threading.Thread(target=worker_a._sync_read_model)
    thread_a.start()
    assert sync_a_paused.wait(timeout=2.0)

    warehouse.add_monitor("model_a", updated_at="2026-01-21T12:00:00+00:00")
    warehouse.publish_generation(
        "model_a",
        "gen-crit",
        published_at="2026-01-21T12:05:00+00:00",
        summary_rows=_sample_summary("model_a", max_psi=0.68).to_dict("records"),
        incident_rows=_sample_incidents("model_a").to_dict("records"),
    )
    worker_b._sync_read_model()

    allow_sync_a_commit.set()
    thread_a.join(timeout=2.0)
    assert not thread_a.is_alive()
    assert sync_a_results == [False]

    warehouse.reset_query_counts()
    incidents = worker_b.get_open_incidents()
    assert list(incidents["severity"]) == ["critical"]
    assert warehouse.incident_queries == 0
    conn_a.close()
    conn_b.close()


def test_concurrent_config_change_advances_source_revision_and_triggers_fallback_until_resync(
    monkeypatch,
) -> None:
    store = _TransactionalProjectionStore()
    monkeypatch.setattr(psycopg, "connect", store.connect)
    warehouse = _StatefulControlPlaneWarehouse()
    warehouse.add_monitor("model_a", status="active", updated_at="2026-01-21T10:00:00+00:00")
    warehouse.publish_generation(
        "model_a",
        "gen-1",
        published_at="2026-01-21T10:05:00+00:00",
        summary_rows=_sample_summary("model_a", max_psi=0.12).to_dict("records"),
        incident_rows=[],
    )

    repo, conn, _read_model = _new_repository(warehouse)
    repo._sync_read_model()
    warehouse.reset_query_counts()
    assert list(repo.get_monitor_summary()["model_key"]) == ["model_a"]
    assert warehouse.summary_queries == 0

    # Archive model_a directly in the warehouse without syncing Lakebase.
    warehouse.add_monitor("model_a", status="inactive", updated_at="2026-01-21T11:00:00+00:00")
    warehouse.summary_rows = []
    warehouse.reset_query_counts()

    summary = repo.get_monitor_summary()
    assert summary.empty
    assert warehouse.summary_queries == 1

    # After resyncing, Lakebase serves the empty active-monitor summary directly.
    repo._sync_read_model()
    warehouse.reset_query_counts()
    assert repo.get_monitor_summary().empty
    assert warehouse.summary_queries == 0
    conn.close()


def test_legacy_projection_metadata_columns_fall_back_gracefully(monkeypatch) -> None:
    store = _TransactionalProjectionStore()
    monkeypatch.setattr(psycopg, "connect", store.connect)

    connection = LakebaseConnection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
    )
    read_model = LakebaseReadModel(connection=connection, schema="model_landscape_ui")
    read_model.replace_dashboard_projection(
        configs=[_sample_config("model_a")],
        summary=_sample_summary("model_a", max_psi=0.2),
        incidents=pd.DataFrame(),
        source_revision="rev-1",
    )

    store.metadata_legacy_columns = True
    metadata = read_model.get_projection_metadata()
    assert metadata is not None
    assert metadata["sync_status"] == "legacy"
    assert metadata["source_revision"] == ""
    assert metadata["source_watermark_us"] == 0
    assert read_model.has_synced_projection() is True
    assert read_model.has_synced_projection(expected_source_revision="rev-1") is False
    connection.close()


class _SimulatedPoolCancellation(BaseException):
    pass


def test_lakebase_pool_cancellation_during_evicted_close_restores_capacity_and_wakes_waiter(
    monkeypatch,
) -> None:
    opened: list[_TrackedPsycopgConnection] = []

    class _CancelOnCloseConnection(_TrackedPsycopgConnection):
        def __init__(self, *, conn_id: int, fail_close: bool = False) -> None:
            super().__init__(conn_id=conn_id)
            self._fail_close = fail_close

        def close(self) -> None:
            if self._fail_close:
                self._fail_close = False
                raise _SimulatedPoolCancellation("cancelled while closing evicted connection")
            super().close()

    def fake_connect(**_kwargs):
        conn = _CancelOnCloseConnection(conn_id=len(opened) + 1, fail_close=len(opened) < 2)
        opened.append(conn)
        return conn

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    pool = LakebaseConnection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
        max_connections=1,
        pool_timeout_seconds=1.0,
    )

    # First verify single-threaded capacity restoration immediately after BaseException in close().
    assert len(pool.query("SELECT 1")) == 1
    assert pool._open_count == 1
    with pytest.raises(_SimulatedPoolCancellation):
        pool._checkout_connection(force_new=True)
    assert pool._open_count == 0
    assert pool._active_connections == {}
    assert pool._idle_connections == []

    # Populate pool again and verify a concurrently waiting thread wakes up once the
    # cancelled checkout releases its reserved capacity slot.
    assert len(pool.query("SELECT 1")) == 1
    evict_entered = threading.Event()
    proceed_cancel = threading.Event()
    second_conn = opened[1]
    original_close = second_conn.close

    def _coordinated_close() -> None:
        evict_entered.set()
        assert proceed_cancel.wait(timeout=2.0)
        original_close()

    second_conn.close = _coordinated_close  # type: ignore[method-assign]

    evictor_caught: list[BaseException] = []
    waiter_result: list[int] = []
    waiter_errors: list[BaseException] = []

    def _waiter() -> None:
        try:
            frame = pool.query("SELECT 2")
            waiter_result.append(len(frame))
        except BaseException as exc:  # pragma: no cover
            waiter_errors.append(exc)

    def _evictor() -> None:
        try:
            pool._checkout_connection(force_new=True)
        except BaseException as exc:
            evictor_caught.append(exc)

    evictor_thread = threading.Thread(target=_evictor)
    evictor_thread.start()
    assert evict_entered.wait(timeout=2.0)

    # While evictor holds the reserved slot (_open_count == 1), start a waiter thread.
    waiter_thread = threading.Thread(target=_waiter)
    waiter_thread.start()
    time.sleep(0.05)

    proceed_cancel.set()
    evictor_thread.join(timeout=2.0)
    waiter_thread.join(timeout=2.0)

    assert not evictor_thread.is_alive()
    assert not waiter_thread.is_alive()
    assert len(evictor_caught) == 1
    assert isinstance(evictor_caught[0], _SimulatedPoolCancellation)
    assert waiter_errors == []
    assert waiter_result == [1]
    assert pool._active_connections == {}
    assert pool._open_count == len(pool._idle_connections) == 1

    pool.close()
    assert pool._open_count == 0
    assert pool._active_connections == {}
    assert pool._idle_connections == []


def test_lakebase_pool_cancellation_during_stale_close_returns_checked_out_connection(
    monkeypatch,
) -> None:
    opened: list[_TrackedPsycopgConnection] = []

    class _CancelOnCloseConnection(_TrackedPsycopgConnection):
        def __init__(self, *, conn_id: int, cancel_on_close: bool = False) -> None:
            super().__init__(conn_id=conn_id)
            self._cancel_on_close = cancel_on_close

        def close(self) -> None:
            if self._cancel_on_close:
                self._cancel_on_close = False
                raise _SimulatedPoolCancellation("cancelled while closing stale idle connection")
            super().close()

    def fake_connect(**_kwargs):
        conn = _CancelOnCloseConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    pool = LakebaseConnection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
        max_connections=2,
        pool_timeout_seconds=1.0,
    )

    live_conn = _CancelOnCloseConnection(conn_id=101, cancel_on_close=False)
    stale_conn = _CancelOnCloseConnection(conn_id=102, cancel_on_close=True)
    stale_conn.closed = True
    with pool._pool_cond:
        pool._idle_connections = [live_conn, stale_conn]
        pool._open_count = 2

    # Popping stale_conn (closed) into to_close and live_conn as checked_out must return
    # live_conn back to idle when stale_conn.close() raises BaseException.
    with pytest.raises(_SimulatedPoolCancellation):
        pool._checkout_connection(force_new=False)

    assert pool._active_connections == {}
    assert pool._idle_connections == [live_conn]
    assert pool._open_count == 1
    assert len(pool.query("SELECT 3")) == 1
    assert opened == []
    pool.close()
    assert pool._open_count == 0


def test_concurrent_first_sync_serializes_and_rejects_older_snapshot(monkeypatch) -> None:
    store = _TransactionalProjectionStore()
    monkeypatch.setattr(psycopg, "connect", store.connect)

    conn_a = LakebaseConnection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
    )
    conn_b = LakebaseConnection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
    )
    read_model_a = LakebaseReadModel(connection=conn_a, schema="model_landscape_ui")
    read_model_b = LakebaseReadModel(connection=conn_b, schema="model_landscape_ui")
    read_model_a.ensure_schema()
    read_model_b.ensure_schema()

    # Case 1: Newer first-sync transaction B inserts the initializing sentinel first, pauses
    # mid-transaction while older first-sync transaction A attempts its sentinel insert, then B
    # commits; A must unblock, observe B's higher watermark, and reject its older snapshot.
    b_locked_sentinel = threading.Event()
    allow_b_finish = threading.Event()
    a_entered_sentinel = threading.Event()

    def _coordinate_first_sync(normalized: str, params: tuple) -> None:
        if (
            'INSERT INTO "model_landscape_ui"."open_incidents"' in normalized
            and params[0] == "model_b"
        ):
            b_locked_sentinel.set()
            assert allow_b_finish.wait(timeout=2.0)
        elif (
            'INSERT INTO "model_landscape_ui"."projection_metadata"' in normalized
            and "ON CONFLICT (projection_name) DO NOTHING" in normalized
            and b_locked_sentinel.is_set()
        ):
            a_entered_sentinel.set()

    store.on_sql = _coordinate_first_sync
    results: dict[str, bool] = {}

    def _run_b() -> None:
        results["b"] = read_model_b.replace_dashboard_projection(
            configs=[_sample_config("model_b")],
            summary=_sample_summary("model_b", max_psi=0.72),
            incidents=_sample_incidents("model_b"),
            source_revision="rev-newer",
            source_watermark_us=2_000_000,
        )

    def _run_a() -> None:
        results["a"] = read_model_a.replace_dashboard_projection(
            configs=[],
            summary=pd.DataFrame(),
            incidents=pd.DataFrame(),
            source_revision="rev-older",
            source_watermark_us=1_000_000,
        )

    thread_b = threading.Thread(target=_run_b)
    thread_b.start()
    assert b_locked_sentinel.wait(timeout=2.0)

    thread_a = threading.Thread(target=_run_a)
    thread_a.start()
    assert a_entered_sentinel.wait(timeout=2.0)
    time.sleep(0.03)
    allow_b_finish.set()

    thread_b.join(timeout=2.0)
    thread_a.join(timeout=2.0)
    assert not thread_b.is_alive()
    assert not thread_a.is_alive()
    assert results == {"b": True, "a": False}
    assert list(read_model_b.get_open_incidents()["model_key"]) == ["model_b"]
    meta = read_model_b.get_projection_metadata()
    assert meta is not None
    assert meta["source_revision"] == "rev-newer"
    assert meta["source_watermark_us"] == 2_000_000
    assert meta["sync_status"] == "ready"

    # Case 2: An older failing sync must not degrade a newer already-committed ready projection.
    read_model_a.mark_projection_degraded("older transient failure", max_watermark_us=1_000_000)
    meta_after_old_error = read_model_b.get_projection_metadata()
    assert meta_after_old_error is not None
    assert meta_after_old_error["sync_status"] == "ready"
    assert meta_after_old_error["last_error"] == ""

    # Case 3: ensure_schema() is cached across subsequent syncs and avoids repeated ALTER TABLE DDL.
    ddl_statements: list[str] = []

    def _record_ddl(sql: str, _params: tuple) -> None:
        if sql.startswith("ALTER TABLE"):
            ddl_statements.append(sql)

    store.on_sql = _record_ddl
    read_model_b.replace_dashboard_projection(
        configs=[_sample_config("model_b")],
        summary=_sample_summary("model_b", max_psi=0.73),
        incidents=_sample_incidents("model_b"),
        source_revision="rev-newest",
        source_watermark_us=3_000_000,
    )
    assert ddl_statements == []
    read_model_b.ensure_schema(force=True)
    assert len(ddl_statements) == 4

    conn_a.close()
    conn_b.close()


def test_persistently_changing_warehouse_revision_skips_torn_sync_and_marks_degraded(
    monkeypatch,
) -> None:
    store = _TransactionalProjectionStore()
    monkeypatch.setattr(psycopg, "connect", store.connect)
    warehouse = _StatefulControlPlaneWarehouse()
    warehouse.add_monitor("model_a", updated_at="2026-01-21T10:00:00+00:00")
    warehouse.publish_generation(
        "model_a",
        "gen-1",
        published_at="2026-01-21T10:05:00+00:00",
        summary_rows=_sample_summary("model_a", max_psi=0.05).to_dict("records"),
        incident_rows=[],
    )

    repo, conn, read_model = _new_repository(warehouse)
    repo._sync_read_model()
    assert read_model.has_synced_projection() is True

    # Simulate a warehouse whose revision keeps advancing across both snapshot capture attempts.
    warehouse.publish_generation(
        "model_a",
        "gen-crit",
        published_at="2026-01-21T11:05:00+00:00",
        summary_rows=_sample_summary("model_a", max_psi=0.65).to_dict("records"),
        incident_rows=_sample_incidents("model_a").to_dict("records"),
    )
    revisions = iter(
        [
            ("rev-1", 10_000_000),
            ("rev-2", 20_000_000),
            ("rev-3", 30_000_000),
        ]
    )
    real_get_revision = repo._get_dashboard_source_revision
    monkeypatch.setattr(repo, "_get_dashboard_source_revision", lambda: next(revisions))
    replace_calls: list[dict] = []
    real_replace = read_model.replace_dashboard_projection

    def _spy_replace(**kwargs) -> bool:
        replace_calls.append(kwargs)
        return real_replace(**kwargs)

    monkeypatch.setattr(read_model, "replace_dashboard_projection", _spy_replace)

    repo._sync_read_model()

    assert replace_calls == []
    meta = read_model.get_projection_metadata()
    assert meta is not None
    assert meta["sync_status"] == "degraded"
    assert "Warehouse revision changed" in meta["last_error"]
    assert read_model.has_synced_projection() is False

    # Restore normal revision lookup; readers must fall back to warehouse and return critical.
    monkeypatch.setattr(repo, "_get_dashboard_source_revision", real_get_revision)
    warehouse.reset_query_counts()
    incidents = repo.get_open_incidents()
    assert list(incidents["severity"]) == ["critical"]
    assert warehouse.incident_queries == 1
    conn.close()


def test_lakebase_pool_drains_remaining_to_close_connections_when_first_close_cancels(
    monkeypatch,
) -> None:
    opened: list[_TrackedPsycopgConnection] = []

    class _CancelFirstCloseConnection(_TrackedPsycopgConnection):
        def __init__(self, *, conn_id: int, cancel_on_close: bool = False) -> None:
            super().__init__(conn_id=conn_id)
            self._cancel_on_close = cancel_on_close

        def close(self) -> None:
            self.close_count += 1
            if self._cancel_on_close:
                self._cancel_on_close = False
                raise _SimulatedPoolCancellation("cancelled closing stale connection")
            self.closed = True

    def fake_connect(**_kwargs):
        conn = _CancelFirstCloseConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    pool = LakebaseConnection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
        max_connections=3,
        pool_timeout_seconds=1.0,
    )

    # Branch 1 (checked_out is not None): [live_conn, dead_1, dead_2]; closing dead_1 cancels,
    # dead_2 must still close exactly once, and live_conn must return to idle cleanly.
    live_conn = _CancelFirstCloseConnection(conn_id=10)
    dead_1 = _CancelFirstCloseConnection(conn_id=11, cancel_on_close=True)
    dead_2 = _CancelFirstCloseConnection(conn_id=12, cancel_on_close=False)
    dead_1.closed = True
    dead_2.closed = True
    with pool._pool_cond:
        pool._idle_connections = [live_conn, dead_1, dead_2]
        pool._open_count = 3

    with pytest.raises(_SimulatedPoolCancellation):
        pool._checkout_connection(force_new=False)

    assert dead_1.close_count == 1
    assert dead_2.close_count == 1
    assert pool._active_connections == {}
    assert pool._idle_connections == [live_conn]
    assert pool._open_count == 1

    # Branch 2 (checked_out is None): [dead_3, dead_4]; closing dead_3 cancels,
    # dead_4 must still close exactly once and pool capacity must return to 0.
    dead_3 = _CancelFirstCloseConnection(conn_id=13, cancel_on_close=True)
    dead_4 = _CancelFirstCloseConnection(conn_id=14, cancel_on_close=False)
    dead_3.closed = True
    dead_4.closed = True
    with pool._pool_cond:
        pool._idle_connections = [dead_3, dead_4]
        pool._open_count = 2

    with pytest.raises(_SimulatedPoolCancellation):
        pool._checkout_connection(force_new=False)

    assert dead_3.close_count == 1
    assert dead_4.close_count == 1
    assert pool._active_connections == {}
    assert pool._idle_connections == []
    assert pool._open_count == 0
    assert len(pool.query("SELECT 1")) == 1
    pool.close()


def test_lakebase_pool_wakes_waiter_when_purging_multiple_dead_idle_connections(
    monkeypatch,
) -> None:
    first_connect_entered = threading.Event()
    release_first_connect = threading.Event()
    connect_calls = 0
    connect_lock = threading.Lock()

    def fake_connect(**_kwargs):
        nonlocal connect_calls
        with connect_lock:
            connect_calls += 1
            call_num = connect_calls
        if call_num == 1:
            first_connect_entered.set()
            assert release_first_connect.wait(timeout=2.0)
        return _TrackedPsycopgConnection(conn_id=call_num)

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    pool = LakebaseConnection(
        host="lb.example.internal",
        database_name="obs_db",
        user="pguser",
        password="pw",
        max_connections=2,
        pool_timeout_seconds=1.0,
    )

    # Park a waiter thread on _pool_cond while the pool appears full (open_count == 2, no idle).
    with pool._pool_cond:
        pool._open_count = 2
        pool._idle_connections = []

    waiter_done = threading.Event()
    waiter_result: list[int] = []
    waiter_errors: list[BaseException] = []

    def _waiter() -> None:
        try:
            waiter_result.append(len(pool.query("SELECT 2")))
        except BaseException as exc:  # pragma: no cover
            waiter_errors.append(exc)
        finally:
            waiter_done.set()

    waiter_thread = threading.Thread(target=_waiter)
    waiter_thread.start()
    time.sleep(0.05)
    assert not waiter_done.is_set()

    # Now place two dead idle connections into the pool without notifying; the next checkout
    # purges both (freeing 2 slots, taking 1, leaving 1) and must wake the waiter immediately
    # even while Thread 1 is still blocked opening its replacement connection.
    dead_1 = _TrackedPsycopgConnection(conn_id=91)
    dead_2 = _TrackedPsycopgConnection(conn_id=92)
    dead_1.closed = True
    dead_2.closed = True
    with pool._pool_cond:
        pool._idle_connections = [dead_1, dead_2]

    t1_errors: list[BaseException] = []

    def _purger() -> None:
        try:
            pool.query("SELECT 1")
        except BaseException as exc:  # pragma: no cover
            t1_errors.append(exc)

    purger_thread = threading.Thread(target=_purger)
    purger_thread.start()
    assert first_connect_entered.wait(timeout=2.0)

    # Waiter must wake and finish BEFORE purger's connect even unblocks.
    assert waiter_done.wait(timeout=1.0)
    assert waiter_errors == []
    assert waiter_result == [1]

    release_first_connect.set()
    purger_thread.join(timeout=2.0)
    waiter_thread.join(timeout=2.0)
    assert not purger_thread.is_alive()
    assert t1_errors == []
    assert dead_1.close_count == 1
    assert dead_2.close_count == 1
    pool.close()
    assert pool._open_count == 0
