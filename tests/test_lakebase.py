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
        self.inventory_table_missing = False
        self.connections: list[_TransactionalFakeConnection] = []

    def connect(self, **_kwargs) -> _TransactionalFakeConnection:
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

    def _active_tables(self) -> dict[str, dict[tuple, tuple]]:
        if self.autocommit:
            return self._store.committed
        if self._pending is None:
            self._pending = {name: dict(rows) for name, rows in self._store.committed.items()}
        return self._pending

    def execute_sql(self, cursor: _TransactionalFakeCursor, sql: str, params: tuple) -> None:
        self.seen_autocommit_modes.append(self.autocommit)
        normalized = " ".join(sql.split())
        if self._store.fail_on_sql_substring and self._store.fail_on_sql_substring in normalized:
            raise RuntimeError(f"simulated failure on {self._store.fail_on_sql_substring}")

        if normalized.startswith(("CREATE SCHEMA", "CREATE TABLE")):
            return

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
        if 'INSERT INTO "model_landscape_ui"."projection_metadata"' in normalized:
            tables["projection_metadata"][(params[0],)] = params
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

        if 'FROM "model_landscape_ui"."projection_metadata"' in normalized:
            if self._store.metadata_table_missing:
                raise _MissingRelationError(
                    'relation "model_landscape_ui"."projection_metadata" does not exist'
                )
            cursor.description = [SimpleNamespace(name="synced")]
            row = tables["projection_metadata"].get((params[0],))
            cursor._rows = [(1,)] if row is not None else []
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
        if self._pending is not None:
            self._store.committed = {name: dict(rows) for name, rows in self._pending.items()}
            self._pending = None

    def rollback(self) -> None:
        self.rollbacks += 1
        self._pending = None

    def close(self) -> None:
        self.closed = True


def test_replace_dashboard_projection_uses_upserts_before_pruning() -> None:
    connection = FakeLakebaseConnection()
    read_model = LakebaseReadModel(connection=connection, schema="model_landscape_ui")
    config = _sample_config()

    read_model.replace_dashboard_projection(
        configs=[config],
        summary=_sample_summary(),
        incidents=pd.DataFrame(),
    )

    inventory_insert = connection.executed_many[0][0]
    summary_insert = connection.executed_many[1][0]
    assert "ON CONFLICT (model_key) DO UPDATE" in inventory_insert
    assert "ON CONFLICT (model_key) DO UPDATE" in summary_insert
    post_schema_statements = connection.executed[5:]
    assert any(
        'DELETE FROM "model_landscape_ui"."monitor_inventory" WHERE updated_at <> %s' in sql
        for sql, _ in post_schema_statements
    )
    assert any(
        'DELETE FROM "model_landscape_ui"."monitor_summary" WHERE updated_at <> %s' in sql
        for sql, _ in post_schema_statements
    )
    assert any(
        'INSERT INTO "model_landscape_ui"."projection_metadata"' in sql
        for sql, _ in post_schema_statements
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

    # Transaction rolled back completely: committed state still reflects model_a untouched.
    assert conn.rollbacks == 1
    assert conn.autocommit is True
    assert set(store.committed["monitor_inventory"].keys()) == {("model_a",)}
    assert set(store.committed["monitor_summary"].keys()) == {("model_a",)}
    assert set(store.committed["open_incidents"].keys()) == {("model_a", "amount", "psi")}
    connection.close()


def test_healthy_zero_incident_lakebase_projection_does_not_fall_back_to_warehouse(
    monkeypatch,
) -> None:
    store = _TransactionalProjectionStore()
    monkeypatch.setattr(psycopg, "connect", store.connect)

    class _CountingWarehouse:
        def __init__(self) -> None:
            self.queries: list[str] = []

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
    assert len(warehouse.queries) == 1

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
    assert warehouse.queries == []

    # Even 0 active monitors synced should not fall back to warehouse.
    read_model.replace_dashboard_projection(
        configs=[],
        summary=pd.DataFrame(),
        incidents=pd.DataFrame(),
    )
    summary = repository.get_monitor_summary()
    assert summary.empty
    assert warehouse.queries == []

    # Pre-upgrade Lakebase schemas lacking projection_metadata still detect synced inventory.
    read_model.replace_dashboard_projection(
        configs=[_sample_config("model_a")],
        summary=_sample_summary("model_a", max_psi=0.05),
        incidents=pd.DataFrame(),
    )
    store.metadata_table_missing = True
    legacy_incidents = repository.get_open_incidents()
    assert legacy_incidents.empty
    assert warehouse.queries == []

    # Actual Lakebase errors still fall back to SQL Warehouse cleanly.
    store.metadata_table_missing = False
    store.fail_on_sql_substring = 'FROM "model_landscape_ui"."open_incidents"'
    fallback_incidents = repository.get_open_incidents()
    assert fallback_incidents.iloc[0]["model_key"] == "warehouse_fallback"
    assert len(warehouse.queries) == 1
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
