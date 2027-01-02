from __future__ import annotations

import decimal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from model_landscape.services import warehouse as warehouse_module
from model_landscape.services.user_auth import UserWarehouseConnection
from model_landscape.services.warehouse import (
    DEFAULT_SOCKET_TIMEOUT_SECONDS,
    IDLE_PING_SECONDS,
    MAX_PARAMETERS_PER_STATEMENT,
    WarehouseConnection,
    close_all_warehouses,
    get_warehouse,
    reset_warehouse_cache,
)


@pytest.fixture(autouse=True)
def _clean_warehouse_registry():
    reset_warehouse_cache()
    yield
    reset_warehouse_cache()


class _Cursor:
    def __init__(self, conn: _Connection) -> None:
        self._conn = conn
        self.description = [("x",)]

    def __enter__(self) -> _Cursor:  # noqa: PYI034
        return self

    def __exit__(self, *exc) -> None:
        return None

    def execute(self, sql: str, parameters=None) -> None:
        self._conn.log.append(sql)
        if self._conn.fail_next:
            self._conn.fail_next -= 1
            raise RuntimeError("connection reset after statement was sent")

    def fetchall(self):
        return [(1,)]


class _Connection:
    def __init__(self, log: list[str], fail_next: int = 0) -> None:
        self.log = log
        self.fail_next = fail_next

    def cursor(self) -> _Cursor:
        return _Cursor(self)


def _make_connection(
    monkeypatch, fail_first: int
) -> tuple[WarehouseConnection, list[str], list[int]]:
    warehouse = WarehouseConnection.__new__(WarehouseConnection)
    warehouse._conn = None
    warehouse._cache = {}
    log: list[str] = []
    opened: list[int] = []

    def _get_connection():
        if warehouse._conn is None:
            # Only the first connection fails; reconnects are healthy.
            warehouse._conn = _Connection(log, fail_next=fail_first if not opened else 0)
            opened.append(1)
        return warehouse._conn

    monkeypatch.setattr(warehouse, "_get_connection", _get_connection)
    return warehouse, log, opened


class _TrackedCursor:
    def __init__(self, conn: _TrackedConnection) -> None:
        self._conn = conn
        self.description = [("x",)]
        self._rows = [(1,)]

    def __enter__(self) -> _TrackedCursor:  # noqa: PYI034
        return self

    def __exit__(self, *exc) -> None:
        return None

    def execute(self, sql: str, parameters=None) -> None:
        self._conn.record_execute(sql, parameters)
        if self._conn.fail_execute_count > 0:
            self._conn.fail_execute_count -= 1
            raise RuntimeError(self._conn.fail_error_message)
        if self._conn.execute_hook is not None:
            self._conn.execute_hook(self, sql, parameters)

    def fetchall(self):
        return list(self._rows)


class _TrackedConnection:
    def __init__(
        self,
        *,
        conn_id: int,
        fail_execute_count: int = 0,
        fail_error_message: str = "connection reset",
        execute_hook=None,
    ) -> None:
        self.conn_id = conn_id
        self.fail_execute_count = fail_execute_count
        self.fail_error_message = fail_error_message
        self.execute_hook = execute_hook
        self.statements: list[tuple[str, object]] = []
        self.closed = False
        self.close_count = 0
        self._use_lock = threading.Lock()
        self.active_users = 0
        self.max_concurrent_users = 0

    def record_execute(self, sql: str, parameters=None) -> None:
        with self._use_lock:
            self.active_users += 1
            self.max_concurrent_users = max(self.max_concurrent_users, self.active_users)
            self.statements.append((sql, parameters))
        try:
            if self.execute_hook is None:
                return
        finally:
            with self._use_lock:
                self.active_users -= 1

    def cursor(self) -> _TrackedCursor:
        assert not self.closed, "cannot open cursor on a closed connection"
        return _TrackedCursor(self)

    def close(self) -> None:
        self.closed = True
        self.close_count += 1


def _install_fake_databricks(
    monkeypatch,
    *,
    host: str = "https://workspace.cloud.databricks.com",
    token: str = "bearer-token",
    connect_fn=None,
):
    from databricks import sdk, sql
    from databricks.sdk import core

    class _FakeConfig:
        def __init__(self, **_kwargs) -> None:
            self.host = host

        def authenticate(self) -> dict[str, str]:
            return {"Authorization": f"Bearer {token}"} if token else {}

    class _FakeWorkspaceClient:
        def __init__(self, **_kwargs) -> None:
            self.config = _FakeConfig()

    monkeypatch.setattr(core, "Config", _FakeConfig)
    monkeypatch.setattr(sdk, "WorkspaceClient", _FakeWorkspaceClient)
    if connect_fn is not None:
        monkeypatch.setattr(sql, "connect", connect_fn)


def test_query_retries_once_after_failure(monkeypatch) -> None:
    warehouse, log, opened = _make_connection(monkeypatch, fail_first=1)

    frame = warehouse.query("SELECT 1")

    assert len(frame) == 1
    assert log == ["SELECT 1", "SELECT 1"]
    assert len(opened) == 2


@pytest.mark.parametrize(
    "call",
    [
        lambda wh: wh.execute("INSERT INTO t VALUES (1)"),
        lambda wh: wh.execute_params("INSERT INTO t VALUES (%s)", (1,)),
        lambda wh: wh.execute_batch("INSERT INTO t VALUES", [(1,), (2,)]),
    ],
)
def test_writes_are_not_replayed_after_failure(monkeypatch, call) -> None:
    warehouse, log, _ = _make_connection(monkeypatch, fail_first=1)

    with pytest.raises(RuntimeError):
        call(warehouse)

    assert len(log) == 1
    # The broken connection is dropped so the next call reconnects.
    assert warehouse._conn is None


def test_write_retries_when_connection_cannot_be_opened(monkeypatch) -> None:
    warehouse = WarehouseConnection.__new__(WarehouseConnection)
    warehouse._conn = None
    warehouse._cache = {}
    log: list[str] = []
    attempts: list[int] = []

    def _get_connection():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("could not reach warehouse")
        warehouse._conn = _Connection(log)
        return warehouse._conn

    monkeypatch.setattr(warehouse, "_get_connection", _get_connection)

    warehouse.execute("INSERT INTO t VALUES (1)")

    assert log == ["INSERT INTO t VALUES (1)"]
    assert len(attempts) == 2


def test_get_warehouse_reuses_same_instance_for_empty_and_explicit_id(monkeypatch) -> None:
    monkeypatch.setenv("SQL_WAREHOUSE_ID", "wh-shared")
    monkeypatch.setenv("DATABRICKS_HOST", "https://example.cloud.databricks.com/")
    _install_fake_databricks(monkeypatch, host="https://example.cloud.databricks.com/")

    wh_default = get_warehouse("")
    wh_explicit = get_warehouse("wh-shared")
    wh_with_host = get_warehouse("wh-shared", host="example.cloud.databricks.com")
    wh_other_id = get_warehouse("wh-other")
    wh_other_host = get_warehouse("wh-shared", host="https://other.cloud.databricks.com")

    assert wh_default is wh_explicit
    assert wh_default is wh_with_host
    assert wh_other_id is not wh_default
    assert wh_other_host is not wh_default


def test_get_warehouse_aliases_config_host_when_env_host_unset(monkeypatch) -> None:
    monkeypatch.setenv("SQL_WAREHOUSE_ID", "wh-cfg")
    monkeypatch.delenv("DATABRICKS_HOST", raising=False)
    _install_fake_databricks(monkeypatch, host="https://cfg.cloud.databricks.com/")

    first = get_warehouse("")
    second = get_warehouse("wh-cfg")
    third = get_warehouse("wh-cfg", host="cfg.cloud.databricks.com")

    assert first is second
    assert first is third


def test_fifty_callbacks_reuse_bounded_sessions_with_zero_leaks_and_no_select_1(
    monkeypatch,
) -> None:
    monkeypatch.setenv("SQL_WAREHOUSE_ID", "wh-50")
    monkeypatch.setenv("DATABRICKS_HOST", "https://ws.cloud.databricks.com")
    monkeypatch.delenv("SQL_WAREHOUSE_TIMEOUT_SECONDS", raising=False)

    opened: list[_TrackedConnection] = []
    connect_calls: list[dict[str, object]] = []

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        connect_calls.append(
            {
                "server_hostname": server_hostname,
                "http_path": http_path,
                "access_token": access_token,
                **kwargs,
            }
        )
        conn = _TrackedConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    _install_fake_databricks(monkeypatch, connect_fn=fake_connect)

    instances = []
    for idx in range(50):
        wh = get_warehouse(warehouse_id="wh-50" if idx % 2 == 0 else "")
        instances.append(wh)
        frame = wh.query(f"SELECT {idx} AS val")
        assert len(frame) == 1

    assert len({id(inst) for inst in instances}) == 1
    # 50 sequential callbacks reuse a single pooled session rather than opening 50.
    assert len(opened) == 1
    assert connect_calls[0]["_socket_timeout"] == DEFAULT_SOCKET_TIMEOUT_SECONDS
    assert "credentials_provider" in connect_calls[0]
    # No unconditional SELECT 1 probe was sent on connection open.
    executed_sql = [sql for sql, _ in opened[0].statements]
    assert "SELECT 1" not in executed_sql
    assert len(executed_sql) == 50

    close_all_warehouses()
    assert opened[0].closed is True
    assert opened[0].close_count == 1
    assert get_warehouse("wh-50") is not instances[0]


def test_concurrent_threads_never_share_active_connection_and_respect_bound(monkeypatch) -> None:
    monkeypatch.setenv("SQL_WAREHOUSE_ID", "wh-concurrent")
    monkeypatch.setenv("DATABRICKS_HOST", "https://ws.cloud.databricks.com")

    opened: list[_TrackedConnection] = []
    opened_lock = threading.Lock()
    active_global = 0
    max_active_global = 0
    concurrency_violations: list[int] = []
    active_per_conn: dict[int, int] = {}

    class _ConcurrentCursor:
        def __init__(self, conn: _TrackedConnection) -> None:
            self._conn = conn
            self.description = [("val",)]
            self._value = 0

        def __enter__(self) -> _ConcurrentCursor:  # noqa: PYI034
            return self

        def __exit__(self, *exc) -> None:
            return None

        def execute(self, sql: str, parameters=None) -> None:
            nonlocal active_global, max_active_global
            with opened_lock:
                active_global += 1
                max_active_global = max(max_active_global, active_global)
                per_conn = active_per_conn.get(self._conn.conn_id, 0) + 1
                active_per_conn[self._conn.conn_id] = per_conn
                if per_conn > 1:
                    concurrency_violations.append(self._conn.conn_id)
            try:
                time.sleep(0.015)
                self._value = int(sql.split()[-1])
            finally:
                with opened_lock:
                    active_global -= 1
                    active_per_conn[self._conn.conn_id] -= 1

        def fetchall(self):
            return [(self._value,)]

    class _ConcurrentConnection(_TrackedConnection):
        def cursor(self) -> _ConcurrentCursor:
            assert not self.closed
            return _ConcurrentCursor(self)

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        with opened_lock:
            conn = _ConcurrentConnection(conn_id=len(opened) + 1)
            opened.append(conn)
            return conn

    _install_fake_databricks(monkeypatch, connect_fn=fake_connect)
    wh = WarehouseConnection(warehouse_id="wh-concurrent", max_connections=3, socket_timeout=5.0)

    def worker(task_id: int) -> int:
        frame = wh.query(f"SELECT {task_id}")
        return int(frame["val"].iloc[0])

    with ThreadPoolExecutor(max_workers=12) as executor:
        results = list(executor.map(worker, range(24)))

    assert results == list(range(24))
    assert concurrency_violations == []
    assert 1 <= len(opened) <= 3
    assert max_active_global <= 3

    wh.close()
    assert all(conn.closed for conn in opened)
    assert wh._open_count == 0


def test_pool_times_out_when_all_connections_are_busy(monkeypatch) -> None:
    started = threading.Event()
    release = threading.Event()
    opened: list[_TrackedConnection] = []

    def blocking_hook(_cursor, _sql, _params):
        started.set()
        release.wait(timeout=2.0)

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        conn = _TrackedConnection(conn_id=len(opened) + 1, execute_hook=blocking_hook)
        opened.append(conn)
        return conn

    _install_fake_databricks(monkeypatch, connect_fn=fake_connect)
    wh = WarehouseConnection(
        warehouse_id="wh-busy",
        host="ws.cloud.databricks.com",
        max_connections=1,
        socket_timeout=0.05,
    )

    errors: list[BaseException] = []

    def holder_worker() -> None:
        try:
            wh.query("SELECT 1")
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    holder = threading.Thread(target=holder_worker)
    holder.start()
    assert started.wait(timeout=2.0)
    try:
        with pytest.raises(TimeoutError, match="Timed out waiting"):
            wh.query("SELECT 2")
    finally:
        release.set()
        holder.join(timeout=2.0)

    assert not holder.is_alive()
    assert errors == []
    assert len(opened) == 1
    wh.close()
    assert opened[0].closed is True


def test_close_while_query_in_flight_closes_connection_on_checkin(monkeypatch) -> None:
    entered = threading.Event()
    proceed = threading.Event()
    opened: list[_TrackedConnection] = []

    def hook(_cursor, _sql, _params):
        entered.set()
        proceed.wait(timeout=2.0)

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        conn = _TrackedConnection(conn_id=len(opened) + 1, execute_hook=hook)
        opened.append(conn)
        return conn

    _install_fake_databricks(monkeypatch, connect_fn=fake_connect)
    wh = WarehouseConnection(warehouse_id="wh-inflight", host="ws.cloud.databricks.com")

    errors: list[BaseException] = []

    def inflight_worker() -> None:
        try:
            wh.query("SELECT 42")
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    worker = threading.Thread(target=inflight_worker)
    worker.start()
    assert entered.wait(timeout=2.0)

    wh.close()
    assert opened[0].closed is False  # Still in use by active worker.

    proceed.set()
    worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert errors == []
    assert opened[0].closed is True
    assert wh._open_count == 0
    assert wh._idle_connections == []


def test_reconnect_closes_replaced_connection_on_read_and_write_failures(monkeypatch) -> None:
    opened: list[_TrackedConnection] = []

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        # First connection fails once on read; second succeeds on read then fails on write.
        conn_num = len(opened) + 1
        conn = _TrackedConnection(conn_id=conn_num, fail_execute_count=1 if conn_num == 1 else 0)
        opened.append(conn)
        return conn

    _install_fake_databricks(monkeypatch, connect_fn=fake_connect)
    wh = WarehouseConnection(warehouse_id="wh-reconnect", host="ws.cloud.databricks.com")

    frame = wh.query("SELECT 10")
    assert len(frame) == 1
    assert len(opened) == 2
    assert opened[0].closed is True
    assert opened[1].closed is False

    # Now make the reused connection fail during a write: must close and NOT replay.
    opened[1].fail_execute_count = 1
    with pytest.raises(RuntimeError, match="connection reset"):
        wh.execute("INSERT INTO t VALUES (1)")
    assert opened[1].closed is True
    assert len(opened) == 2
    assert wh._open_count == 0
    assert wh._conn is None


def test_credentials_provider_connect_failure_falls_back_to_static_token(monkeypatch) -> None:
    monkeypatch.setenv("SQL_WAREHOUSE_TIMEOUT_SECONDS", "45")
    calls: list[dict[str, object]] = []
    opened: list[_TrackedConnection] = []

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        calls.append({"access_token": access_token, **kwargs})
        if "credentials_provider" in kwargs:
            raise RuntimeError("credentials_provider rejected")
        conn = _TrackedConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    _install_fake_databricks(monkeypatch, token="static-token-xyz", connect_fn=fake_connect)
    wh = WarehouseConnection(warehouse_id="wh-fallback", host="ws.cloud.databricks.com")

    frame = wh.query("SELECT 99")

    assert len(frame) == 1
    assert len(calls) == 2
    assert "credentials_provider" in calls[0]
    assert calls[0]["_socket_timeout"] == 45.0
    assert calls[1]["access_token"] == "static-token-xyz"
    assert calls[1]["_socket_timeout"] == 45.0
    assert [sql for sql, _ in opened[0].statements] == ["SELECT 99"]
    wh.close()


def test_credentials_provider_first_statement_auth_error_falls_back_to_static_token(
    monkeypatch,
) -> None:
    calls: list[dict[str, object]] = []
    opened: list[_TrackedConnection] = []

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        calls.append({"access_token": access_token, **kwargs})
        fail_first = "credentials_provider" in kwargs
        conn = _TrackedConnection(
            conn_id=len(opened) + 1,
            fail_execute_count=1 if fail_first else 0,
            fail_error_message="HTTP 401 Unauthorized",
        )
        opened.append(conn)
        return conn

    _install_fake_databricks(monkeypatch, token="deferred-static-token", connect_fn=fake_connect)
    wh = WarehouseConnection(warehouse_id="wh-deferred-auth", host="ws.cloud.databricks.com")

    frame = wh.query("SELECT 7")

    assert len(frame) == 1
    assert len(calls) == 2
    assert "credentials_provider" in calls[0]
    assert calls[1]["access_token"] == "deferred-static-token"
    assert opened[0].closed is True
    assert opened[1].closed is False
    wh.close()
    assert opened[1].closed is True


def test_credentials_provider_failure_without_token_raises_clear_error(monkeypatch) -> None:
    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        raise RuntimeError("oauth failed")

    _install_fake_databricks(monkeypatch, token="", connect_fn=fake_connect)
    wh = WarehouseConnection(warehouse_id="wh-notoken", host="ws.cloud.databricks.com")

    with pytest.raises(RuntimeError, match="No Databricks auth token available"):
        wh.query("SELECT 1")
    assert wh._open_count == 0


def test_connect_omits_socket_timeout_when_connect_signature_forbids_it(monkeypatch) -> None:
    opened: list[_TrackedConnection] = []

    def strict_connect(*, server_hostname, http_path, access_token=None, credentials_provider=None):
        conn = _TrackedConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    _install_fake_databricks(monkeypatch, connect_fn=strict_connect)
    wh = WarehouseConnection(warehouse_id="wh-strict", host="ws.cloud.databricks.com")

    frame = wh.query("SELECT 1")
    assert len(frame) == 1
    assert len(opened) == 1
    wh.close()


def test_cached_query_is_not_populated_after_concurrent_invalidation(monkeypatch) -> None:
    entered = threading.Event()
    proceed = threading.Event()
    call_count = 0

    def hook(_cursor, sql, _params):
        nonlocal call_count
        if sql.startswith("SELECT"):
            call_count += 1
            if call_count == 1:
                entered.set()
                proceed.wait(timeout=2.0)

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        return _TrackedConnection(conn_id=1, execute_hook=hook)

    _install_fake_databricks(monkeypatch, connect_fn=fake_connect)
    wh = WarehouseConnection(
        warehouse_id="wh-cache", host="ws.cloud.databricks.com", max_connections=2
    )

    errors: list[BaseException] = []

    def reader_worker() -> None:
        try:
            wh.query("SELECT 1", cache=True)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    reader = threading.Thread(target=reader_worker)
    reader.start()
    assert entered.wait(timeout=2.0)

    # Write invalidates cache while the first cached read is still in flight.
    wh.execute("INSERT INTO t VALUES (1)")
    proceed.set()
    reader.join(timeout=2.0)

    assert not reader.is_alive()
    assert errors == []
    # Stale read result must not have been written into the cache.
    assert "SELECT 1" not in wh._cache
    wh.query("SELECT 1", cache=True)
    assert "SELECT 1" in wh._cache
    assert call_count == 2
    wh.close()


def test_to_dataframe_converts_decimal_column_when_row_zero_is_null() -> None:
    wh = WarehouseConnection.__new__(WarehouseConnection)
    cursor = SimpleNamespace(
        description=[("amount",), ("label",)],
        fetchall=lambda: [
            (None, "first"),
            (decimal.Decimal("1.50"), "second"),
            (None, None),
            (decimal.Decimal("2.25"), "fourth"),
        ],
    )

    frame = wh._to_dataframe(cursor)

    assert pd.api.types.is_float_dtype(frame["amount"])
    assert pd.isna(frame["amount"].iloc[0])
    assert frame["amount"].iloc[1] == pytest.approx(1.5)
    assert pd.isna(frame["amount"].iloc[2])
    assert frame["amount"].iloc[3] == pytest.approx(2.25)
    assert frame["label"].iloc[0] == "first"
    assert frame["label"].iloc[3] == "fourth"


def test_to_dataframe_handles_nan_pd_na_decimal_nan_and_nested_objects() -> None:
    wh = WarehouseConnection.__new__(WarehouseConnection)
    cursor = SimpleNamespace(
        description=[("metric",), ("all_null",), ("tags",), ("vec",), ("meta",)],
        fetchall=lambda: [
            (float("nan"), None, [1, 2], np.array([3, 4]), {"a": 1}),
            (pd.NA, None, None, None, None),
            (decimal.Decimal("3.75"), None, [5], np.array([6]), {"b": 2}),
            (decimal.Decimal("NaN"), None, [], np.array([]), {}),
        ],
    )

    frame = wh._to_dataframe(cursor)

    assert pd.api.types.is_float_dtype(frame["metric"])
    assert pd.isna(frame["metric"].iloc[0])
    assert pd.isna(frame["metric"].iloc[1])
    assert frame["metric"].iloc[2] == pytest.approx(3.75)
    assert pd.isna(frame["metric"].iloc[3])
    assert frame["all_null"].isna().all()
    assert frame["tags"].iloc[0] == [1, 2]
    assert frame["meta"].iloc[0] == {"a": 1}


def test_resolve_params_valid_cases() -> None:
    wh = WarehouseConnection.__new__(WarehouseConnection)

    assert wh._resolve_params("SELECT 1", ()) == ("SELECT 1", {})
    assert wh._resolve_params("SELECT * FROM t WHERE a = %s AND b = %s", ("x", None)) == (
        "SELECT * FROM t WHERE a = :p0 AND b = :p1",
        {"p0": "x", "p1": None},
    )


@pytest.mark.parametrize(
    ("sql", "params"),
    [
        ("SELECT * FROM t WHERE id = 1", ("unexpected",)),
        ("SELECT * FROM t WHERE id = %s", ()),
        ("SELECT * FROM t WHERE a = %s AND b = %s", (1,)),
        ("SELECT * FROM t WHERE a = %s", (1, 2)),
    ],
)
def test_resolve_params_raises_on_mismatch(sql: str, params: tuple) -> None:
    wh = WarehouseConnection.__new__(WarehouseConnection)

    with pytest.raises(ValueError, match="Parameter count mismatch"):
        wh._resolve_params(sql, params)


def test_query_and_execute_params_reject_silent_parameter_drop(monkeypatch) -> None:
    warehouse, log, _ = _make_connection(monkeypatch, fail_first=0)

    with pytest.raises(ValueError, match="Parameter count mismatch"):
        warehouse.query_params("SELECT 1", ("dropped",))
    with pytest.raises(ValueError, match="Parameter count mismatch"):
        warehouse.execute_params("DELETE FROM t WHERE id = %s", ())
    assert log == []


def test_user_warehouse_connection_compatibility(monkeypatch) -> None:
    from databricks import sql

    class _DecimalUserCursor:
        description = [("score",)]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def execute(self, statement: str, parameters=None) -> None:
            self._statement = statement

        def fetchall(self):
            return [(None,), (decimal.Decimal("0.85"),)]

    class _DecimalUserConnection:
        def __init__(self) -> None:
            self.closed = False

        def cursor(self):
            return _DecimalUserCursor()

        def close(self) -> None:
            self.closed = True

    created: list[_DecimalUserConnection] = []

    def fake_connect(*, server_hostname, http_path, access_token=None):
        conn = _DecimalUserConnection()
        created.append(conn)
        return conn

    monkeypatch.setattr(sql, "connect", fake_connect)

    user_wh = UserWarehouseConnection(
        access_token="user-tok",
        warehouse_id="wh-user",
        host="ws.cloud.databricks.com",
    )
    frame = user_wh.query("SELECT score FROM main.s.t", cache=True)
    cached = user_wh.query("SELECT score FROM main.s.t", cache=True)

    assert pd.api.types.is_float_dtype(frame["score"])
    assert pd.isna(frame["score"].iloc[0])
    assert frame["score"].iloc[1] == pytest.approx(0.85)
    assert cached.equals(frame)
    with pytest.raises(ValueError, match="Parameter count mismatch"):
        user_wh.query_params("SELECT 1", ("extra",))

    user_wh.close()
    assert len(created) == 1
    assert created[0].closed is True
    assert warehouse_module._warehouse_registry == {}


def test_static_token_reuse_does_not_poison_credentials_provider_verified_and_refreshes_on_401(
    monkeypatch,
) -> None:
    from databricks import sdk, sql
    from databricks.sdk import core

    tokens = iter(["token-v1", "token-v2"])
    calls: list[dict[str, object]] = []
    opened: list[_TrackedConnection] = []

    class _RotatingConfig:
        host = "https://ws.cloud.databricks.com"

        def authenticate(self) -> dict[str, str]:
            return {"Authorization": f"Bearer {next(tokens)}"}

    class _RotatingWorkspaceClient:
        def __init__(self, **_kwargs) -> None:
            self.config = _RotatingConfig()

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        calls.append({"access_token": access_token, **kwargs})
        if "credentials_provider" in kwargs:
            raise RuntimeError("credentials_provider rejected")
        conn = _TrackedConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    monkeypatch.setattr(core, "Config", _RotatingConfig)
    monkeypatch.setattr(sdk, "WorkspaceClient", _RotatingWorkspaceClient)
    monkeypatch.setattr(sql, "connect", fake_connect)

    wh = WarehouseConnection(warehouse_id="wh-static-refresh", host="ws.cloud.databricks.com")

    # First query falls back to static token-v1; must NOT mark credentials_provider verified.
    assert len(wh.query("SELECT 1")) == 1
    assert wh._credentials_provider_verified is False
    # Second query reuses idle static connection; must still NOT mark credentials_provider verified.
    assert len(wh.query("SELECT 2")) == 1
    assert wh._credentials_provider_verified is False
    assert len(opened) == 1

    # Simulate token-v1 expiry on the reused connection: must refresh via static token-v2.
    opened[0].fail_execute_count = 1
    opened[0].fail_error_message = "HTTP 401 Unauthorized"
    assert len(wh.query("SELECT 3")) == 1
    assert len(opened) == 2
    assert opened[0].closed is True
    assert calls[-1]["access_token"] == "token-v2"
    assert "credentials_provider" not in calls[-1]
    assert wh._credentials_provider_verified is False
    wh.close()


def test_non_auth_errors_and_timeouts_do_not_trigger_static_token_fallback(monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    def timeout_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        calls.append({"access_token": access_token, **kwargs})
        raise TimeoutError("connect timed out")

    _install_fake_databricks(monkeypatch, token="unused-token", connect_fn=timeout_connect)
    wh = WarehouseConnection(warehouse_id="wh-timeout", host="ws.cloud.databricks.com")
    with pytest.raises(TimeoutError, match="connect timed out"):
        wh.query("SELECT 1")
    # TimeoutError must not trigger static-token fallback or retry.
    assert len(calls) == 1

    # Non-auth connect error (network/warehouse stopped) must not fall back to static token.
    calls.clear()

    def network_error_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        calls.append({"access_token": access_token, **kwargs})
        raise ConnectionError("warehouse unreachable")

    _install_fake_databricks(monkeypatch, token="", connect_fn=network_error_connect)
    wh_net = WarehouseConnection(warehouse_id="wh-net", host="ws.cloud.databricks.com")
    with pytest.raises(ConnectionError, match="warehouse unreachable"):
        wh_net.query("SELECT 1")
    assert len(calls) == 2  # Initial attempt + single read retry, never static fallback.
    assert all("credentials_provider" in c for c in calls)


@pytest.mark.parametrize(
    "error_message",
    [
        "PARSE_SYNTAX_ERROR: syntax error at or near 'FROM' (line 1, pos 401)",
        "PERMISSION_DENIED: User does not have SELECT on table (HTTP 403 Forbidden)",
        "STORAGE_CREDENTIAL_NOT_FOUND: credential 'prod_s3' does not exist",
    ],
)
def test_sql_errors_with_401_403_or_credential_do_not_trigger_static_fallback(
    monkeypatch, error_message: str
) -> None:
    calls: list[dict[str, object]] = []

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        calls.append({"access_token": access_token, **kwargs})
        return _TrackedConnection(
            conn_id=len(calls),
            fail_execute_count=1,
            fail_error_message=error_message,
        )

    _install_fake_databricks(monkeypatch, token="static-tok", connect_fn=fake_connect)
    wh = WarehouseConnection(warehouse_id="wh-sqlerr", host="ws.cloud.databricks.com")
    with pytest.raises(RuntimeError):
        wh.query("SELECT 1")
    assert len(calls) == 2
    assert all("credentials_provider" in c for c in calls)
    assert all(c["access_token"] is None for c in calls)


def test_resolve_params_ignores_percent_s_inside_literals_identifiers_and_comments() -> None:
    wh = WarehouseConnection.__new__(WarehouseConnection)

    sql = (
        "SELECT '%s', 'it''s %s', '\\'%s', `col_%s`, \"%s\" "
        "-- comment %s\n"
        "/* block %s */ "
        "FROM t WHERE name LIKE '%score%' AND id = %s AND tag = %s"
    )
    resolved_sql, resolved_params = wh._resolve_params(sql, (42, "alpha"))
    assert resolved_params == {"p0": 42, "p1": "alpha"}
    assert "LIKE '%score%'" in resolved_sql
    assert "SELECT '%s', 'it''s %s', '\\'%s', `col_%s`, \"%s\"" in resolved_sql
    assert "-- comment %s\n" in resolved_sql
    assert "/* block %s */" in resolved_sql
    assert "AND id = :p0 AND tag = :p1" in resolved_sql

    # Literal '%s' with no real placeholders and empty params succeeds.
    assert wh._resolve_params("SELECT '%s'", ()) == ("SELECT '%s'", {})


def test_to_dataframe_handles_nat_snan_mixed_types_int_first_and_duplicate_columns() -> None:
    wh = WarehouseConnection.__new__(WarehouseConnection)
    cursor = SimpleNamespace(
        description=[
            ("with_nat",),
            ("with_snan",),
            ("int_then_dec",),
            ("mixed_str",),
            ("mixed_bool",),
            ("dup",),
            ("dup",),
        ],
        fetchall=lambda: [
            (pd.NaT, decimal.Decimal("sNaN"), 1, decimal.Decimal("1.5"), True, None, None),
            (
                decimal.Decimal("2.5"),
                decimal.Decimal("4.25"),
                decimal.Decimal("2.5"),
                "N/A",
                decimal.Decimal("1.0"),
                decimal.Decimal("3.0"),
                decimal.Decimal("7.0"),
            ),
        ],
    )

    frame = wh._to_dataframe(cursor)

    assert pd.api.types.is_float_dtype(frame["with_nat"])
    assert pd.isna(frame["with_nat"].iloc[0])
    assert frame["with_nat"].iloc[1] == pytest.approx(2.5)

    assert pd.api.types.is_float_dtype(frame["with_snan"])
    assert pd.isna(frame["with_snan"].iloc[0])
    assert frame["with_snan"].iloc[1] == pytest.approx(4.25)

    assert pd.api.types.is_float_dtype(frame["int_then_dec"])
    assert frame["int_then_dec"].tolist() == pytest.approx([1.0, 2.5])

    # Mixed non-numeric or bool columns must remain object without raising.
    assert frame["mixed_str"].dtype == object
    assert frame["mixed_str"].iloc[1] == "N/A"
    assert frame["mixed_bool"].dtype == object
    assert frame["mixed_bool"].iloc[0] is True

    # Both duplicate columns must be converted by position.
    assert pd.api.types.is_float_dtype(frame.iloc[:, 5])
    assert frame.iloc[1, 5] == pytest.approx(3.0)
    assert pd.api.types.is_float_dtype(frame.iloc[:, 6])
    assert frame.iloc[1, 6] == pytest.approx(7.0)


def test_failed_write_still_invalidates_query_cache(monkeypatch) -> None:
    opened: list[_TrackedConnection] = []

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        conn = _TrackedConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    _install_fake_databricks(monkeypatch, connect_fn=fake_connect)
    wh = WarehouseConnection(warehouse_id="wh-cache-fail", host="ws.cloud.databricks.com")

    wh.query("SELECT 1", cache=True)
    assert "SELECT 1" in wh._cache

    opened[0].fail_execute_count = 1
    with pytest.raises(RuntimeError):
        wh.execute("INSERT INTO t VALUES (1)")
    assert "SELECT 1" not in wh._cache
    wh.close()


def test_force_new_evicts_idle_connection_at_capacity_and_base_exception_releases_slot(
    monkeypatch,
) -> None:
    opened: list[_TrackedConnection] = []

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        conn = _TrackedConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    _install_fake_databricks(monkeypatch, connect_fn=fake_connect)
    wh = WarehouseConnection(
        warehouse_id="wh-evict",
        host="ws.cloud.databricks.com",
        max_connections=1,
        socket_timeout=1.0,
    )

    wh.query("SELECT 1")
    assert len(opened) == 1
    assert wh._open_count == 1
    assert len(wh._idle_connections) == 1

    # force_new at max_connections=1 must evict and close the idle connection.
    conn, gen, _mode = wh._checkout_connection(force_new=True)
    assert opened[0].closed is True
    assert len(opened) == 2
    assert conn is opened[1]
    assert wh._open_count == 1
    wh._checkin_connection(conn, gen)

    # BaseException inside cursor execution must discard connection and release pool slot.
    def raise_interrupt(_cursor):
        raise KeyboardInterrupt("aborted")

    with pytest.raises(KeyboardInterrupt):
        wh._execute_with_pooled_connection(raise_interrupt)
    assert opened[1].closed is True
    assert wh._open_count == 0
    assert wh._active_connections == {}
    assert wh._connection_auth_modes == {}
    wh.close()


def test_checkout_eviction_close_base_exception_preserves_pool_invariants(monkeypatch) -> None:
    class _CancellationError(BaseException):
        pass

    opened: list[_TrackedConnection] = []

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        conn = _TrackedConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    _install_fake_databricks(monkeypatch, connect_fn=fake_connect)
    wh = WarehouseConnection(
        warehouse_id="wh-evict-cancel",
        host="ws.cloud.databricks.com",
        max_connections=1,
        socket_timeout=0.2,
    )

    wh.query("SELECT 1")
    assert len(opened) == 1
    assert wh._open_count == 1
    assert len(wh._idle_connections) == 1

    def interrupt_close() -> None:
        raise _CancellationError("eviction close cancelled")

    monkeypatch.setattr(opened[0], "close", interrupt_close)

    with pytest.raises(_CancellationError, match="eviction close cancelled"):
        wh._checkout_connection(force_new=True)

    assert wh._open_count == 0
    assert wh._active_connections == {}
    assert wh._idle_connections == []
    assert wh._connection_auth_modes == {}

    conn, gen, _mode = wh._checkout_connection()
    assert conn is opened[1]
    assert wh._open_count == 1
    wh._checkin_connection(conn, gen)
    wh.close()
    assert wh._open_count == 0


def test_checkout_eviction_close_base_exception_notifies_blocked_waiter(monkeypatch) -> None:
    class _CancellationError(BaseException):
        pass

    evict_close_entered = threading.Event()
    allow_evict_close_raise = threading.Event()
    opened: list[_TrackedConnection] = []

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        conn = _TrackedConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    _install_fake_databricks(monkeypatch, connect_fn=fake_connect)
    wh = WarehouseConnection(
        warehouse_id="wh-evict-waiter",
        host="ws.cloud.databricks.com",
        max_connections=1,
        socket_timeout=0.5,
    )

    wh.query("SELECT 1")
    assert len(opened) == 1

    def blocking_cancel_close() -> None:
        evict_close_entered.set()
        assert allow_evict_close_raise.wait(timeout=2.0)
        raise _CancellationError("cancelled during eviction close")

    monkeypatch.setattr(opened[0], "close", blocking_cancel_close)

    evictor_errors: list[BaseException] = []
    waiter_errors: list[BaseException] = []
    waiter_result: list[tuple[object, int, str | None]] = []

    def evictor_worker() -> None:
        try:
            wh._checkout_connection(force_new=True)
        except BaseException as exc:
            evictor_errors.append(exc)

    def waiter_worker() -> None:
        try:
            waiter_result.append(wh._checkout_connection())
        except BaseException as exc:  # pragma: no cover - surfaced below
            waiter_errors.append(exc)

    evictor = threading.Thread(target=evictor_worker)
    evictor.start()
    assert evict_close_entered.wait(timeout=2.0)

    waiter = threading.Thread(target=waiter_worker)
    waiter.start()
    waiter.join(timeout=0.05)
    assert waiter.is_alive()

    allow_evict_close_raise.set()
    evictor.join(timeout=2.0)
    waiter.join(timeout=2.0)

    assert not evictor.is_alive()
    assert not waiter.is_alive()
    assert len(evictor_errors) == 1
    assert isinstance(evictor_errors[0], _CancellationError)
    assert waiter_errors == []
    assert len(waiter_result) == 1
    conn, gen, _mode = waiter_result[0]
    assert conn is opened[1]
    assert wh._open_count == 1

    wh._checkin_connection(conn, gen)
    wh.close()
    assert wh._open_count == 0
    assert wh._active_connections == {}
    assert wh._idle_connections == []


def test_find_sql_placeholders_and_resolve_params_handle_nested_block_comments() -> None:
    wh = WarehouseConnection.__new__(WarehouseConnection)

    nested = "SELECT /* outer /* inner */ %s still comment */ %s"
    assert warehouse_module._find_sql_placeholders(nested) == [nested.rindex("%s")]
    assert wh._resolve_params(nested, ("val",)) == (
        "SELECT /* outer /* inner */ %s still comment */ :p0",
        {"p0": "val"},
    )

    deep_nested = "SELECT /* a /* b /* c %s */ %s */ %s */ %s"
    assert warehouse_module._find_sql_placeholders(deep_nested) == [deep_nested.rindex("%s")]
    assert wh._resolve_params(deep_nested, (123,)) == (
        "SELECT /* a /* b /* c %s */ %s */ %s */ :p0",
        {"p0": 123},
    )

    adjacent = "SELECT /*/**/*/ %s"
    assert wh._resolve_params(adjacent, ("adj",)) == ("SELECT /*/**/*/ :p0", {"p0": "adj"})

    unclosed = "SELECT %s /* outer /* inner */ %s"
    assert warehouse_module._find_sql_placeholders(unclosed) == [unclosed.index("%s")]
    assert wh._resolve_params(unclosed, ("ok",)) == (
        "SELECT :p0 /* outer /* inner */ %s",
        {"p0": "ok"},
    )

    mixed = (
        "SELECT '/* %s */', 'it''s /* %s */', '\\'/* %s', "
        '`col_/*_%s`, "/* %s */" '
        "-- /* %s\n"
        "/* outer /* inner %s */ %s */ "
        "FROM t WHERE a = %s AND b = %s"
    )
    resolved_sql, resolved_params = wh._resolve_params(mixed, (1, 2))
    assert resolved_params == {"p0": 1, "p1": 2}
    prefix = "SELECT '/* %s */', 'it''s /* %s */', '\\'/* %s', `col_/*_%s`, \"/* %s */\""
    assert prefix in resolved_sql
    assert "-- /* %s\n" in resolved_sql
    assert "/* outer /* inner %s */ %s */" in resolved_sql
    assert resolved_sql.endswith("FROM t WHERE a = :p0 AND b = :p1")

    with pytest.raises(ValueError, match="Parameter count mismatch"):
        wh._resolve_params(nested, (1, 2))
    with pytest.raises(ValueError, match="Parameter count mismatch"):
        wh._resolve_params("SELECT /* outer /* inner */ %s still comment */", (1,))
    with pytest.raises(ValueError, match="Parameter count mismatch"):
        wh._resolve_params(nested, ())


def test_write_recovers_from_expired_idle_sessions_without_replaying_write(monkeypatch) -> None:
    monkeypatch.setattr(warehouse_module, "IDLE_PING_SECONDS", 0.0)
    opened: list[_TrackedConnection] = []

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        conn = _TrackedConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    _install_fake_databricks(monkeypatch, connect_fn=fake_connect)
    wh = WarehouseConnection(
        warehouse_id="wh-expired-idle",
        host="ws.cloud.databricks.com",
        max_connections=3,
        socket_timeout=5.0,
    )

    # Seed 3 idle sessions in the pool at capacity.
    checked_out = [wh._checkout_connection() for _ in range(3)]
    for conn, gen, _mode in checked_out:
        wh._checkin_connection(conn, gen)
    assert len(opened) == 3
    assert len(wh._idle_connections) == 3

    def expire_all_idle() -> None:
        for idle_conn in wh._idle_connections:
            assert isinstance(idle_conn, _TrackedConnection)
            idle_conn.fail_execute_count = 10
            idle_conn.fail_error_message = "INVALID_STATE: Invalid SessionHandle"

    expire_all_idle()
    wh.execute("INSERT INTO t VALUES (1)")
    assert opened[2].closed is True
    assert opened[2].statements == [("SELECT 1", None)]
    assert opened[3].statements == [("INSERT INTO t VALUES (1)", None)]

    expire_all_idle()
    wh.execute_params("INSERT INTO t VALUES (%s)", (2,))
    assert opened[3].closed is True
    assert opened[3].statements[-1] == ("SELECT 1", None)
    assert opened[4].statements == [("INSERT INTO t VALUES (:p0)", {"p0": 2})]

    expire_all_idle()
    wh.execute("INSERT INTO t VALUES (3)")
    assert opened[4].closed is True
    assert opened[4].statements[-1] == ("SELECT 1", None)
    assert opened[5].statements == [("INSERT INTO t VALUES (3)", None)]

    expire_all_idle()
    wh.execute_params("INSERT INTO t VALUES (%s, %s)", (4, "four"))
    assert opened[5].closed is True
    assert opened[5].statements[-1] == ("SELECT 1", None)
    assert opened[6].statements == [("INSERT INTO t VALUES (:p0, :p1)", {"p0": 4, "p1": "four"})]

    all_statements = [stmt for conn in opened for stmt in conn.statements]
    expected_writes = [
        ("INSERT INTO t VALUES (1)", None),
        ("INSERT INTO t VALUES (:p0)", {"p0": 2}),
        ("INSERT INTO t VALUES (3)", None),
        ("INSERT INTO t VALUES (:p0, :p1)", {"p0": 4, "p1": "four"}),
    ]
    for expected in expected_writes:
        assert [stmt for stmt in all_statements if stmt[0] == expected[0]] == [expected]

    wh.close()
    assert wh._last_used == {}
    assert wh._open_count == 0
    assert all(conn.closed for conn in opened)


def test_idle_ping_skips_fresh_and_recently_used_connections(monkeypatch) -> None:
    # Ensure instances built with object.__new__ initialize _last_used safely.
    bare = WarehouseConnection.__new__(WarehouseConnection)
    bare._ensure_runtime_state()
    assert bare._last_used == {}

    now = [1000.0]
    monkeypatch.setattr(warehouse_module.time, "monotonic", lambda: now[0])
    opened: list[_TrackedConnection] = []

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        conn = _TrackedConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    _install_fake_databricks(monkeypatch, connect_fn=fake_connect)
    wh = WarehouseConnection(
        warehouse_id="wh-ping-age",
        host="ws.cloud.databricks.com",
        max_connections=2,
        socket_timeout=5.0,
    )

    # Fresh connection: no SELECT 1 ping.
    wh.execute("INSERT INTO t VALUES (1)")
    assert len(opened) == 1
    assert opened[0].statements == [("INSERT INTO t VALUES (1)", None)]

    # Recently used idle connection (< IDLE_PING_SECONDS): no SELECT 1 ping.
    now[0] += IDLE_PING_SECONDS - 1.0
    wh.execute_params("INSERT INTO t VALUES (%s)", (2,))
    assert len(opened) == 1
    assert [sql for sql, _ in opened[0].statements] == [
        "INSERT INTO t VALUES (1)",
        "INSERT INTO t VALUES (:p0)",
    ]

    # Aged live idle connection (>= IDLE_PING_SECONDS): pings SELECT 1 and reuses session.
    now[0] += IDLE_PING_SECONDS
    wh.execute("INSERT INTO t VALUES (3)")
    assert len(opened) == 1
    assert [sql for sql, _ in opened[0].statements] == [
        "INSERT INTO t VALUES (1)",
        "INSERT INTO t VALUES (:p0)",
        "SELECT 1",
        "INSERT INTO t VALUES (3)",
    ]

    # Aged expired idle connection: ping fails, discards session, writes once on fresh session.
    now[0] += IDLE_PING_SECONDS + 5.0
    opened[0].fail_execute_count = 10
    opened[0].fail_error_message = "INVALID_STATE: Invalid SessionHandle"
    wh.execute("INSERT INTO t VALUES (4)")
    assert len(opened) == 2
    assert opened[0].closed is True
    assert opened[0].statements[-1] == ("SELECT 1", None)
    assert opened[1].statements == [("INSERT INTO t VALUES (4)", None)]

    wh.close()
    assert wh._last_used == {}
    assert wh._open_count == 0
    assert opened[1].closed is True


def test_execute_batch_respects_255_parameter_cap(monkeypatch) -> None:
    opened: list[_TrackedConnection] = []

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        conn = _TrackedConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    _install_fake_databricks(monkeypatch, connect_fn=fake_connect)
    wh = WarehouseConnection(
        warehouse_id="wh-batch-cap",
        host="ws.cloud.databricks.com",
    )

    # Wide table: 19 columns, 50 rows, default batch_size=200 -> 13 rows/stmt (247 params).
    wide_rows = [tuple(f"r{r}_c{c}" for c in range(19)) for r in range(50)]
    wh.execute_batch("INSERT INTO wide VALUES", wide_rows)
    stmts = list(opened[0].statements)
    assert len(stmts) == 4
    wide_param_counts = [len(params) for _, params in stmts]
    wide_row_counts = [len({key.split("_")[0] for key in params}) for _, params in stmts]
    assert wide_row_counts == [13, 13, 13, 11]
    assert wide_param_counts == [247, 247, 247, 209]
    assert all(count <= MAX_PARAMETERS_PER_STATEMENT for count in wide_param_counts)

    # Medium table: 10 columns, 60 rows, batch_size=200 -> 25 rows/stmt (250 params).
    opened[0].statements.clear()
    med_rows = [tuple(range(r * 10, (r + 1) * 10)) for r in range(60)]
    wh.execute_batch("INSERT INTO med VALUES", med_rows, batch_size=200)
    stmts = list(opened[0].statements)
    assert len(stmts) == 3
    med_param_counts = [len(params) for _, params in stmts]
    med_row_counts = [len({key.split("_")[0] for key in params}) for _, params in stmts]
    assert med_row_counts == [25, 25, 10]
    assert med_param_counts == [250, 250, 100]
    assert all(count <= MAX_PARAMETERS_PER_STATEMENT for count in med_param_counts)

    # Explicit smaller batch_size: 5 columns, 25 rows, batch_size=10 -> 10 rows/stmt (50 params).
    opened[0].statements.clear()
    small_rows = [tuple(range(5)) for _ in range(25)]
    wh.execute_batch("INSERT INTO small VALUES", small_rows, batch_size=10)
    stmts = list(opened[0].statements)
    assert len(stmts) == 3
    small_param_counts = [len(params) for _, params in stmts]
    small_row_counts = [len({key.split("_")[0] for key in params}) for _, params in stmts]
    assert small_row_counts == [10, 10, 5]
    assert small_param_counts == [50, 50, 25]

    # Single row exceeding 255 columns still executes once without looping infinitely.
    opened[0].statements.clear()
    oversized_row = tuple(range(MAX_PARAMETERS_PER_STATEMENT + 45))
    wh.execute_batch("INSERT INTO ultrawide VALUES", [oversized_row])
    stmts = list(opened[0].statements)
    assert len(stmts) == 1
    assert len(stmts[0][1]) == MAX_PARAMETERS_PER_STATEMENT + 45

    # Empty tuples, batch_size=0, and variable-width rows are handled cleanly.
    opened[0].statements.clear()
    wh.execute_batch("INSERT INTO empty_cols VALUES", [(), ()])
    assert opened[0].statements == [("INSERT INTO empty_cols VALUES (), ()", {})]

    opened[0].statements.clear()
    wh.execute_batch("INSERT INTO zero_cap VALUES", [(1,), (2,), (3,)], batch_size=0)
    assert [len(params) for _, params in opened[0].statements] == [1, 1, 1]

    opened[0].statements.clear()
    variable_rows = [
        tuple(range(150)),
        tuple(range(100)),
        tuple(range(10)),
        tuple(range(250)),
    ]
    wh.execute_batch("INSERT INTO var_width VALUES", variable_rows, batch_size=200)
    var_param_counts = [len(params) for _, params in opened[0].statements]
    assert var_param_counts == [250, 10, 250]
    assert all(count <= MAX_PARAMETERS_PER_STATEMENT for count in var_param_counts)

    wh.close()


def test_idle_ping_base_exception_discards_connection_without_running_write(monkeypatch) -> None:
    class _PingCancelled(BaseException):
        pass

    now = [1000.0]
    monkeypatch.setattr(warehouse_module.time, "monotonic", lambda: now[0])
    opened: list[_TrackedConnection] = []

    def fake_connect(*, server_hostname, http_path, access_token=None, **kwargs):
        conn = _TrackedConnection(conn_id=len(opened) + 1)
        opened.append(conn)
        return conn

    _install_fake_databricks(monkeypatch, connect_fn=fake_connect)
    wh = WarehouseConnection(
        warehouse_id="wh-ping-cancel",
        host="ws.cloud.databricks.com",
        max_connections=1,
        socket_timeout=5.0,
    )

    # Active read clears _last_used while checked out, then records it on checkin.
    observed_last_used_during_read: list[dict[int, float]] = []

    def read_hook(_cursor, _sql, _params) -> None:
        observed_last_used_during_read.append(dict(wh._last_used))

    wh.query("SELECT 1")
    opened[0].execute_hook = read_hook
    wh.query("SELECT 2")
    assert observed_last_used_during_read == [{}]
    assert id(opened[0]) in wh._last_used

    def cancel_on_ping(_cursor, sql, _params) -> None:
        if sql == "SELECT 1":
            raise _PingCancelled("cancelled during ping")

    opened[0].execute_hook = cancel_on_ping
    now[0] += IDLE_PING_SECONDS + 1.0

    write_calls: list[str] = []
    with pytest.raises(_PingCancelled, match="cancelled during ping"):
        wh._run_once(lambda _cursor: write_calls.append("ran"))

    assert write_calls == []
    assert opened[0].closed is True
    assert wh._open_count == 0
    assert wh._active_connections == {}
    assert wh._last_used == {}

    # Pool slot was released, so a subsequent write opens a fresh session and succeeds.
    wh.execute("INSERT INTO t VALUES (9)")
    assert len(opened) == 2
    assert opened[1].statements == [("INSERT INTO t VALUES (9)", None)]
    wh.close()
