from __future__ import annotations

import atexit
import decimal
import inspect
import logging
import math
import os
import re
import threading
import time
from collections.abc import Sequence

import numpy as np
import pandas as pd

from model_landscape.services.sql_utils import quote_table

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONNECTIONS = 8
DEFAULT_SOCKET_TIMEOUT_SECONDS = 120.0
IDLE_PING_SECONDS = 60.0
# Databricks SQL Connector enforces a 255-parameter limit per statement.
MAX_PARAMETERS_PER_STATEMENT = 255

_AUTH_ERROR_PATTERN = re.compile(
    r"\bunauthorized\b"
    r"|(?:http|status(?:\s+code)?)\s*[:=]?\s*401\b"
    r"|\bauthentication(?:\s+failed|\s+error)?\b"
    r"|\boauth\b"
    r"|\binvalid\s+(?:access\s+)?token\b"
    r"|\btoken\s+(?:is\s+|has\s+)?expired\b"
    r"|\bcredentials_provider\b"
    r"|\bcredentials?\s+provider\b",
    re.IGNORECASE,
)


def _find_sql_placeholders(sql: str) -> list[int]:
    """Return start indices of ``%s`` placeholders outside quotes and comments."""
    offsets: list[int] = []
    index = 0
    length = len(sql)
    while index < length:
        ch = sql[index]
        if ch in ("'", '"'):
            quote = ch
            index += 1
            while index < length:
                cur = sql[index]
                if cur == "\\" and index + 1 < length:
                    index += 2
                    continue
                if cur == quote:
                    if index + 1 < length and sql[index + 1] == quote:
                        index += 2
                        continue
                    index += 1
                    break
                index += 1
            continue
        if ch == "`":
            index += 1
            while index < length:
                if sql[index] == "`":
                    if index + 1 < length and sql[index + 1] == "`":
                        index += 2
                        continue
                    index += 1
                    break
                index += 1
            continue
        if ch == "-" and index + 1 < length and sql[index + 1] == "-":
            newline = sql.find("\n", index + 2)
            if newline == -1:
                break
            index = newline + 1
            continue
        if ch == "/" and index + 1 < length and sql[index + 1] == "*":
            depth = 1
            index += 2
            while index < length and depth > 0:
                if sql[index] == "/" and index + 1 < length and sql[index + 1] == "*":
                    depth += 1
                    index += 2
                    continue
                if sql[index] == "*" and index + 1 < length and sql[index + 1] == "/":
                    depth -= 1
                    index += 2
                    continue
                index += 1
            continue
        if ch == "%" and index + 1 < length and sql[index + 1] == "s":
            offsets.append(index)
            index += 2
            continue
        index += 1
    return offsets


def _normalize_host(raw_host: str | None) -> str:
    return (raw_host or "").strip().replace("https://", "").replace("http://", "").rstrip("/")


def _env_positive_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s=%r is not a valid integer; using default %s", name, raw, default)
        return default
    if value < 1:
        logger.warning("%s=%r is below minimum 1; using default %s", name, raw, default)
        return default
    return value


def _env_positive_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("%s=%r is not a valid number; using default %s", name, raw, default)
        return default
    if not math.isfinite(value) or value <= 0:
        logger.warning("%s=%r must be positive; using default %s", name, raw, default)
        return default
    return value


def _close_raw_connection(conn: object) -> None:
    if conn is None:
        return
    close_fn = getattr(conn, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:  # pragma: no cover - best effort cleanup
            logger.debug("Closing SQL warehouse connection failed", exc_info=True)


def _connect_timeout_kwargs(connect_fn, timeout_seconds: float | None) -> dict[str, object]:
    if timeout_seconds is None:
        return {}
    try:
        signature = inspect.signature(connect_fn)
    except (TypeError, ValueError):
        return {}
    params = signature.parameters
    if "_socket_timeout" in params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    ):
        return {"_socket_timeout": timeout_seconds}
    return {}


def _is_null_scalar(value: object) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, decimal.Decimal):
        return value.is_nan()
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return isinstance(result, (bool, np.bool_)) and bool(result)


def _try_convert_decimal_series(series: pd.Series) -> pd.Series | None:
    if series.dtype != object:
        return None
    has_decimal = False
    converted: list[float] = []
    for value in series:
        if isinstance(value, decimal.Decimal):
            has_decimal = True
            converted.append(np.nan if value.is_nan() else float(value))
        elif _is_null_scalar(value):
            converted.append(np.nan)
        elif isinstance(value, bool):
            return None
        elif isinstance(value, (int, float, np.integer, np.floating)):
            converted.append(float(value))
        else:
            return None
    if not has_decimal:
        return None
    return pd.Series(converted, index=series.index, dtype=float)


def _looks_like_auth_error(error: BaseException) -> bool:
    return bool(_AUTH_ERROR_PATTERN.search(str(error)))


class WarehouseConnection:
    _init_lock = threading.Lock()

    def __init__(
        self,
        warehouse_id: str = "",
        host: str = "",
        *,
        max_connections: int | None = None,
        socket_timeout: float | None = None,
    ):
        from databricks.sdk.core import Config

        self._cfg = Config()
        self._warehouse_id = (warehouse_id or os.getenv("SQL_WAREHOUSE_ID", "")).strip()
        self._http_path = f"/sql/1.0/warehouses/{self._warehouse_id}"
        raw_host = host or self._cfg.host or ""
        self._host = _normalize_host(raw_host)
        self._conn = None
        self._cache: dict[str, pd.DataFrame] = {}
        self._init_runtime_state(
            max_connections=max_connections,
            socket_timeout=socket_timeout,
        )

    def _init_runtime_state(
        self,
        *,
        max_connections: int | None = None,
        socket_timeout: float | None = None,
    ) -> None:
        resolved_max = (
            max_connections
            if max_connections is not None
            else _env_positive_int("SQL_WAREHOUSE_MAX_CONNECTIONS", DEFAULT_MAX_CONNECTIONS)
        )
        if resolved_max < 1:
            raise ValueError("max_connections must be at least 1")
        resolved_timeout = (
            float(socket_timeout)
            if socket_timeout is not None
            else _env_positive_float(
                "SQL_WAREHOUSE_TIMEOUT_SECONDS", DEFAULT_SOCKET_TIMEOUT_SECONDS
            )
        )
        if not math.isfinite(resolved_timeout) or resolved_timeout <= 0:
            raise ValueError("socket_timeout must be a positive finite number")
        self._max_connections = resolved_max
        self._socket_timeout = resolved_timeout
        self._cache_lock = threading.RLock()
        self._cache_version = 0
        self._pool_lock = threading.RLock()
        self._pool_cond = threading.Condition(self._pool_lock)
        self._idle_connections: list[object] = []
        self._active_connections: dict[int, object] = {}
        self._connection_auth_modes: dict[int, str] = {}
        self._last_used: dict[int, float] = {}
        self._open_count = 0
        self._pool_generation = 0
        self._credentials_provider_verified = False
        self._runtime_state_ready = True

    def _ensure_runtime_state(self) -> None:
        if self.__dict__.get("_runtime_state_ready", False) and "_last_used" in self.__dict__:
            return
        with WarehouseConnection._init_lock:
            if not self.__dict__.get("_runtime_state_ready", False):
                if "_cache" not in self.__dict__:
                    self._cache = {}
                if "_conn" not in self.__dict__:
                    self._conn = None
                self._init_runtime_state()
            elif "_last_used" not in self.__dict__:
                self._last_used = {}

    def _invalidate_cache(self) -> None:
        self._ensure_runtime_state()
        with self._cache_lock:
            self._cache_version += 1
            self._cache.clear()

    @property
    def configured(self) -> bool:
        return bool(self._warehouse_id)

    def _uses_custom_get_connection(self) -> bool:
        return getattr(self._get_connection, "__func__", None) is not _DEFAULT_GET_CONNECTION

    def _sync_conn_attr_locked(self) -> None:
        self._conn = self._idle_connections[-1] if self._idle_connections else None

    def _open_connection(self, *, prefer_static_token: bool = False):
        self._ensure_runtime_state()
        if not self._warehouse_id:
            raise RuntimeError("SQL_WAREHOUSE_ID is not configured")
        from databricks import sql
        from databricks.sdk import WorkspaceClient

        workspace = WorkspaceClient()
        host = self._host or _normalize_host(workspace.config.host)
        self._host = host
        base_kwargs: dict[str, object] = {
            "server_hostname": host,
            "http_path": self._http_path,
            **_connect_timeout_kwargs(sql.connect, self._socket_timeout),
        }

        if not prefer_static_token:
            try:
                conn = sql.connect(
                    **base_kwargs,
                    credentials_provider=lambda: workspace.config.authenticate,
                )
            except TimeoutError:
                raise
            except TypeError as error:
                if "credentials_provider" not in str(error):
                    raise
                logger.warning("credentials_provider unsupported by connector: %s", error)
                return self._connect_with_static_token(sql, workspace, base_kwargs, cause=error)
            except Exception as error:
                if not _looks_like_auth_error(error):
                    raise
                logger.warning("credentials_provider connection failed: %s", error)
                return self._connect_with_static_token(sql, workspace, base_kwargs, cause=error)
            with self._pool_lock:
                self._connection_auth_modes[id(conn)] = "credentials_provider"
            return conn

        return self._connect_with_static_token(sql, workspace, base_kwargs, cause=None)

    def _connect_with_static_token(
        self,
        sql_module,
        workspace,
        base_kwargs: dict[str, object],
        *,
        cause: Exception | None,
    ):
        headers = workspace.config.authenticate()
        token = headers.get("Authorization", "").replace("Bearer ", "").strip()
        if not token:
            error = RuntimeError("No Databricks auth token available for SQL connection")
            if cause is not None:
                raise error from cause
            raise error
        conn = sql_module.connect(
            **base_kwargs,
            access_token=token,
        )
        with self._pool_lock:
            self._connection_auth_modes[id(conn)] = "static_token"
        return conn

    def _get_connection(self):
        self._ensure_runtime_state()
        with self._pool_lock:
            if self._conn is None:
                self._conn = self._open_connection()
            return self._conn

    def _checkout_connection(
        self,
        *,
        force_new: bool = False,
        prefer_static_token: bool = False,
    ) -> tuple[object, int, str | None]:
        self._ensure_runtime_state()
        deadline = time.monotonic() + self._socket_timeout
        evicted: object | None = None
        generation = 0

        with self._pool_cond:
            while True:
                if not force_new and not prefer_static_token and self._idle_connections:
                    conn = self._idle_connections.pop()
                    self._active_connections[id(conn)] = conn
                    auth_mode = self._connection_auth_modes.get(id(conn))
                    self._sync_conn_attr_locked()
                    return conn, self._pool_generation, auth_mode

                if (
                    (force_new or prefer_static_token)
                    and self._idle_connections
                    and self._open_count >= self._max_connections
                ):
                    evicted = self._idle_connections.pop(0)
                    self._connection_auth_modes.pop(id(evicted), None)
                    self._last_used.pop(id(evicted), None)
                    self._open_count = max(0, self._open_count - 1)
                    self._sync_conn_attr_locked()

                if self._open_count < self._max_connections:
                    self._open_count += 1
                    generation = self._pool_generation
                    break

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        "Timed out waiting for an available SQL warehouse connection"
                    )
                self._pool_cond.wait(timeout=remaining)

        conn: object | None = None
        try:
            if evicted is not None:
                _close_raw_connection(evicted)
            conn = self._open_connection(prefer_static_token=prefer_static_token)
            with self._pool_cond:
                self._active_connections[id(conn)] = conn
                self._last_used.pop(id(conn), None)
                auth_mode = self._connection_auth_modes.get(id(conn))
        except BaseException:
            with self._pool_cond:
                if conn is not None:
                    self._active_connections.pop(id(conn), None)
                    self._connection_auth_modes.pop(id(conn), None)
                    self._last_used.pop(id(conn), None)
                self._open_count = max(0, self._open_count - 1)
                self._pool_cond.notify()
            if conn is not None:
                _close_raw_connection(conn)
            raise

        return conn, generation, auth_mode

    def _pop_last_used(self, conn: object) -> float | None:
        self._ensure_runtime_state()
        with self._pool_cond:
            return self._last_used.pop(id(conn), None)

    def _checkin_connection(self, conn: object, generation: int) -> None:
        self._ensure_runtime_state()
        should_close = False
        with self._pool_cond:
            removed = self._active_connections.pop(id(conn), None)
            if (
                removed is None
                or generation != self._pool_generation
                or len(self._idle_connections) >= self._max_connections
            ):
                if removed is not None:
                    self._open_count = max(0, self._open_count - 1)
                self._connection_auth_modes.pop(id(conn), None)
                self._last_used.pop(id(conn), None)
                should_close = True
            else:
                self._idle_connections.append(conn)
                self._last_used[id(conn)] = time.monotonic()
                self._sync_conn_attr_locked()
            self._pool_cond.notify()
        if should_close:
            _close_raw_connection(conn)

    def _discard_connection(self, conn: object | None) -> None:
        if conn is None:
            return
        self._ensure_runtime_state()
        with self._pool_cond:
            removed = self._active_connections.pop(id(conn), None)
            if removed is not None:
                self._open_count = max(0, self._open_count - 1)
            self._connection_auth_modes.pop(id(conn), None)
            self._last_used.pop(id(conn), None)
            if self._conn is conn:
                self._sync_conn_attr_locked()
            self._pool_cond.notify()
        _close_raw_connection(conn)

    def close(self) -> None:
        """Close all idle connections and mark in-flight connections for close on checkin."""
        self._ensure_runtime_state()
        to_close: list[object] = []
        seen_ids: set[int] = set()
        with self._pool_cond:
            self._pool_generation += 1
            while self._idle_connections:
                conn = self._idle_connections.pop()
                self._open_count = max(0, self._open_count - 1)
                self._connection_auth_modes.pop(id(conn), None)
                self._last_used.pop(id(conn), None)
                if id(conn) not in seen_ids:
                    seen_ids.add(id(conn))
                    to_close.append(conn)
            legacy_conn = self._conn
            self._conn = None
            if (
                legacy_conn is not None
                and id(legacy_conn) not in seen_ids
                and id(legacy_conn) not in self._active_connections
            ):
                self._connection_auth_modes.pop(id(legacy_conn), None)
                self._last_used.pop(id(legacy_conn), None)
                seen_ids.add(id(legacy_conn))
                to_close.append(legacy_conn)
            if not self._active_connections:
                self._last_used.clear()
            self._pool_cond.notify_all()
        for conn in to_close:
            _close_raw_connection(conn)

    def _reset_legacy_connection(self, conn: object | None) -> None:
        with self._pool_lock:
            current = self._conn
            self._conn = None
        target = conn if conn is not None else current
        _close_raw_connection(target)
        if current is not None and current is not target:
            _close_raw_connection(current)

    def _execute_with_pooled_connection(
        self,
        fn,
        *,
        force_new: bool = False,
        prefer_static_token: bool = False,
    ) -> tuple[object, str | None]:
        conn, generation, auth_mode = self._checkout_connection(
            force_new=force_new,
            prefer_static_token=prefer_static_token,
        )
        try:
            self._pop_last_used(conn)
            with conn.cursor() as cursor:
                result = fn(cursor)
        except BaseException:
            self._discard_connection(conn)
            raise
        if auth_mode == "credentials_provider":
            self._credentials_provider_verified = True
        self._checkin_connection(conn, generation)
        return result, auth_mode

    def _retry_legacy(self, fn):
        with self._pool_lock:
            conn = None
            try:
                conn = self._get_connection()
                with conn.cursor() as cursor:
                    return fn(cursor)
            except Exception as error:
                logger.warning("SQL read failed, reconnecting and retrying once: %s", error)
                self._reset_legacy_connection(conn)
                conn = self._get_connection()
                with conn.cursor() as cursor:
                    return fn(cursor)

    def _retry(self, fn):
        """Run a read-only statement, reconnecting and retrying once on failure.

        Only use this for statements that are safe to run twice (SELECT,
        SHOW, DESCRIBE). Writes go through ``_run_once``.
        """
        self._ensure_runtime_state()
        if self._uses_custom_get_connection():
            return self._retry_legacy(fn)
        try:
            result, _auth_mode = self._execute_with_pooled_connection(fn, force_new=False)
            return result
        except TimeoutError:
            raise
        except Exception as error:
            logger.warning("SQL read failed, reconnecting and retrying once: %s", error)
            prefer_static = not self._credentials_provider_verified and _looks_like_auth_error(
                error
            )
            result, _auth_mode = self._execute_with_pooled_connection(
                fn,
                force_new=True,
                prefer_static_token=prefer_static,
            )
            return result

    def _run_once_legacy(self, fn):
        with self._pool_lock:
            conn = None
            try:
                conn = self._get_connection()
                cursor_cm = conn.cursor()
            except Exception as error:
                logger.warning("SQL connection failed before write, reconnecting: %s", error)
                self._reset_legacy_connection(conn)
                conn = self._get_connection()
                cursor_cm = conn.cursor()
            try:
                with cursor_cm as cursor:
                    return fn(cursor)
            except Exception:
                # Close and drop a possibly broken connection so the next call
                # reconnects, but surface the error instead of replaying the write.
                self._reset_legacy_connection(conn)
                raise

    def _run_once(self, fn):
        """Run a write statement without retrying it.

        A failed INSERT/MERGE/UPDATE may already have been applied on the
        warehouse before the client saw the error, so replaying it could
        duplicate rows. Failures to open a connection, verify an aged idle
        session, or create a cursor are retried because the write statement
        has not been sent yet.
        """
        self._ensure_runtime_state()
        if self._uses_custom_get_connection():
            return self._run_once_legacy(fn)

        conn: object | None = None
        generation = 0
        auth_mode: str | None = None
        try:
            conn, generation, auth_mode = self._checkout_connection(force_new=False)
            last_used = self._pop_last_used(conn)
            if last_used is not None and (time.monotonic() - last_used) >= IDLE_PING_SECONDS:
                with conn.cursor() as ping_cursor:
                    ping_cursor.execute("SELECT 1")
                    ping_cursor.fetchall()
            cursor_cm = conn.cursor()
        except TimeoutError:
            if conn is not None:
                self._discard_connection(conn)
            raise
        except Exception as error:
            logger.warning("SQL connection failed before write, reconnecting: %s", error)
            if conn is not None:
                self._discard_connection(conn)
                conn = None
            prefer_static = (
                auth_mode == "static_token" or not self._credentials_provider_verified
            ) and _looks_like_auth_error(error)
            conn, generation, auth_mode = self._checkout_connection(
                force_new=True,
                prefer_static_token=prefer_static,
            )
            try:
                cursor_cm = conn.cursor()
            except BaseException:
                self._discard_connection(conn)
                raise
        except BaseException:
            if conn is not None:
                self._discard_connection(conn)
            raise

        try:
            with cursor_cm as cursor:
                result = fn(cursor)
        except BaseException:
            # Close and discard a possibly broken connection so the next call
            # reconnects, but surface the error instead of replaying the write.
            self._discard_connection(conn)
            raise
        if auth_mode == "credentials_provider":
            self._credentials_provider_verified = True
        self._checkin_connection(conn, generation)
        return result

    def _to_dataframe(self, cursor) -> pd.DataFrame:
        if cursor.description is None:
            return pd.DataFrame()
        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
        frame = pd.DataFrame(rows, columns=columns)
        if len(frame) == 0:
            return frame
        for col_idx in range(len(frame.columns)):
            converted = _try_convert_decimal_series(frame.iloc[:, col_idx])
            if converted is not None:
                frame.isetitem(col_idx, converted)
        return frame

    def query(self, sql: str, cache: bool = False) -> pd.DataFrame:
        self._ensure_runtime_state()
        cache_version = 0
        if cache:
            with self._cache_lock:
                cached = self._cache.get(sql)
                if cached is not None:
                    return cached.copy()
                cache_version = self._cache_version

        def run(cursor):
            cursor.execute(sql)
            return self._to_dataframe(cursor)

        frame = self._retry(run)
        if cache:
            with self._cache_lock:
                if self._cache_version == cache_version:
                    self._cache[sql] = frame.copy()
        return frame

    def _resolve_params(self, sql: str, params: Sequence[object] | None) -> tuple[str, dict]:
        params_tuple = tuple(params) if params else ()
        offsets = _find_sql_placeholders(sql)
        placeholder_count = len(offsets)
        if placeholder_count == 0 and not params_tuple:
            return sql, {}
        if placeholder_count != len(params_tuple):
            raise ValueError(
                f"Parameter count mismatch: expected {placeholder_count}, got {len(params_tuple)}"
            )
        param_dict: dict[str, object] = {}
        rebuilt: list[str] = []
        cursor_pos = 0
        for index, (offset, value) in enumerate(zip(offsets, params_tuple, strict=True)):
            key = f"p{index}"
            param_dict[key] = value
            rebuilt.append(sql[cursor_pos:offset])
            rebuilt.append(f":{key}")
            cursor_pos = offset + 2
        rebuilt.append(sql[cursor_pos:])
        return "".join(rebuilt), param_dict

    def query_params(self, sql: str, params: tuple) -> pd.DataFrame:
        resolved_sql, resolved = self._resolve_params(sql, params)

        def run(cursor):
            cursor.execute(resolved_sql, parameters=resolved)
            return self._to_dataframe(cursor)

        return self._retry(run)

    def execute(self, sql: str) -> None:
        try:
            self._run_once(lambda cursor: cursor.execute(sql))
        finally:
            self._invalidate_cache()

    def execute_params(self, sql: str, params: tuple) -> None:
        resolved_sql, resolved = self._resolve_params(sql, params)
        try:
            self._run_once(lambda cursor: cursor.execute(resolved_sql, parameters=resolved))
        finally:
            self._invalidate_cache()

    def execute_atomic_params(self, sql_body: str, params: tuple = ()) -> None:
        statement = sql_body.strip()
        if not statement.upper().startswith("BEGIN ATOMIC"):
            statement = f"BEGIN ATOMIC\n{statement}\nEND"
        self.execute_params(statement, params)

    def execute_batch(self, insert_template: str, rows: list[tuple], batch_size: int = 200) -> None:
        if not rows:
            return
        effective_row_cap = max(int(batch_size), 1)
        try:
            index = 0
            total_rows = len(rows)
            while index < total_rows:
                batch: list[tuple] = []
                param_count = 0
                while index < total_rows and len(batch) < effective_row_cap:
                    row = rows[index]
                    row_params = len(row)
                    if batch and param_count + row_params > MAX_PARAMETERS_PER_STATEMENT:
                        break
                    batch.append(row)
                    param_count += row_params
                    index += 1

                param_dict: dict[str, object] = {}
                placeholders: list[str] = []
                for row_index, row in enumerate(batch):
                    names: list[str] = []
                    for col_index, value in enumerate(row):
                        key = f"p{row_index}_{col_index}"
                        param_dict[key] = value
                        names.append(f":{key}")
                    placeholders.append("(" + ", ".join(names) + ")")
                sql = f"{insert_template} {', '.join(placeholders)}"
                self._run_once(
                    lambda cursor, statement=sql, parameters=param_dict: cursor.execute(
                        statement, parameters=parameters
                    )
                )
        finally:
            self._invalidate_cache()

    def describe_table(self, table_name: str, *, cache: bool = True) -> pd.DataFrame:
        quoted = quote_table(table_name)
        frame = self.query(f"DESCRIBE TABLE {quoted}", cache=cache)
        if frame.empty or "col_name" not in frame.columns:
            return pd.DataFrame(columns=["col_name", "data_type"])
        frame = frame[~frame["col_name"].astype(str).str.startswith("#", na=False)].copy()
        frame = frame[frame["col_name"].astype(str).str.strip() != ""]
        keep = [
            column for column in ("col_name", "data_type", "comment") if column in frame.columns
        ]
        return frame[keep].reset_index(drop=True)

    def get_columns(self, table_name: str, *, cache: bool = True) -> list[str]:
        frame = self.describe_table(table_name, cache=cache)
        if frame.empty:
            return []
        return [str(value) for value in frame["col_name"].tolist()]


_DEFAULT_GET_CONNECTION = WarehouseConnection._get_connection

_warehouse_registry: dict[tuple[str, str], WarehouseConnection] = {}
_warehouse_lock = threading.RLock()


def _resolve_registry_key(warehouse_id: str = "", host: str = "") -> tuple[str, str]:
    resolved_warehouse_id = (warehouse_id or os.getenv("SQL_WAREHOUSE_ID", "")).strip()
    resolved_host = _normalize_host(host or os.getenv("DATABRICKS_HOST", ""))
    return (resolved_warehouse_id, resolved_host)


def get_warehouse(warehouse_id: str = "", host: str = "") -> WarehouseConnection:
    key = _resolve_registry_key(warehouse_id=warehouse_id, host=host)
    with _warehouse_lock:
        instance = _warehouse_registry.get(key)
        if instance is not None:
            return instance
        resolved_warehouse_id, resolved_host = key
        instance = WarehouseConnection(
            warehouse_id=resolved_warehouse_id,
            host=resolved_host,
        )
        canonical_key = (resolved_warehouse_id, instance._host)
        existing = _warehouse_registry.get(canonical_key)
        if existing is not None:
            _warehouse_registry[key] = existing
            return existing
        _warehouse_registry[key] = instance
        if canonical_key != key:
            _warehouse_registry[canonical_key] = instance
        return instance


def close_all_warehouses() -> None:
    """Close and clear all pooled WarehouseConnection instances."""
    with _warehouse_lock:
        unique_instances: list[WarehouseConnection] = []
        seen: set[int] = set()
        for instance in _warehouse_registry.values():
            if id(instance) not in seen:
                seen.add(id(instance))
                unique_instances.append(instance)
        _warehouse_registry.clear()
    for instance in unique_instances:
        try:
            instance.close()
        except Exception:  # pragma: no cover - best effort cleanup
            logger.debug("Closing pooled warehouse connection failed", exc_info=True)


def reset_warehouse_cache() -> None:
    """Close and clear all cached WarehouseConnection instances."""
    close_all_warehouses()


atexit.register(close_all_warehouses)
