from __future__ import annotations

import atexit
import hashlib
import logging
import math
import re
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pandas as pd

from model_landscape.domain.models import MonitorConfig
from model_landscape.services.sql_utils import validate_single_identifier

logger = logging.getLogger(__name__)

CREDENTIAL_TTL_SECONDS = 2700.0
DEFAULT_MAX_CONNECTIONS = 8
DEFAULT_POOL_TIMEOUT_SECONDS = 30.0

_AUTH_ERROR_PATTERN = re.compile(
    r"password\s+authentication\s+failed"
    r"|authentication\s+(?:failed|error)"
    r"|invalid\s+authorization"
    r"|\b28p01\b"
    r"|\b28000\b"
    r"|\bunauthorized\b"
    r"|\boauth\b"
    r"|invalid\s+(?:access\s+)?token"
    r"|token\s+(?:is\s+|has\s+)?expired",
    re.IGNORECASE,
)


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value)


def _normalize_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        if value.tzinfo is None:
            return value.to_pydatetime().replace(tzinfo=UTC)
        return value.to_pydatetime()
    return value


def _column_name(column: Any) -> str:
    name = getattr(column, "name", None)
    if name is not None:
        return str(name)
    return str(column[0])


def _is_auth_error(error: BaseException) -> bool:
    sqlstate = str(getattr(error, "sqlstate", "") or "").upper()
    if sqlstate.startswith("28"):
        return True
    return bool(_AUTH_ERROR_PATTERN.search(str(error)))


def _is_missing_relation_error(error: BaseException) -> bool:
    sqlstate = str(getattr(error, "sqlstate", "") or "").upper()
    if sqlstate == "42P01":
        return True
    message = str(error).lower()
    return "undefinedtable" in message or ("relation" in message and "does not exist" in message)


def _is_connection_closed(conn: object) -> bool:
    return bool(getattr(conn, "closed", False)) or bool(getattr(conn, "broken", False))


def _close_raw_connection(conn: object | None) -> None:
    if conn is None:
        return
    close_fn = getattr(conn, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:  # pragma: no cover - best effort cleanup
            logger.debug("Closing Lakebase connection failed", exc_info=True)


class LakebaseTransaction:
    """Single-connection transactional executor yielded by ``LakebaseConnection.transaction()``."""

    def __init__(self, connection: Any) -> None:
        self._connection = connection

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with self._connection.cursor() as cursor:
            cursor.execute(sql, params)

    def execute_many(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
        if not rows:
            return
        with self._connection.cursor() as cursor:
            cursor.executemany(sql, rows)

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> pd.DataFrame:
        with self._connection.cursor() as cursor:
            cursor.execute(sql, params)
            if cursor.description is None:
                return pd.DataFrame()
            rows = cursor.fetchall()
            columns = [_column_name(column) for column in cursor.description]
        return pd.DataFrame(rows, columns=columns)


class LakebaseConnection:
    def __init__(
        self,
        *,
        instance_name: str = "",
        database_name: str = "",
        host: str = "",
        port: int = 5432,
        user: str = "",
        password: str = "",
        sslmode: str = "require",
        credential_ttl_seconds: float = CREDENTIAL_TTL_SECONDS,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        pool_timeout_seconds: float = DEFAULT_POOL_TIMEOUT_SECONDS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not math.isfinite(credential_ttl_seconds) or credential_ttl_seconds <= 0:
            raise ValueError("credential_ttl_seconds must be a positive finite number")
        if max_connections < 1:
            raise ValueError("max_connections must be at least 1")
        if not math.isfinite(pool_timeout_seconds) or pool_timeout_seconds <= 0:
            raise ValueError("pool_timeout_seconds must be a positive finite number")

        self._instance_name = instance_name.strip()
        self._database_name = database_name.strip()
        self._host = host.strip()
        self._port = int(port or 5432)
        self._user = user.strip()
        self._password = password.strip()
        self._sslmode = sslmode.strip() or "require"
        self._credential_ttl_seconds = float(credential_ttl_seconds)
        self._max_connections = int(max_connections)
        self._pool_timeout_seconds = float(pool_timeout_seconds)
        self._clock = clock or time.monotonic

        self._cache_lock = threading.RLock()
        self._cached_host = ""
        self._host_expires_at = 0.0
        self._cached_user = ""
        self._user_expires_at = 0.0
        self._cached_password = ""
        self._password_expires_at = 0.0
        self._password_generation = 0

        self._pool_lock = threading.RLock()
        self._pool_cond = threading.Condition(self._pool_lock)
        self._idle_connections: list[Any] = []
        self._active_connections: dict[int, Any] = {}
        self._connection_password_generations: dict[int, int] = {}
        self._open_count = 0
        self._pool_generation = 0

        with _lakebase_lock:
            _live_lakebase_connections.add(self)

    def __repr__(self) -> str:
        return (
            f"LakebaseConnection(instance_name={self._instance_name!r}, "
            f"database_name={self._database_name!r}, host={self._host!r}, port={self._port!r})"
        )

    @property
    def configured(self) -> bool:
        return bool(self._database_name and (self._host or self._instance_name))

    @classmethod
    def get_pooled(
        cls,
        *,
        instance_name: str = "",
        database_name: str = "",
        host: str = "",
        port: int = 5432,
        user: str = "",
        password: str = "",
        sslmode: str = "require",
    ) -> LakebaseConnection:
        return get_lakebase_connection(
            instance_name=instance_name,
            database_name=database_name,
            host=host,
            port=port,
            user=user,
            password=password,
            sslmode=sslmode,
        )

    def invalidate_credentials(
        self,
        *,
        include_metadata: bool = False,
        expected_generation: int | None = None,
    ) -> None:
        """Clear cached OAuth credentials (and optionally resolved host/user metadata).

        When ``expected_generation`` is provided, only clear the cached password if
        no newer credential generation has already replaced it.
        """
        with self._cache_lock:
            if expected_generation is None or self._password_generation == expected_generation:
                self._cached_password = ""
                self._password_expires_at = 0.0
            if include_metadata:
                self._cached_host = ""
                self._host_expires_at = 0.0
                self._cached_user = ""
                self._user_expires_at = 0.0

    def _default_workspace_factory(self) -> Any:
        from databricks.sdk import WorkspaceClient

        return WorkspaceClient()

    def _resolve_host(
        self,
        *,
        workspace_factory: Callable[[], Any] | None = None,
        force_refresh: bool = False,
    ) -> str:
        if self._host:
            return self._host
        if not self._instance_name:
            return ""
        with self._cache_lock:
            now = self._clock()
            if not force_refresh and self._cached_host and now < self._host_expires_at:
                return self._cached_host
            workspace = (
                workspace_factory()
                if workspace_factory is not None
                else self._default_workspace_factory()
            )
            instance = workspace.database.get_database_instance(self._instance_name)
            host = (instance.read_write_dns or instance.read_only_dns or "").strip()
            if host:
                self._cached_host = host
                self._host_expires_at = self._clock() + self._credential_ttl_seconds
            return host

    def _resolve_user(
        self,
        *,
        workspace_factory: Callable[[], Any] | None = None,
        force_refresh: bool = False,
    ) -> str:
        if self._user:
            return self._user
        with self._cache_lock:
            now = self._clock()
            if not force_refresh and self._cached_user and now < self._user_expires_at:
                return self._cached_user
            workspace = (
                workspace_factory()
                if workspace_factory is not None
                else self._default_workspace_factory()
            )
            current_user = workspace.current_user.me()
            user = (current_user.user_name or "").strip()
            if user:
                self._cached_user = user
                self._user_expires_at = self._clock() + self._credential_ttl_seconds
            return user

    def _resolve_password_with_source(
        self,
        *,
        workspace_factory: Callable[[], Any] | None = None,
        force_refresh: bool = False,
    ) -> tuple[str, bool, int]:
        if self._password:
            return self._password, False, 0
        if not self._instance_name:
            return "", False, 0
        with self._cache_lock:
            now = self._clock()
            if not force_refresh and self._cached_password and now < self._password_expires_at:
                return self._cached_password, True, self._password_generation
            workspace = (
                workspace_factory()
                if workspace_factory is not None
                else self._default_workspace_factory()
            )
            credential = workspace.database.generate_database_credential(
                instance_names=[self._instance_name]
            )
            token = (credential.token or "").strip()
            if token:
                self._password_generation += 1
                self._cached_password = token
                self._password_expires_at = self._clock() + self._credential_ttl_seconds
                return token, False, self._password_generation
            return "", False, 0

    def _resolve_password(
        self,
        *,
        workspace_factory: Callable[[], Any] | None = None,
        force_refresh: bool = False,
    ) -> str:
        password, _from_cache, _generation = self._resolve_password_with_source(
            workspace_factory=workspace_factory,
            force_refresh=force_refresh,
        )
        return password

    def _build_connection_kwargs(
        self, *, force_refresh_password: bool = False
    ) -> tuple[dict[str, Any], bool, int]:
        workspace_holder: list[Any] = []

        def _workspace_factory() -> Any:
            if not workspace_holder:
                workspace_holder.append(self._default_workspace_factory())
            return workspace_holder[0]

        with self._cache_lock:
            host = self._resolve_host(workspace_factory=_workspace_factory)
            user = self._resolve_user(workspace_factory=_workspace_factory)
            if not host or not self._database_name or not user:
                raise RuntimeError(
                    "Lakebase connection is not fully configured. "
                    "Set LAKEBASE_INSTANCE_NAME/LAKEBASE_DATABASE_NAME or PGHOST/PGDATABASE/PGUSER."
                )
            password, password_from_cache, password_generation = self._resolve_password_with_source(
                workspace_factory=_workspace_factory,
                force_refresh=force_refresh_password,
            )

        kwargs: dict[str, Any] = {
            "host": host,
            "port": self._port,
            "dbname": self._database_name,
            "user": user,
            "sslmode": self._sslmode,
            "autocommit": True,
        }
        if password:
            kwargs["password"] = password
        return kwargs, password_from_cache, password_generation

    def _connection_kwargs(self) -> dict[str, Any]:
        kwargs, _password_from_cache, _password_generation = self._build_connection_kwargs()
        return kwargs

    def _open_connection_with_generation(self) -> tuple[Any, int]:
        import psycopg

        kwargs, password_from_cache, password_generation = self._build_connection_kwargs()
        try:
            return psycopg.connect(**kwargs), password_generation
        except Exception as error:
            if "password" not in kwargs:
                logger.warning("Lakebase passwordless connection failed: %s", error)
                password, _from_cache, retry_generation = self._resolve_password_with_source(
                    force_refresh=True
                )
                if not password:
                    raise
                kwargs["password"] = password
                try:
                    return psycopg.connect(**kwargs), retry_generation
                except Exception as retry_error:
                    if _is_auth_error(retry_error) and retry_generation:
                        self.invalidate_credentials(expected_generation=retry_generation)
                    raise
            if _is_auth_error(error):
                if password_generation:
                    self.invalidate_credentials(expected_generation=password_generation)
                if password_from_cache and not self._password:
                    logger.warning(
                        "Lakebase auth failed with cached credential; refreshing token: %s",
                        error,
                    )
                    refreshed_kwargs, _refreshed_cached, retry_generation = (
                        self._build_connection_kwargs(force_refresh_password=False)
                    )
                    try:
                        return psycopg.connect(**refreshed_kwargs), retry_generation
                    except Exception as retry_error:
                        if _is_auth_error(retry_error) and retry_generation:
                            self.invalidate_credentials(expected_generation=retry_generation)
                        raise
            raise

    def _open_connection(self):
        conn, _password_generation = self._open_connection_with_generation()
        return conn

    def _get_connection(self):
        return self._open_connection()

    def _invalidate_connection_credentials(self, conn: Any) -> None:
        with self._pool_lock:
            conn_generation = self._connection_password_generations.get(id(conn), 0)
        if conn_generation:
            self.invalidate_credentials(expected_generation=conn_generation)

    def _checkout_connection(self, *, force_new: bool = False) -> tuple[Any, int, bool]:
        deadline = self._clock() + self._pool_timeout_seconds
        to_close: list[Any] = []
        checked_out: tuple[Any, int, bool] | None = None
        generation = 0

        with self._pool_cond:
            while True:
                if not force_new:
                    while self._idle_connections:
                        conn = self._idle_connections.pop()
                        if _is_connection_closed(conn):
                            self._open_count = max(0, self._open_count - 1)
                            self._connection_password_generations.pop(id(conn), None)
                            to_close.append(conn)
                            continue
                        self._active_connections[id(conn)] = conn
                        checked_out = (conn, self._pool_generation, True)
                        break
                    if checked_out is not None:
                        break

                if (
                    force_new
                    and self._idle_connections
                    and self._open_count >= self._max_connections
                ):
                    evicted = self._idle_connections.pop(0)
                    self._open_count = max(0, self._open_count - 1)
                    self._connection_password_generations.pop(id(evicted), None)
                    to_close.append(evicted)

                if self._open_count < self._max_connections:
                    self._open_count += 1
                    generation = self._pool_generation
                    break

                remaining = deadline - self._clock()
                if remaining <= 0:
                    raise TimeoutError("Timed out waiting for an available Lakebase connection")
                self._pool_cond.wait(timeout=remaining)

        for stale in to_close:
            _close_raw_connection(stale)

        if checked_out is not None:
            return checked_out

        try:
            conn, password_generation = self._open_connection_with_generation()
        except BaseException:
            with self._pool_cond:
                self._open_count = max(0, self._open_count - 1)
                self._pool_cond.notify()
            raise

        with self._pool_cond:
            self._active_connections[id(conn)] = conn
            if password_generation:
                self._connection_password_generations[id(conn)] = password_generation
        return conn, generation, False

    def _checkin_connection(self, conn: Any, generation: int) -> None:
        should_close = False
        with self._pool_cond:
            removed = self._active_connections.pop(id(conn), None)
            if (
                removed is None
                or generation != self._pool_generation
                or _is_connection_closed(conn)
                or len(self._idle_connections) >= self._max_connections
            ):
                if removed is not None:
                    self._open_count = max(0, self._open_count - 1)
                self._connection_password_generations.pop(id(conn), None)
                should_close = True
            else:
                self._idle_connections.append(conn)
            self._pool_cond.notify()
        if should_close:
            _close_raw_connection(conn)

    def _discard_connection(self, conn: Any | None) -> None:
        if conn is None:
            return
        with self._pool_cond:
            removed = self._active_connections.pop(id(conn), None)
            if removed is not None:
                self._open_count = max(0, self._open_count - 1)
            self._connection_password_generations.pop(id(conn), None)
            self._pool_cond.notify()
        _close_raw_connection(conn)

    def close(self) -> None:
        """Close all idle connections and mark in-flight connections for close on checkin."""
        to_close: list[Any] = []
        with self._pool_cond:
            self._pool_generation += 1
            while self._idle_connections:
                conn = self._idle_connections.pop()
                self._open_count = max(0, self._open_count - 1)
                self._connection_password_generations.pop(id(conn), None)
                to_close.append(conn)
            self._pool_cond.notify_all()
        for conn in to_close:
            _close_raw_connection(conn)

    @staticmethod
    def _set_autocommit(conn: Any, enabled: bool) -> None:
        if hasattr(conn, "autocommit"):
            conn.autocommit = enabled

    @classmethod
    def _safe_set_autocommit(cls, conn: Any, enabled: bool) -> bool:
        try:
            cls._set_autocommit(conn, enabled)
            return True
        except Exception:
            logger.debug("Restoring Lakebase autocommit=%s failed", enabled, exc_info=True)
            return False

    @staticmethod
    def _safe_rollback(conn: Any) -> bool:
        rollback_fn = getattr(conn, "rollback", None)
        if not callable(rollback_fn):
            return False
        try:
            rollback_fn()
            return True
        except Exception:
            logger.debug("Rolling back Lakebase transaction failed", exc_info=True)
            return False

    @contextmanager
    def transaction(self) -> Iterator[LakebaseTransaction]:
        """Run multiple statements on one connection inside a single Postgres transaction."""
        conn, generation, reused = self._checkout_connection(force_new=False)
        try:
            self._set_autocommit(conn, False)
        except Exception as error:
            if _is_auth_error(error):
                self._invalidate_connection_credentials(conn)
            self._discard_connection(conn)
            if not reused:
                raise
            conn, generation, _reused = self._checkout_connection(force_new=True)
            try:
                self._set_autocommit(conn, False)
            except BaseException as retry_error:
                if _is_auth_error(retry_error):
                    self._invalidate_connection_credentials(conn)
                self._discard_connection(conn)
                raise
        except BaseException:
            self._discard_connection(conn)
            raise

        tx = LakebaseTransaction(conn)
        try:
            yield tx
        except BaseException as error:
            is_auth = _is_auth_error(error)
            if is_auth:
                self._invalidate_connection_credentials(conn)
            rollback_ok = self._safe_rollback(conn)
            if (
                rollback_ok
                and not is_auth
                and not _is_connection_closed(conn)
                and self._safe_set_autocommit(conn, True)
            ):
                self._checkin_connection(conn, generation)
            else:
                self._discard_connection(conn)
            raise
        else:
            try:
                conn.commit()
            except BaseException as error:
                if _is_auth_error(error):
                    self._invalidate_connection_credentials(conn)
                self._safe_rollback(conn)
                self._discard_connection(conn)
                raise
            if not _is_connection_closed(conn) and self._safe_set_autocommit(conn, True):
                self._checkin_connection(conn, generation)
            else:
                self._discard_connection(conn)

    def _run_write(self, fn: Callable[[Any], None]) -> None:
        conn, generation, reused = self._checkout_connection(force_new=False)
        try:
            cursor_cm = conn.cursor()
        except Exception as error:
            if _is_auth_error(error):
                self._invalidate_connection_credentials(conn)
            self._discard_connection(conn)
            if not reused:
                raise
            conn, generation, _reused = self._checkout_connection(force_new=True)
            try:
                cursor_cm = conn.cursor()
            except BaseException as retry_error:
                if _is_auth_error(retry_error):
                    self._invalidate_connection_credentials(conn)
                self._discard_connection(conn)
                raise
        except BaseException:
            self._discard_connection(conn)
            raise

        try:
            with cursor_cm as cursor:
                fn(cursor)
        except BaseException as error:
            if _is_auth_error(error):
                self._invalidate_connection_credentials(conn)
            self._discard_connection(conn)
            raise
        self._checkin_connection(conn, generation)

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        self._run_write(lambda cursor: cursor.execute(sql, params))

    def execute_many(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
        if not rows:
            return
        self._run_write(lambda cursor: cursor.executemany(sql, rows))

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> pd.DataFrame:
        def _run_on(conn: Any) -> pd.DataFrame:
            with conn.cursor() as cursor:
                cursor.execute(sql, params)
                if cursor.description is None:
                    return pd.DataFrame()
                rows = cursor.fetchall()
                columns = [_column_name(column) for column in cursor.description]
            return pd.DataFrame(rows, columns=columns)

        conn, generation, reused = self._checkout_connection(force_new=False)
        try:
            frame = _run_on(conn)
        except Exception as error:
            if _is_missing_relation_error(error) and not _is_connection_closed(conn):
                self._checkin_connection(conn, generation)
                raise
            is_auth = _is_auth_error(error)
            if is_auth:
                self._invalidate_connection_credentials(conn)
            self._discard_connection(conn)
            can_retry_auth = is_auth and not self._password and bool(self._instance_name)
            if not reused and not can_retry_auth:
                raise
            logger.warning("Lakebase read failed, reconnecting and retrying once: %s", error)
            conn, generation, _reused = self._checkout_connection(force_new=True)
            try:
                frame = _run_on(conn)
            except BaseException as retry_error:
                if _is_auth_error(retry_error):
                    self._invalidate_connection_credentials(conn)
                self._discard_connection(conn)
                raise
        except BaseException:
            self._discard_connection(conn)
            raise
        self._checkin_connection(conn, generation)
        return frame


_lakebase_registry: dict[tuple[str, str, str, int, str, bytes, str], LakebaseConnection] = {}
_live_lakebase_connections: weakref.WeakSet[LakebaseConnection] = weakref.WeakSet()
_lakebase_lock = threading.RLock()


def _lakebase_registry_key(
    *,
    instance_name: str,
    database_name: str,
    host: str,
    port: int,
    user: str,
    password: str,
    sslmode: str,
) -> tuple[str, str, str, int, str, bytes, str]:
    clean_password = password.strip()
    password_digest = (
        hashlib.sha256(clean_password.encode("utf-8")).digest() if clean_password else b""
    )
    return (
        instance_name.strip(),
        database_name.strip(),
        host.strip(),
        int(port or 5432),
        user.strip(),
        password_digest,
        sslmode.strip() or "require",
    )


def get_lakebase_connection(
    *,
    instance_name: str = "",
    database_name: str = "",
    host: str = "",
    port: int = 5432,
    user: str = "",
    password: str = "",
    sslmode: str = "require",
) -> LakebaseConnection:
    key = _lakebase_registry_key(
        instance_name=instance_name,
        database_name=database_name,
        host=host,
        port=port,
        user=user,
        password=password,
        sslmode=sslmode,
    )
    with _lakebase_lock:
        existing = _lakebase_registry.get(key)
        if existing is not None:
            return existing
        connection = LakebaseConnection(
            instance_name=instance_name,
            database_name=database_name,
            host=host,
            port=port,
            user=user,
            password=password,
            sslmode=sslmode,
        )
        if connection.configured:
            _lakebase_registry[key] = connection
        return connection


def close_all_lakebase_connections() -> None:
    """Close and clear all pooled and live LakebaseConnection instances."""
    with _lakebase_lock:
        unique_instances: list[LakebaseConnection] = []
        seen: set[int] = set()
        for instance in (*_lakebase_registry.values(), *list(_live_lakebase_connections)):
            if id(instance) not in seen:
                seen.add(id(instance))
                unique_instances.append(instance)
        _lakebase_registry.clear()
    for instance in unique_instances:
        try:
            instance.close()
        except Exception:  # pragma: no cover - best effort cleanup
            logger.debug("Closing pooled Lakebase connection failed", exc_info=True)


def reset_lakebase_cache() -> None:
    """Close and clear all cached LakebaseConnection instances."""
    close_all_lakebase_connections()


atexit.register(close_all_lakebase_connections)


class LakebaseReadModel:
    def __init__(self, connection: LakebaseConnection, schema: str) -> None:
        self._connection = connection
        self._schema = validate_single_identifier(schema)
        self._sync_lock = threading.Lock()
        self._last_synced_at: datetime | None = None

    @property
    def configured(self) -> bool:
        return self._connection.configured

    @property
    def inventory_table(self) -> str:
        return f'"{self._schema}"."monitor_inventory"'

    @property
    def summary_table(self) -> str:
        return f'"{self._schema}"."monitor_summary"'

    @property
    def incidents_table(self) -> str:
        return f'"{self._schema}"."open_incidents"'

    @property
    def metadata_table(self) -> str:
        return f'"{self._schema}"."projection_metadata"'

    @contextmanager
    def _transaction(self) -> Iterator[Any]:
        tx_factory = getattr(self._connection, "transaction", None)
        if callable(tx_factory):
            with tx_factory() as tx:
                yield tx
            return
        yield self._connection

    def _next_sync_timestamp(self) -> datetime:
        with self._sync_lock:
            now = datetime.now(UTC)
            if self._last_synced_at is not None and now <= self._last_synced_at:
                now = self._last_synced_at + timedelta(microseconds=1)
            self._last_synced_at = now
            return now

    def ensure_schema(self) -> None:
        if not self.configured:
            return
        with self._transaction() as tx:
            tx.execute(f'CREATE SCHEMA IF NOT EXISTS "{self._schema}"')
            tx.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.inventory_table} (
                    model_key TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    source_table TEXT NOT NULL,
                    feature_count INTEGER NOT NULL,
                    labels_table TEXT NOT NULL,
                    feature_columns TEXT[] NOT NULL,
                    categorical_columns TEXT[] NOT NULL,
                    slice_columns TEXT[] NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL
                )
                """
            )
            tx.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.summary_table} (
                    model_key TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    max_psi DOUBLE PRECISION,
                    feature_count INTEGER,
                    latest_window_end DATE,
                    total_rows BIGINT,
                    latest_data_date DATE,
                    last_refresh_at TIMESTAMPTZ,
                    open_incident_count INTEGER NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL
                )
                """
            )
            tx.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.incidents_table} (
                    model_key TEXT NOT NULL,
                    feature_name TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    metric_value DOUBLE PRECISION,
                    window_end DATE,
                    observed_at TIMESTAMPTZ,
                    updated_at TIMESTAMPTZ NOT NULL,
                    PRIMARY KEY (model_key, feature_name, metric_name)
                )
                """
            )
            tx.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.metadata_table} (
                    projection_name TEXT PRIMARY KEY,
                    last_synced_at TIMESTAMPTZ NOT NULL,
                    sync_generation TEXT NOT NULL,
                    monitor_count INTEGER NOT NULL,
                    incident_count INTEGER NOT NULL
                )
                """
            )

    def replace_dashboard_projection(
        self,
        *,
        configs: list[MonitorConfig],
        summary: pd.DataFrame,
        incidents: pd.DataFrame,
    ) -> None:
        if not self.configured:
            return
        self.ensure_schema()
        synced_at = self._next_sync_timestamp()
        sync_generation = uuid4().hex
        inventory_rows = [
            (
                config.model_key,
                config.display_name,
                config.source_table,
                len(config.contract.feature_columns),
                config.labels_table or "",
                list(config.contract.feature_columns),
                list(config.contract.categorical_columns),
                list(config.contract.slice_columns),
                synced_at,
            )
            for config in configs
        ]
        summary_rows = [
            (
                _clean_text(row.get("model_key")),
                _clean_text(row.get("display_name")),
                _normalize_scalar(row.get("max_psi")),
                _normalize_scalar(row.get("feature_count")),
                _normalize_scalar(row.get("latest_window_end")),
                _normalize_scalar(row.get("total_rows")),
                _normalize_scalar(row.get("latest_data_date")),
                _normalize_scalar(row.get("last_refresh_at")),
                int(row.get("open_incident_count") or 0),
                synced_at,
            )
            for _, row in summary.iterrows()
        ]
        incident_rows = [
            (
                _clean_text(row.get("model_key")),
                _clean_text(row.get("feature_name")),
                _clean_text(row.get("metric_name")),
                _clean_text(row.get("severity")),
                _normalize_scalar(row.get("metric_value")),
                _normalize_scalar(row.get("window_end")),
                _normalize_scalar(row.get("observed_at")),
                synced_at,
            )
            for _, row in incidents.iterrows()
        ]

        with self._transaction() as tx:
            tx.execute_many(
                f"""
                INSERT INTO {self.inventory_table} (
                    model_key, display_name, source_table, feature_count, labels_table,
                    feature_columns, categorical_columns, slice_columns, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (model_key) DO UPDATE SET
                    display_name = EXCLUDED.display_name,
                    source_table = EXCLUDED.source_table,
                    feature_count = EXCLUDED.feature_count,
                    labels_table = EXCLUDED.labels_table,
                    feature_columns = EXCLUDED.feature_columns,
                    categorical_columns = EXCLUDED.categorical_columns,
                    slice_columns = EXCLUDED.slice_columns,
                    updated_at = EXCLUDED.updated_at
                """,
                inventory_rows,
            )
            tx.execute_many(
                f"""
                INSERT INTO {self.summary_table} (
                    model_key, display_name, max_psi, feature_count, latest_window_end,
                    total_rows, latest_data_date, last_refresh_at, open_incident_count, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (model_key) DO UPDATE SET
                    display_name = EXCLUDED.display_name,
                    max_psi = EXCLUDED.max_psi,
                    feature_count = EXCLUDED.feature_count,
                    latest_window_end = EXCLUDED.latest_window_end,
                    total_rows = EXCLUDED.total_rows,
                    latest_data_date = EXCLUDED.latest_data_date,
                    last_refresh_at = EXCLUDED.last_refresh_at,
                    open_incident_count = EXCLUDED.open_incident_count,
                    updated_at = EXCLUDED.updated_at
                """,
                summary_rows,
            )
            tx.execute_many(
                f"""
                INSERT INTO {self.incidents_table} (
                    model_key, feature_name, metric_name, severity, metric_value,
                    window_end, observed_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (model_key, feature_name, metric_name) DO UPDATE SET
                    severity = EXCLUDED.severity,
                    metric_value = EXCLUDED.metric_value,
                    window_end = EXCLUDED.window_end,
                    observed_at = EXCLUDED.observed_at,
                    updated_at = EXCLUDED.updated_at
                """,
                incident_rows,
            )

            if inventory_rows:
                tx.execute(
                    f"DELETE FROM {self.inventory_table} WHERE updated_at <> %s",
                    (synced_at,),
                )
            else:
                tx.execute(f"DELETE FROM {self.inventory_table}")

            if summary_rows:
                tx.execute(
                    f"DELETE FROM {self.summary_table} WHERE updated_at <> %s",
                    (synced_at,),
                )
            else:
                tx.execute(f"DELETE FROM {self.summary_table}")

            if incident_rows:
                tx.execute(
                    f"DELETE FROM {self.incidents_table} WHERE updated_at <> %s",
                    (synced_at,),
                )
            else:
                tx.execute(f"DELETE FROM {self.incidents_table}")

            tx.execute(
                f"""
                INSERT INTO {self.metadata_table} (
                    projection_name, last_synced_at, sync_generation, monitor_count, incident_count
                ) VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (projection_name) DO UPDATE SET
                    last_synced_at = EXCLUDED.last_synced_at,
                    sync_generation = EXCLUDED.sync_generation,
                    monitor_count = EXCLUDED.monitor_count,
                    incident_count = EXCLUDED.incident_count
                """,
                ("dashboard", synced_at, sync_generation, len(inventory_rows), len(incident_rows)),
            )

    def has_synced_projection(self) -> bool:
        """Return True once the dashboard projection has completed at least one atomic sync."""
        if not self.configured:
            return False
        try:
            frame = self._connection.query(
                f"""
                SELECT 1 AS synced
                FROM {self.metadata_table}
                WHERE projection_name = %s
                LIMIT 1
                """,
                ("dashboard",),
            )
            return not frame.empty
        except Exception as error:
            if not _is_missing_relation_error(error):
                raise
            # Older schemas created before projection_metadata existed may already
            # have monitor_inventory populated from prior syncs.
            try:
                inventory = self._connection.query(
                    f"SELECT 1 AS present FROM {self.inventory_table} LIMIT 1"
                )
            except Exception as inventory_error:
                if _is_missing_relation_error(inventory_error):
                    return False
                raise
            return not inventory.empty

    def get_monitor_summary(self) -> pd.DataFrame:
        if not self.configured:
            return pd.DataFrame()
        return self._connection.query(
            f"""
            SELECT
                model_key, display_name, max_psi, feature_count, latest_window_end,
                total_rows, latest_data_date, last_refresh_at, open_incident_count
            FROM {self.summary_table}
            ORDER BY max_psi DESC NULLS LAST, display_name
            """
        )

    def get_open_incidents(self) -> pd.DataFrame:
        if not self.configured:
            return pd.DataFrame()
        return self._connection.query(
            f"""
            SELECT model_key, feature_name, metric_name, severity, metric_value, window_end, observed_at
            FROM {self.incidents_table}
            ORDER BY
                CASE severity WHEN 'critical' THEN 0 ELSE 1 END,
                observed_at DESC
            """
        )
