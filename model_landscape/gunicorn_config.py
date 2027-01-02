"""Gunicorn server configuration for Model Landscape.

Binds ``0.0.0.0:<port>`` dynamically from ``PORT`` (preferred), falling back to
``DATABRICKS_APP_PORT`` and then ``8000``. Explicit CLI flags such as
``--workers``, ``--threads``, and ``--timeout`` continue to override the module
defaults below.

Multi-worker connection pool sizing: each Gunicorn worker process owns its own
SQL Warehouse pool (``SQL_WAREHOUSE_MAX_CONNECTIONS``, default 8) and Lakebase
pool (default 8), so peak concurrent backend connections scale as
``workers * pool_max_connections``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

DEFAULT_BIND_HOST = "0.0.0.0"
DEFAULT_BIND_PORT = 8000


def resolve_bind_port(env: Mapping[str, str] | None = None) -> int:
    """Resolve the HTTP bind port from ``PORT``, then ``DATABRICKS_APP_PORT``, else 8000."""
    source = os.environ if env is None else env
    for key in ("PORT", "DATABRICKS_APP_PORT"):
        raw = str(source.get(key, "")).strip()
        if not raw:
            continue
        try:
            port = int(raw)
        except ValueError as error:
            raise ValueError(
                f"{key} must be an integer between 1 and 65535, got {raw!r}."
            ) from error
        if port < 1 or port > 65535:
            raise ValueError(f"{key} must be an integer between 1 and 65535, got {raw!r}.")
        return port
    return DEFAULT_BIND_PORT


def resolve_bind_address(env: Mapping[str, str] | None = None) -> str:
    """Return the Gunicorn ``host:port`` bind address on ``0.0.0.0``."""
    return f"{DEFAULT_BIND_HOST}:{resolve_bind_port(env)}"


bind = resolve_bind_address()
workers = 2
threads = 4
timeout = 120
