from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

_IDENTIFIER_PART_RE = re.compile(r"\A[a-zA-Z0-9_]+\Z")
_UNQUOTED_IDENTIFIER_RE = re.compile(r"\A[a-zA-Z_][a-zA-Z0-9_]*\Z")
_SINGLE_IDENTIFIER_RE = re.compile(r"\A[a-zA-Z0-9_][a-zA-Z0-9_-]*\Z")
_COLUMN_IDENTIFIER_RE = _SINGLE_IDENTIFIER_RE


def validate_single_identifier(name: str) -> str:
    if not isinstance(name, str) or not _SINGLE_IDENTIFIER_RE.match(name):
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    return name


def validate_identifier(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    text = name.strip()
    if not text:
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    if "." in text:
        parts = text.split(".")
        if len(parts) > 3 or not all(_IDENTIFIER_PART_RE.match(part) for part in parts):
            raise ValueError(f"Invalid SQL identifier: {name!r}")
        return text
    if not _COLUMN_IDENTIFIER_RE.match(text):
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    return text


def quote_table(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError(f"Invalid SQL table identifier: {name!r}")
    parts = name.split(".")
    if not (1 <= len(parts) <= 3):
        raise ValueError(f"Invalid SQL table identifier: {name!r}")
    formatted: list[str] = []
    for part in parts:
        validated = validate_single_identifier(part)
        formatted.append(
            validated if _UNQUOTED_IDENTIFIER_RE.match(validated) else f"`{validated}`"
        )
    return ".".join(formatted)


def quote_column(name: str) -> str:
    cleaned = validate_single_identifier(name)
    return f"`{cleaned}`"


def array_literal(values: list[str] | tuple[str, ...]) -> str:
    if not values:
        return "CAST(ARRAY() AS ARRAY<STRING>)"
    cleaned = [validate_single_identifier(value) for value in values]
    return "ARRAY(" + ", ".join(f"'{value}'" for value in cleaned) + ")"


def parse_string_array(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, tuple):
        return tuple(str(item) for item in value)
    if isinstance(value, list):
        return tuple(str(item) for item in value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return ()
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return tuple(str(item) for item in parsed)
        except json.JSONDecodeError:
            pass
        stripped = stripped.strip("[]{}")
        if not stripped:
            return ()
        return tuple(part.strip().strip("'\"") for part in stripped.split(",") if part.strip())
    if isinstance(value, Mapping):
        return ()
    try:
        return tuple(str(item) for item in value)
    except TypeError:
        return ()
