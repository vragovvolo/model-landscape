from __future__ import annotations

import numpy as np
import pytest

from model_landscape.services.sql_utils import (
    array_literal,
    parse_string_array,
    quote_column,
    quote_table,
    validate_identifier,
    validate_single_identifier,
)
from model_landscape.services.table_names import TableNames


def test_parse_string_array_handles_numpy_arrays() -> None:
    value = np.array(["amount", "velocity_7d", "device_score"])

    assert parse_string_array(value) == ("amount", "velocity_7d", "device_score")


def test_parse_string_array_ignores_mappings() -> None:
    value = {"amount": 1, "velocity_7d": 2}

    assert parse_string_array(value) == ()


def test_validate_identifier_allows_hyphenated_column_names() -> None:
    assert validate_identifier("us-central1") == "us-central1"
    assert quote_column("us-central1") == "`us-central1`"
    assert array_literal(["us-central1", "velocity_7d"]) == "ARRAY('us-central1', 'velocity_7d')"


def test_validate_identifier_still_rejects_hyphens_in_qualified_names() -> None:
    try:
        validate_identifier("catalog.schema.us-central1")
    except ValueError as error:
        assert "Invalid SQL identifier" in str(error)
    else:
        raise AssertionError("expected invalid qualified identifier")


@pytest.mark.parametrize(
    "name",
    ["main", "model_observability", "prod-ml-catalog", "_private_1", "a1-b2_c3"],
)
def test_validate_single_identifier_accepts_valid_names(name: str) -> None:
    assert validate_single_identifier(name) == name


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        "main.schema",
        "main'x",
        'main"x',
        "`main`",
        "main schema",
        " main",
        "main ",
        "main; DROP TABLE x --",
        "main.s; SELECT 1",
        "main\n",
        "main\t",
        "main\x00",
        "-leading-hyphen",
        None,
    ],
)
def test_validate_single_identifier_rejects_unsafe_inputs(bad_name) -> None:
    with pytest.raises(ValueError, match="Invalid SQL identifier"):
        validate_single_identifier(bad_name)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("inference_logs", "inference_logs"),
        ("schema.inference_logs", "schema.inference_logs"),
        ("catalog.schema.inference_logs", "catalog.schema.inference_logs"),
        ("my-catalog", "`my-catalog`"),
        ("my-catalog.my_schema.inference_logs", "`my-catalog`.my_schema.inference_logs"),
        ("my-catalog.my-schema.my-table", "`my-catalog`.`my-schema`.`my-table`"),
        ("2026_models.prod_schema.scores", "`2026_models`.prod_schema.scores"),
    ],
)
def test_quote_table_validates_and_quotes_hyphenated_parts(raw: str, expected: str) -> None:
    assert quote_table(raw) == expected


@pytest.mark.parametrize(
    "bad_table",
    [
        "",
        "   ",
        ".table",
        "table.",
        "catalog..table",
        "a.b.c.d",
        "main; DROP TABLE x --",
        "main.s.t; SELECT 1",
        "`main`.`schema`.`table`",
        "main.schema.table\n",
        "main.schema.table ",
        "main.schema.t'1",
        None,
    ],
)
def test_quote_table_rejects_invalid_table_names(bad_table) -> None:
    with pytest.raises(ValueError, match="Invalid SQL"):
        quote_table(bad_table)


@pytest.mark.parametrize(
    ("catalog", "schema"),
    [
        ("main; DROP TABLE x --", "control_plane"),
        ("main", "s; SELECT 1"),
        ("main.extra", "control_plane"),
        ("main", "a.b"),
        ("", "control_plane"),
        ("main", ""),
        ("`main`", "control_plane"),
        ("main", "control\nplane"),
    ],
)
def test_table_names_rejects_injection_and_invalid_parts(catalog: str, schema: str) -> None:
    with pytest.raises(ValueError, match="Invalid SQL identifier"):
        TableNames(catalog=catalog, schema=schema)


def test_table_names_preserves_plain_and_quotes_hyphenated_namespaces() -> None:
    plain = TableNames("model_observability", "control_plane")
    assert plain.catalog_sql == "model_observability"
    assert plain.namespace == "model_observability.control_plane"
    assert plain.monitor_configs == "model_observability.control_plane.monitor_configs"

    hyphenated = TableNames("prod-ml-catalog", "model-obs")
    assert hyphenated.catalog == "prod-ml-catalog"
    assert hyphenated.schema == "model-obs"
    assert hyphenated.catalog_sql == "`prod-ml-catalog`"
    assert hyphenated.namespace == "`prod-ml-catalog`.`model-obs`"
    assert hyphenated.monitor_configs == "`prod-ml-catalog`.`model-obs`.monitor_configs"


def test_lakebase_read_model_rejects_dotted_schema() -> None:
    from model_landscape.services.lakebase import LakebaseReadModel

    with pytest.raises(ValueError, match="Invalid SQL identifier"):
        LakebaseReadModel(connection=object(), schema="public.extra")  # type: ignore[arg-type]
