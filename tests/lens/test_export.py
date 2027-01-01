from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from model_landscape.lens.export import _prepare_for_spark, _write_delta, to_delta


def test_to_delta_raises_outside_databricks():
    """to_delta should fail cleanly when not on Databricks."""
    with pytest.raises(RuntimeError, match="requires a Databricks runtime"):
        to_delta(experiment_ids=["1"], table_name="test.table")


def test_to_delta_requires_args():
    """Must provide experiment_ids or cache_path."""
    with pytest.raises((RuntimeError, ValueError)):
        to_delta(table_name="test.table")


@pytest.mark.parametrize(
    "bad_table",
    [
        "",
        "a.b.c.d",
        "lens_index; DROP TABLE users",
        "cat.sch.tbl' --",
        "cat..tbl",
        "bad name",
    ],
)
def test_to_delta_rejects_invalid_table_name(bad_table):
    with pytest.raises(ValueError, match="Invalid SQL"):
        to_delta(experiment_ids=["1"], table_name=bad_table)


def test_prepare_for_spark_serializes_heterogeneous_json_columns_strictly():
    df = pd.DataFrame(
        [
            {
                "run_id": "r1",
                "metrics": {"auc": 0.91, "loss": float("nan")},
                "params": {"lr": "0.01"},
                "tags": {"team": "risk"},
                "summary": {"task": "clf", "scores": [1.0, np.float64("inf")]},
            },
            {
                "run_id": "r2",
                "metrics": {"f1": 0.85, "acc": 0.9},
                "params": {},
                "tags": None,
                "summary": None,
            },
        ]
    )

    prepared = _prepare_for_spark(df)
    # Input DataFrame is not mutated
    assert isinstance(df.loc[0, "metrics"], dict)

    assert isinstance(prepared.loc[0, "metrics"], str)
    assert isinstance(prepared.loc[1, "metrics"], str)
    assert "NaN" not in prepared.loc[0, "metrics"]
    assert "Infinity" not in prepared.loc[0, "summary"]
    assert json.loads(prepared.loc[0, "metrics"]) == {"auc": 0.91, "loss": None}
    assert json.loads(prepared.loc[1, "metrics"]) == {"f1": 0.85, "acc": 0.9}
    assert json.loads(prepared.loc[0, "summary"]) == {"task": "clf", "scores": [1.0, None]}
    assert prepared.loc[1, "tags"] is None
    assert prepared.loc[1, "summary"] is None


def test_write_delta_quotes_table_and_passes_serialized_df_to_spark(monkeypatch):
    captured: dict = {}

    class _FakeWriter:
        def mode(self, mode):
            captured["mode"] = mode
            return self

        def option(self, key, val):
            captured[key] = val
            return self

        def saveAsTable(self, table_name):
            captured["table_name"] = table_name

    class _FakeSpark:
        def createDataFrame(self, pdf):
            captured["pdf"] = pdf
            return SimpleNamespace(write=_FakeWriter())

    class _FakeSparkSession:
        @staticmethod
        def getActiveSession():
            return _FakeSpark()

    fake_pyspark = ModuleType("pyspark")
    fake_sql = ModuleType("pyspark.sql")
    fake_sql.SparkSession = _FakeSparkSession  # type: ignore[attr-defined]
    fake_pyspark.sql = fake_sql  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pyspark", fake_pyspark)
    monkeypatch.setitem(sys.modules, "pyspark.sql", fake_sql)
    monkeypatch.setenv("DATABRICKS_RUNTIME_VERSION", "16.2")

    df = pd.DataFrame(
        [
            {"run_id": "r1", "metrics": {"auc": 0.9}, "summary": {"nested": {"a": 1}}},
            {"run_id": "r2", "metrics": {"f1": 0.8}, "summary": None},
        ]
    )

    n_written = _write_delta(df, "my-catalog.my_schema.lens_index")
    assert n_written == 2
    assert captured["table_name"] == "`my-catalog`.my_schema.lens_index"
    assert captured["mode"] == "overwrite"
    assert captured["mergeSchema"] == "true"
    assert isinstance(captured["pdf"].loc[0, "metrics"], str)
    assert isinstance(captured["pdf"].loc[0, "summary"], str)
    assert captured["pdf"].loc[1, "summary"] is None

    with pytest.raises(ValueError, match="Invalid SQL"):
        _write_delta(df, "bad; DROP TABLE x")
