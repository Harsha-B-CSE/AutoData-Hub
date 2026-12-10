"""Regression tests for file-like upload format inference."""

import builtins
import io
import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from core import ingestion_engine
from core.ingestion_engine import IngestionError, ingest_dataset


def test_file_like_json_uses_name_suffix_instead_of_csv_fallback():
    uploaded = io.BytesIO(
        json.dumps([
            {"tags": ["a", "b"], "meta": {"x": 1}},
            {"tags": ["a", "b"], "meta": {"x": 1}},
        ]).encode("utf-8")
    )
    uploaded.name = "nested.json"
    frame = ingest_dataset(uploaded, parse_dates=False)
    assert frame.shape == (2, 2)
    assert frame.columns.tolist() == ["tags", "meta.x"]


def test_legacy_xls_never_calls_openpyxl_and_handles_missing_xlrd(tmp_path, monkeypatch):
    xls_path = tmp_path / "legacy.xls"
    xls_path.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1fake-biff")
    engines_seen = []

    def fake_read_excel(src, sheet_name=0, engine=None, **kwargs):
        engines_seen.append(engine)
        return pd.DataFrame({"id": [1], "val": [2]})

    monkeypatch.setattr(pd, "read_excel", fake_read_excel)
    monkeypatch.setitem(sys.modules, "xlrd", SimpleNamespace())

    df = ingest_dataset(xls_path, parse_dates=False)
    assert engines_seen == ["xlrd"]
    assert df.shape == (1, 2)

    # Clear error when xlrd is absent
    monkeypatch.delitem(sys.modules, "xlrd", raising=False)
    real_import = builtins.__import__

    def block_xlrd(name, *args, **kwargs):
        if name == "xlrd":
            raise ImportError("No module named 'xlrd'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_xlrd)
    with pytest.raises(IngestionError, match="xlrd"):
        ingest_dataset(xls_path, parse_dates=False)


def test_large_in_memory_buffers_trigger_chunked_streaming(monkeypatch):
    monkeypatch.setattr(ingestion_engine, "LARGE_DATASET_BYTES", 32)
    observed_chunksizes = []
    real_read_delimited = ingestion_engine.read_delimited

    def spy_read_delimited(src, **kwargs):
        observed_chunksizes.append(kwargs.get("chunksize"))
        return real_read_delimited(src, **kwargs)

    monkeypatch.setattr(ingestion_engine, "read_delimited", spy_read_delimited)

    csv_payload = b"a,b\n" + b"100,200\n" * 5
    buf = io.BytesIO(csv_payload)
    buf.name = "large.csv"
    df_buf = ingest_dataset(buf, parse_dates=False)
    assert df_buf.shape == (5, 2)

    class SizedStream(io.BytesIO):
        size = 64
        name = "uploaded_large.csv"

    df_sized = ingest_dataset(SizedStream(csv_payload), parse_dates=False)
    assert df_sized.shape == (5, 2)
    assert observed_chunksizes == [
        ingestion_engine.CHUNK_SIZE_DEFAULT,
        ingestion_engine.CHUNK_SIZE_DEFAULT,
    ]
