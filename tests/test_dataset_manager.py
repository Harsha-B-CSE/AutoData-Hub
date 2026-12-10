"""Security & version-immutability tests for core.dataset_manager.DatasetManager."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from core.dataset_manager import DatasetManager, _resolve_safe_child


TRAVERSAL_NAMES = [
    "../../etc/passwd",
    "..\\..\\windows\\system32\\evil.csv",
    "/tmp/absolute.csv",
    "C:\\temp\\absolute.csv",
    "bad\x00name.csv",
    "CON",
    "report.txt.",
    "sub/nested.csv",
]


def test_resolve_safe_child_rejects_traversal_and_symlink_escape(tmp_path: Path, monkeypatch):
    base = tmp_path / "output"
    base.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    for bad_name in TRAVERSAL_NAMES:
        with pytest.raises(ValueError, match="Path traversal security violation"):
            _resolve_safe_child(base, bad_name, allow_upload_prefix=False)

    link_path = base / "escape.csv"
    orig_is_symlink = Path.is_symlink

    def fake_is_symlink(path: Path) -> bool:
        if path == link_path.resolve() or path == link_path:
            return True
        return orig_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
    with pytest.raises(ValueError, match="Path traversal security violation"):
        _resolve_safe_child(base, "escape.csv", allow_upload_prefix=False)


def test_tier2_and_tier3_reject_path_traversal(tmp_path: Path):
    dm = DatasetManager(tmp_path / "scratch", tmp_path / "output")
    df = pd.DataFrame({"a": [1, 2]})
    dm.create_version(df, version_id="v0_raw")

    for bad in ("../../evil", "../outside.txt", "nested/file.py", "NUL", "bad\x00.pdf"):
        with pytest.raises(ValueError, match="Path traversal security violation"):
            dm.save_deliverable_dataset(df, file_name=bad)
        with pytest.raises(ValueError, match="Path traversal security violation"):
            dm.save_deliverable_code("x = 1", file_name=bad)
        with pytest.raises(ValueError, match="Path traversal security violation"):
            dm.save_deliverable_report(b"%PDF-1.4", file_name=bad)

    for bad_scratch in ("../../evil", "/abs/path.txt", "bad\x00.bin", "NUL"):
        with pytest.raises(ValueError, match="Path traversal security violation"):
            dm.save_scratch_file(bad_scratch, b"x")
        with pytest.raises(ValueError, match="Path traversal security violation"):
            dm.get_scratch_file(bad_scratch)
        with pytest.raises(ValueError, match="Path traversal security violation"):
            dm.create_session_scratch(bad_scratch)


def test_tier3_requires_active_version_and_records_sha256_manifest(tmp_path: Path):
    dm = DatasetManager(tmp_path / "scratch", tmp_path / "output")
    df = pd.DataFrame({"x": [10, 20]})

    with pytest.raises(ValueError, match="No active dataset version"):
        dm.save_deliverable_dataset(df, file_name="clean.csv")
    with pytest.raises(ValueError, match="No active dataset version"):
        dm.save_deliverable_code("print('hi')", file_name="pipeline.py")
    with pytest.raises(ValueError, match="No active dataset version"):
        dm.save_deliverable_report(b"%PDF", file_name="audit.pdf")

    dm.create_version(df, version_id="v1_clean")
    ds_art = dm.save_deliverable_dataset(df, file_name="clean.csv", format="csv")
    code_art = dm.save_deliverable_code("import pandas as pd\n", file_name="pipeline.py")
    pdf_art = dm.save_deliverable_report(b"%PDF-1.4\n", file_name="audit_report.pdf")

    assert dm.verify_artifact_integrity(ds_art.file_path, ds_art.sha256_checksum)
    assert ds_art.metadata["active_version"] == "v1_clean"
    assert code_art.metadata["active_version"] == "v1_clean"
    assert pdf_art.metadata["active_version"] == "v1_clean"

    manifest = json.loads((dm.get_output_dir() / "deliverable_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 3
    assert all(entry["dataset_version"] == "v1_clean" for entry in manifest)
    assert [entry["sha256_checksum"] for entry in manifest] == [
        ds_art.sha256_checksum,
        code_art.sha256_checksum,
        pdf_art.sha256_checksum,
    ]


def test_version_lifecycle_immutability_and_monotonic_rollback(tmp_path: Path):
    dm = DatasetManager(tmp_path / "scratch", tmp_path / "output")
    assert dm.active_version is None
    with pytest.raises(ValueError, match="No active dataset version"):
        dm.require_active_version()
    with pytest.raises(KeyError):
        dm.active_version = "nonexistent"

    df0 = pd.DataFrame({"val": [1, 2]})
    info1 = dm.create_version(df0)
    assert info1.version_id == "v1"
    assert info1.metadata["sequence_number"] == 1
    assert dm.active_version == "v1"

    # Mutating caller DataFrame must not mutate stored v1
    df0.loc[0, "val"] = 999
    assert dm.get_version("v1")["val"].tolist() == [1, 2]

    df1 = pd.DataFrame({"val": [10, 20]})
    info2 = dm.create_version(df1)
    assert info2.version_id == "v2"
    assert info2.metadata["sequence_number"] == 2
    assert dm.active_version == "v2"

    # Duplicate version_id must not overwrite immutable snapshot
    with pytest.raises(ValueError, match="already exists"):
        dm.create_version(df1, version_id="v1")

    # Rollback returns deep copy and keeps v2 intact and immutable
    rolled = dm.rollback_version("v1")
    assert dm.active_version == "v1"
    rolled.loc[0, "val"] = -5
    assert dm.get_version("v1")["val"].tolist() == [1, 2]
    assert dm.get_version("v2")["val"].tolist() == [10, 20]

    # Subsequent version after rollback gets monotonic ID v3 without colliding with v2
    info3 = dm.create_version(pd.DataFrame({"val": [30, 40]}))
    assert info3.version_id == "v3"
    assert info3.metadata["sequence_number"] == 3

    with pytest.raises(KeyError):
        dm.rollback_version("missing_version")
