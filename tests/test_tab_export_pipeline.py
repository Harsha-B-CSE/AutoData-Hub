"""Exercise Tab 5's real controls, signed disk recovery, and atomic publication."""

import ast
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core.dataset_manager import DatasetManager
from core.schema_inference import TransformationAction
from modules.script_gen import code_builder
from ui.tabs import tab_export


@pytest.fixture
def output(tmp_path, monkeypatch):
    directory = tmp_path / "output"
    manager = DatasetManager(scratch_dir=tmp_path / "scratch", output_dir=directory)
    monkeypatch.setattr(tab_export, "DatasetManager", lambda: manager)
    return directory


def _app(**state):
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from streamlit.runtime import Runtime\n"
        "from ui.tabs.tab_export import render_export_tab\n"
        "render_export_tab(st.session_state.get('frame_arg'), {}, st.session_state.passed_actions, [])\n"
        "st.session_state.test_media = Runtime.instance().media_file_mgr._storage",
        default_timeout=30,
    )
    defaults = {
        "dataset_versions": {"v0_raw": pd.DataFrame({"value": [1, 2]})},
        "active_version": "v0_raw",
        "current_filename": r"client\O'Brien.csv",
        "passed_actions": [],
    }
    for key, value in (defaults | state).items():
        app.session_state[key] = value
    app.run()
    assert not app.exception
    return app


def _generate(app):
    button = app.button(key="btn_force_gen_script")
    assert not button.disabled
    button.click().run()
    assert not app.exception


def _download(app):
    widgets = [w for w in app.get("download_button") if w.proto.label == "Download pipeline.py"]
    if not widgets:
        assert not app.code
        return None
    (widget,) = widgets
    assert not widget.proto.disabled
    media = app.session_state.test_media.get_file(widget.proto.url.rsplit("/", 1)[1])
    assert media.filename == "pipeline.py" and media.mimetype == "text/x-python"
    assert media.content == app.code[0].value.encode("utf-8")
    return media.content


def _drop_ui_cache(app):
    del app.session_state["pipeline_bytes_cache"]
    del app.session_state["pipeline_fingerprint_cache"]


def test_raw_without_actions_generates_starter_and_recovers_exact_file(output, monkeypatch):
    app = _app(action_ledger=[TransformationAction(1, "old", "ignore", [], code_snippet="import os")])
    path = output / "pipeline.py"
    assert not path.exists() and _download(app) is None
    assert app.text_input[0].value == "O'Brien.csv"
    assert any("starter" in msg.value for msg in app.caption)
    monkeypatch.setattr(pd, "read_csv", lambda *a, **kw: pytest.fail("Generated code was executed"))
    _generate(app)
    data = path.read_bytes()
    assert _download(app) == data
    tree = ast.parse(data)
    assert "Version chain: v0_raw\n" in ast.get_docstring(tree)
    assert b"# Step " not in data and b"v1_privacy" not in data
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert [(n.func.attr, n.args[0].value) for n in calls] == [
        ("read_csv", "O'Brien.csv"), ("to_csv", "cleaned_dataset.csv"),
    ]
    assert list(output.iterdir()) == [path]

    _drop_ui_cache(app)
    monkeypatch.setattr(code_builder, "build_pipeline", lambda *a, **kw: pytest.fail("Unexpected generation"))
    app.run()
    assert not app.exception and _download(app) == data


@pytest.mark.parametrize("history", [None, {}, "unavailable"])
def test_argument_only_uses_real_label_and_refuses_another_frame(output, history):
    app = _app(dataset_versions=history, active_version="stale", frame_arg=pd.DataFrame({"value": [41]}))
    _generate(app)
    assert "Version chain: provided\n" in ast.get_docstring(ast.parse(_download(app)))
    _drop_ui_cache(app)
    app.run()
    assert _download(app) == (output / "pipeline.py").read_bytes()
    app.session_state["frame_arg"] = pd.DataFrame({"value": [99]})
    app.run()
    assert not app.exception and _download(app) is None


def test_nested_frame_data_can_be_verified_without_an_upload_id(output):
    frame = pd.DataFrame({"items": [[{"value": 2}]]})
    app = _app(dataset_versions={}, frame_arg=frame)
    _generate(app)
    data = _download(app)
    _drop_ui_cache(app)
    app.run()
    assert _download(app) == data
    app.session_state["frame_arg"] = pd.DataFrame({"items": [[{"value": "2"}]]})
    app.run()
    assert not app.exception and _download(app) is None


def test_object_cell_type_is_part_of_frame_identity(output):
    frame = pd.DataFrame({"items": pd.Series([1, "2"], dtype=object)})
    app = _app(dataset_versions={}, frame_arg=frame)
    _generate(app)
    assert _download(app)
    app.session_state["frame_arg"] = pd.DataFrame({"items": pd.Series(["1", 2], dtype=object)})
    app.run()
    assert not app.exception and _download(app) is None


def test_no_frame_scans_on_initial_mount_or_for_identified_uploads(output, monkeypatch):
    monkeypatch.setattr(pd.util, "hash_pandas_object", lambda *a, **kw: pytest.fail("Unexpected frame scan"))
    app = _app()
    assert _download(app) is None
    app.session_state["processed_upload_fingerprint"] = "tabular:sales.csv:one"
    _generate(app)
    _drop_ui_cache(app)
    app.run()
    assert not app.exception and _download(app) == (output / "pipeline.py").read_bytes()


def test_paths_and_free_text_labels_are_data_not_code(output):
    label = 'review """draft"""\nsecond line'
    name = 'folder/Nov\\Bob\'s """sales""".csv'
    action = TransformationAction(2, "custom\nmodule", "rename\r\ncolumn", ["value"],
                                  code_snippet="df = df.rename(columns={'value': 'amount'})")
    app = _app(dataset_versions={label: pd.DataFrame({"value": [1]})},
               active_version=label, current_filename=name, passed_actions=[action])
    csv_path = r'''C:\Bob's files\Q4 "final".csv'''
    app.text_input[0].set_value(csv_path).run()
    _generate(app)
    data = _download(app)
    tree = ast.parse(data)
    assert f"Dataset: {name}\nVersion chain: {label}\n" in ast.get_docstring(tree)
    input_call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Attribute) and n.func.attr == "read_csv")
    assert input_call.args[0].value == csv_path
    assert data.count(action.code_snippet.encode()) == 1


@pytest.mark.parametrize("changed", ["upload", "version", "chain", "action", "input", "filename"])
def test_changed_context_never_offers_the_previous_script(output, changed):
    source = pd.DataFrame({"value": [1, 2]})
    versions = {"v0_raw": source, "review": source}
    action = TransformationAction(1, "review", "rename", ["value"], {"rule": 1}, "df = df.copy()")
    app = _app(dataset_versions=versions, processed_upload_fingerprint="tabular:same.csv:one",
               passed_actions=[action])
    _generate(app)
    original = _download(app)
    if changed == "upload":
        app.session_state["processed_upload_fingerprint"] = "tabular:same.csv:two"
    elif changed == "version":
        app.session_state["active_version"] = "review"
    elif changed == "chain":
        app.session_state["dataset_versions"] = {**versions, "approved": source}
    elif changed == "action":
        app.session_state["passed_actions"] = [replace(action, parameters={"rule": 2})]
    elif changed == "input":
        app.text_input[0].set_value("new input.csv")
    else:
        app.session_state["current_filename"] = "other/O'Brien.csv"  # same default input basename
    app.run()
    assert not app.exception and _download(app) is None
    assert (output / "pipeline.py").read_bytes() == original


def test_cross_session_and_tampered_or_unsigned_files_are_not_exposed(output):
    path = output / "pipeline.py"
    path.write_bytes(b"# unassociated old file")
    first = _app()
    assert _download(first) is None
    _generate(first)
    original = _download(first)
    second = _app()
    assert _download(second) is None  # identical dataset, version, and ledger; different session
    _generate(second)
    other = _download(second)
    assert other != original and path.read_bytes() == other
    first.run()
    assert _download(first) == original  # its own valid snapshot, not the shared file
    _drop_ui_cache(first)
    first.run()
    assert _download(first) is None
    path.write_bytes(other + b"\n# changed after publication")
    _drop_ui_cache(second)
    second.run()
    assert not second.exception and _download(second) is None


def test_blocked_snippet_preserves_previous_publication(output):
    app = _app()
    _generate(app)
    original = _download(app)
    app.session_state["passed_actions"] = [TransformationAction(1, "test", "blocked", [], code_snippet="import os")]
    _generate(app)
    assert app.error and any("secure pipeline validation" in msg.value for msg in app.text)
    assert _download(app) is None
    assert (output / "pipeline.py").read_bytes() == original


def test_atomic_replace_failure_keeps_original_and_cleans_staging(output, monkeypatch):
    path = output / "pipeline.py"
    path.write_bytes(b"original")

    def fail_replace(staged, target):
        assert Path(staged).parent == target.parent == output and target == path
        assert b"pd.read_csv" in Path(staged).read_bytes()
        raise PermissionError("locked")

    monkeypatch.setattr(code_builder.os, "replace", fail_replace)
    with pytest.raises(PermissionError, match="locked"):
        code_builder.build_pipeline([], dataset_name="test", version_chain=["raw"],
                                    input_csv_path="input.csv", output_dir=output, fingerprint="test")
    assert list(output.iterdir()) == [path] and path.read_bytes() == b"original"


def test_native_input_and_output_selection_invalidate_signed_replay(output):
    app = _app(current_filename="records.parquet")
    assert app.text_input[0].value == "records.parquet"
    _generate(app)
    assert b"pd.read_parquet" in _download(app)
    app.selectbox(key="pipeline_output_format").set_value(".jsonl").run()
    assert _download(app) is None
    _generate(app)
    assert b"df.to_json('cleaned_dataset.jsonl', orient='records', lines=True" in _download(app)
