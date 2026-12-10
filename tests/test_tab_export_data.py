"""Tab 5 must export the displayed data, not just a recognized pipeline stage."""

import io
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

from core.dataset_manager import DatasetManager
from ui.tabs import tab_export


@pytest.fixture(autouse=True)
def isolated_output(tmp_path, monkeypatch):
    manager = DatasetManager(tmp_path / "scratch", tmp_path / "output")
    monkeypatch.setattr(tab_export, "DatasetManager", lambda: manager)


def test_dataframe_resolution_order(monkeypatch):
    raw, latest, passed = (pd.DataFrame({"value": [n]}) for n in (1, 2, 3))
    state = {"active_version": "v0_raw", "dataset_versions": {
        "v0_raw": raw, "v3_anomaly": raw, "approved": latest, "pending": None, "empty": pd.DataFrame(),
    }}
    monkeypatch.setattr(st, "session_state", state)

    key, frame = tab_export._resolve_active_dataframe(passed)
    assert key == "v0_raw" and frame is raw
    for key in ("stale", "pending", "empty"):
        state["active_version"] = key
        label, frame = tab_export._resolve_active_dataframe(passed)
        assert label == "approved" and frame is latest
        assert state["active_version"] == key  # Export must not change the selection.
    state["dataset_versions"] = {"bad": "not a DataFrame"}
    label, frame = tab_export._resolve_active_dataframe(passed)
    assert label == "provided" and frame is passed
    for unusable in (None, pd.DataFrame(columns=["x"]), pd.DataFrame(index=[0])):
        assert tab_export._resolve_active_dataframe(unusable)[1] is None


def test_custom_versions_mount_tab_five_and_download_selected_rows(monkeypatch, tmp_path):
    media = MemoryMediaFileStorage("/mock/media")
    monkeypatch.setattr("streamlit.testing.v1.app_test.MemoryMediaFileStorage", lambda _: media)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=60)

    def download(key):
        widget = app.download_button(key=key)
        assert not widget.disabled
        return media.get_file(widget.proto.url.rsplit("/", 1)[-1])

    selected = pd.DataFrame({"value": [11, 17]})
    latest = pd.DataFrame({"value": [41]})
    app.session_state["dataset_versions"] = {"review/approved": selected, "newer": latest, "pending": None}
    app.session_state["active_version"] = "review/approved"
    app.run()
    assert not app.exception and any(tab.label.endswith("5. Export") for tab in app.tabs)
    for key, extension, read in (
        ("download_csv", "csv", pd.read_csv), ("download_excel", "xlsx", pd.read_excel),
        ("download_parquet", "parquet", pd.read_parquet),
    ):
        file = download(key)
        assert file.filename == f"cleaned_dataset_review_approved.{extension}"
        pd.testing.assert_frame_equal(read(io.BytesIO(file.content)), selected)

    app.button(key="btn_generate_pdf").click().run()
    app.button(key="btn_force_gen_script").click().run()
    assert not app.exception and not app.error
    report = download("btn_download_pdf_file")
    assert report.filename in ("partial_audit_report.pdf", "partial_audit_metadata.json") and report.content
    script = download("download_pipeline_script")
    assert script.filename == "pipeline.py" and script.content == (tmp_path / "output" / "pipeline.py").read_bytes()
    app.selectbox(key="version_selector").set_value("newer").run()
    assert not app.exception
    pd.testing.assert_frame_equal(pd.read_csv(io.BytesIO(download("download_csv").content)), latest)
    assert not any(w.key in ("btn_download_pdf_file", "download_pipeline_script") for w in app.download_button)


@pytest.mark.parametrize(("has_rows", "versions"), [(True, {}), (True, None), (False, {})])
def test_render_export_tab_with_argument_only(has_rows, versions):
    app = AppTest.from_string(
        "import streamlit as st\nfrom ui.tabs.tab_export import render_export_tab\n"
        "render_export_tab(st.session_state.input_df)"
    )
    app.session_state["dataset_versions"] = versions
    app.session_state["input_df"] = pd.DataFrame({"value": [5] if has_rows else []})
    app.run(timeout=30)
    assert not app.exception
    formats = [w for w in app.get("download_button") if w.proto.label.endswith(("CSV", "Excel", "Parquet"))]
    assert len(formats) == (3 if has_rows else 0)
    assert all(not w.proto.disabled for w in formats)
    if not has_rows:
        assert any("No non-empty dataset" in msg.value for msg in app.info)


def test_unavailable_encoder_does_not_hide_other_formats(monkeypatch):
    def unavailable(*args, **kwargs):
        raise ImportError("Parquet engine unavailable")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", unavailable)
    app = AppTest.from_string(
        "import pandas as pd\nfrom ui.tabs.tab_export import _render_download_buttons\n"
        "_render_download_buttons(pd.DataFrame({'value': [1]}), 'approved')"
    ).run()
    assert not app.exception
    disabled = {w.proto.label.split()[-1]: w.proto.disabled for w in app.get("download_button")}
    assert disabled == {"CSV": False, "Excel": False, "Parquet": True}
    assert any("Parquet engine unavailable" in w.value for w in app.warning)


def test_tab_export_hygiene_lineage_and_sha256_caption(monkeypatch):
    src = Path(tab_export.__file__).read_text(encoding="utf-8")
    assert "storage/out" not in src and ".mp4" not in src and ".zip" not in src

    infos = []
    captions = []
    monkeypatch.setattr(st, "session_state", {"active_version": None, "dataset_versions": {}})
    monkeypatch.setattr(st, "info", infos.append)
    monkeypatch.setattr(st, "caption", captions.append)
    monkeypatch.setattr(st, "markdown", lambda *a, **k: None)
    monkeypatch.setattr(st, "divider", lambda: None)
    monkeypatch.setattr(tab_export, "render_tab_guidance_header", lambda **k: None)
    monkeypatch.setattr(tab_export, "_render_pdf_report_generator", lambda *a, **k: None)
    monkeypatch.setattr(tab_export, "_render_pipeline_viewer", lambda *a, **k: None)
    monkeypatch.setattr(tab_export, "_render_action_queue", lambda *a, **k: None)
    monkeypatch.setattr(tab_export, "_render_audit_log", lambda *a, **k: None)
    monkeypatch.setattr(tab_export, "_render_download_buttons", lambda *a, **k: None)

    tab_export.render_export_tab(None)
    assert any("No non-empty dataset" in msg for msg in infos)

    infos.clear()
    captions.clear()
    raw = pd.DataFrame({"x": [1, 2]})
    imputed = pd.DataFrame({"x": [1, 2]})
    monkeypatch.setattr(
        st,
        "session_state",
        {
            "active_version": "v2_imputed",
            "dataset_versions": {"v0_raw": raw, "v2_imputed": imputed},
            "pipeline_bytes_cache": b"print('ok')\n",
        },
    )
    tab_export.render_export_tab(None)
    assert any("v2_imputed" in msg for msg in infos)
    assert any("v0_raw" in cap and "SHA-256:" in cap for cap in captions)
