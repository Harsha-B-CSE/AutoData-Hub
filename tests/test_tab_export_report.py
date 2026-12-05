"""Exercise Tab 5 report generation and the actual Streamlit download payloads."""

from io import BytesIO
import json
import sys

import pandas as pd
from pypdf import PdfReader
import pytest
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

from core.dataset_manager import DatasetManager
from core.schema_inference import ModuleResult, TransformationAction
from modules.script_gen import exporter
from ui.tabs import tab_export


PARTIAL = "Generate On-Demand Partial Report"
STAGES = ("health_audit", "privacy", "imputation", "anomaly")
PRIVATE = "sample-not-for-export@example.test"


def _results():
    results = {name: ModuleResult.success(name, "baseline") for name in STAGES}
    results["health_audit"].metrics = {
        "quality_score": 89.5, "columns": {"email": {"sample_values": [PRIVATE]}},
        "profile": {"nested": {"sample_matches": [PRIVATE], "total": 2}},
        "preview": [{"email": PRIVATE}],
    }
    results["anomaly"].metrics = {"n_anomalies": 2}
    return results


@pytest.fixture
def make_app(tmp_path, monkeypatch):
    manager = DatasetManager(tmp_path / "scratch", tmp_path / "output")
    monkeypatch.setattr(tab_export, "DatasetManager", lambda: manager)
    monkeypatch.setattr(exporter, "_OUTPUT_DIR", tmp_path / "unused-default")

    # Keep access to AppTest's real media store after each script run ends.
    media = MemoryMediaFileStorage("/mock/media")
    monkeypatch.setattr("streamlit.testing.v1.app_test.MemoryMediaFileStorage", lambda _: media)

    def mount(*, results=None, no_frame=False):
        app = AppTest.from_string(
            "import streamlit as st\n"
            "from ui.tabs.tab_export import _render_pdf_report_generator\n"
            "s = st.session_state\n"
            "_render_pdf_report_generator(s.frame, s.version, s.results, s.actions, s.logs)",
            default_timeout=20,
        )
        state = app.session_state
        frame = None if no_frame else pd.DataFrame({"email": [PRIVATE, None], "count": [1, 2]})
        state["frame"] = frame
        state["version"] = "selected-version"
        state["current_filename"] = "Batch <A&B>.csv"
        state["dataset_versions"] = {"baseline": frame, "empty-placeholder": pd.DataFrame()}
        state["results"] = results or {}
        state["actions"] = []
        state["logs"] = []
        # The report must use the arguments, not stale execution state from another tab.
        state["module_results"] = _results()
        state["audit_logs"] = ["session-only-entry"]
        return app.run()

    return mount, media


def _generate(app, media, *, partial=True):
    assert not app.exception
    trigger = app.button(key="btn_generate_pdf")
    assert not trigger.disabled
    if partial:
        assert trigger.label == PARTIAL
    else:
        assert trigger.label.endswith("Generate PDF Report")
    trigger.click().run()
    assert not app.exception and not app.error
    download, = app.download_button
    assert not download.disabled
    return media.get_file(download.proto.url.rsplit("/", 1)[-1])


def _pdf_text(file, *, partial):
    assert file.mimetype == "application/pdf"
    assert file.filename == ("partial_audit_report.pdf" if partial else "audit_report.pdf")
    assert file.content.startswith(b"%PDF-")
    pdf = PdfReader(BytesIO(file.content), strict=True)
    assert ("Partial" in pdf.metadata.title) is partial
    return "\n".join(page.extract_text() for page in pdf.pages)


@pytest.mark.parametrize("all_results", [False, True], ids=["no-results", "all-results"])
def test_missing_reportlab_serves_only_metadata_json(make_app, monkeypatch, tmp_path, all_results):
    monkeypatch.setitem(sys.modules, "reportlab", None)
    mount, media = make_app
    app = mount(results=_results() if all_results else {})
    app.session_state["actions"] = [TransformationAction(1, "privacy", "mask", ["email"], {"sample": PRIVATE})]
    app.session_state["logs"] = [PRIVATE]
    app.run()
    assert any("pip install reportlab" in note.value and "JSON" in note.value for note in app.info)
    file = _generate(app, media)
    assert "metadata-only" in app.download_button[0].label.lower()
    assert file.filename.endswith(".json") and file.mimetype == "application/json"
    assert PRIVATE.encode() not in file.content
    assert json.loads(file.content) == {
        "report_type": "partial", "format": "metadata-only JSON", "dataset": "Batch <A&B>.csv",
        "version": "selected-version", "shape": {"rows": 2, "columns": 2}, "version_chain": ["baseline"],
        "stages": [{"module": s, "version": "baseline", "status": "success"} for s in STAGES] if all_results else [],
        "missing_stages": [] if all_results else list(STAGES), "action_count": 1, "audit_log_count": 1,
    }
    assert not list((tmp_path / "output").iterdir())


def test_empty_partial_pdf_does_not_invent_shape_results_or_lineage(make_app):
    pytest.importorskip("reportlab")
    mount, media = make_app
    app = mount(no_frame=True)
    assert app.info and not app.download_button
    text = _pdf_text(_generate(app, media), partial=True)
    assert "Partial Pipeline Execution Audit Report" in text
    assert "Unavailable" in text and "Not recorded" in text
    assert "No module results available" in text and "No transformation actions recorded" in text
    assert all(v not in text for v in ("baseline", "empty-placeholder", "v0_raw", "v1_privacy", "v2_imputed", "v3_anomaly"))


def test_partial_to_full_and_version_change_invalidate_download(make_app):
    pytest.importorskip("reportlab")
    mount, media = make_app
    results = _results()
    failed = ModuleResult.failure("anomaly", "anomaly-input", PRIVATE, metrics={"n_anomalies": 2})
    app = mount(results={**results, "privacy": None, "imputation": None, "anomaly": failed})
    app.session_state["actions"] = [TransformationAction(7, "anomaly", "count_flags", ["count"])]
    app.session_state["logs"] = ["recorded-audit-event", f"[IMPUTATION] Imputed column 'email' using Mode ({PRIVATE})."]
    app.run()
    assert any("privacy, imputation" in note.value for note in app.info)
    text = _pdf_text(_generate(app, media), partial=True)
    assert all(value in text for value in ("Batch <A&B>.csv", "selected-version", "2 rows x 2 columns",
                                           "health_audit", "Quality: 89.5/100", "Anomalies: 2", "count flags",
                                           "anomaly-input", "FAILED"))
    assert "Anomalies: 2 (0.0%)" not in text and PRIVATE not in text
    assert not app.run().exception and app.download_button

    app.session_state["results"] = results
    app.run()
    assert not app.info and not app.download_button
    text = _pdf_text(_generate(app, media, partial=False), partial=False)
    assert all(stage in text for stage in STAGES)
    assert "Full Audit Trail Log" in text and "recorded-audit-event" in text
    assert "profile.nested.total" in text
    assert "session-only-entry" not in text and PRIVATE not in text

    app.session_state["version"] = "replacement-version"
    app.run()
    assert not app.download_button
    text = _pdf_text(_generate(app, media, partial=False), partial=False)
    assert "replacement-version" in text and "selected-version" not in text


@pytest.mark.parametrize("change", ["data", "typed-data", "metrics", "actions", "logs", "style", "backend"])
def test_changed_context_hides_existing_pdf(make_app, monkeypatch, change):
    reportlab = pytest.importorskip("reportlab")
    mount, media = make_app
    app = mount(results=_results())
    if change == "typed-data":
        app.session_state["frame"] = pd.DataFrame({"mixed": [1, "1"]}, dtype=object)
        app.run()
    _generate(app, media, partial=False)
    if change == "data":
        app.session_state["frame"] = app.session_state["frame"].assign(count=[3, 4])
    elif change == "typed-data":
        app.session_state["frame"] = pd.DataFrame({"mixed": ["1", 1]}, dtype=object)
    elif change == "metrics":
        app.session_state["results"]["health_audit"].metrics["quality_score"] = 82.0
    elif change == "actions":
        app.session_state["actions"] = [TransformationAction(1, "privacy", "mask", ["email"])]
    elif change == "logs":
        app.session_state["logs"] = ["later entry"]
    elif change == "style":
        app.session_state["pdf_style_version"] = -1
    else:
        monkeypatch.setitem(sys.modules, "reportlab", None)
    app.run()
    assert not app.exception and not app.download_button
    assert "pdf_bytes_cache" not in app.session_state and "pdf_filename_cache" not in app.session_state
    if change == "backend":
        assert _generate(app, media).mimetype == "application/json"
        monkeypatch.setitem(sys.modules, "reportlab", reportlab)
        app.run()
        assert not app.exception and not app.download_button


def test_nested_json_binds_download_without_exposing_cells(make_app, monkeypatch):
    monkeypatch.setitem(sys.modules, "reportlab", None)
    mount, media = make_app
    app = mount()
    app.session_state["frame"] = pd.DataFrame({"nested": [{"emails": [PRIVATE]}]})
    app.run()
    file = _generate(app, media)
    assert json.loads(file.content)["shape"] == {"rows": 1, "columns": 1}
    assert PRIVATE.encode() not in file.content
    assert app.run().download_button
    app.session_state["frame"] = pd.DataFrame({"nested": [json.dumps({"emails": [PRIVATE]})]})
    assert not app.run().download_button


def test_identical_report_requests_use_isolated_output_paths(make_app, tmp_path):
    pytest.importorskip("reportlab")
    mount, media = make_app
    first = _generate(mount(), media)
    output = tmp_path / "output"
    original, = output.rglob("*.pdf")
    assert original.parent != output and original.read_bytes() == first.content
    second = _generate(mount(), media)
    new_file, = set(output.rglob("*.pdf")) - {original}
    assert new_file.parent != original.parent and new_file.read_bytes() == second.content
    assert original.read_bytes() == first.content and not (tmp_path / "unused-default").exists()
