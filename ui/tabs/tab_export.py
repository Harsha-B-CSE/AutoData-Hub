"""AutoData-Hub Tab 5: Export & Versioning.

Displays pipeline action queue timeline, clean CSV/Excel/Parquet downloads,
ReportLab PDF report generation, and syntax-highlighted pipeline.py viewer.
"""

from __future__ import annotations

from html import escape
import hashlib
import io
import json
from pathlib import Path, PureWindowsPath
import re
import secrets
import tempfile

import pandas as pd
import streamlit as st

from core.dataset_manager import DatasetManager
from core.schema_inference import ModuleResult, TransformationAction
from modules.script_gen import code_builder
from modules.script_gen.exporter import REPLAY_INPUT_SUFFIXES, REPLAY_OUTPUT_SUFFIXES
from ui.theme import badge, section_header
from ui.utils_ux import render_tab_guidance_header


_PDF_REPORT_STYLE_VERSION = 3


# ==========================================
# Action Queue & Audit Log Components
# ==========================================

def _render_action_queue(action_ledger: list) -> None:
    """Renders the action ledger as a timeline."""
    st.markdown(section_header("📜 Action Queue (Ledger)"), unsafe_allow_html=True)

    if not action_ledger:
        st.info(
            "No actions logged yet. Run the pipeline "
            "(Health Audit → Privacy → Imputation → Anomaly) to populate this queue."
        )
        return

    sorted_actions = sorted(action_ledger, key=lambda a: getattr(a, "step_id", 0))

    for action in sorted_actions[:50]:
        col1, col2, col3 = st.columns([1, 1, 3])

        with col1:
            badge_class = (
                "success" if action.step_id <= 10
                else ("accent" if action.step_id <= 20 else "warning")
            )
            st.markdown(badge(f"Step {action.step_id}", badge_class), unsafe_allow_html=True)

        with col2:
            st.markdown(f"**{action.module.upper()}**")
            st.caption(action.action_type.replace("_", " ").title())

        with col3:
            targets = getattr(action, "target_columns", [])
            st.markdown(
                f"**Target:** {', '.join(map(str, targets[:3]))}"
                f"{' ...' if len(targets) > 3 else ''}"
            )
            st.markdown(f"**Parameters:** {action.parameters or '—'}")

        st.markdown("---")

    if len(sorted_actions) > 50:
        st.caption(f"... and {len(sorted_actions) - 50} newer actions (truncated for UI).")


def _render_audit_log(audit_logs: list) -> None:
    """Renders combined audit log from all modules."""
    st.markdown(section_header("📋 Combined Audit Log"), unsafe_allow_html=True)

    if not audit_logs:
        st.info("No audit entries yet. Run pipeline modules to generate logs.")
        return

    for entry in reversed(audit_logs[-50:]):
        entry = str(entry)
        timestamp_part = ""
        if "[" in entry and "]" in entry:
            ts_part = entry.split("[", 1)[1].split("]", 1)[0]
            timestamp_part = f"[{ts_part}]"
            entry = entry.replace(f"[{ts_part}] ", "")

        icon = (
            "🔍" if "HEALTH" in entry.upper()
            else ("🔒" if "PRIVACY" in entry.upper()
            else ("⚙️" if "IMPUTATION" in entry.upper()
            else ("📊" if "ANOMALY" in entry.upper() else "📝")))
        )

        log_line = f"{icon} {entry}"
        if timestamp_part:
            log_line = f"{timestamp_part} — {log_line}"

        st.markdown(
            f'<div style="font-family: monospace; font-size: 0.9em;">'
            f'{escape(log_line)}</div>',
            unsafe_allow_html=True,
        )


# ==========================================
# Export & Download Components
# ==========================================

def _resolve_active_dataframe(df_param: pd.DataFrame | None) -> tuple[str, pd.DataFrame | None]:
    """Return the selected exportable frame, the newest usable version, or the caller's frame."""
    versions = st.session_state.get("dataset_versions", {})
    if isinstance(versions, dict):
        active = st.session_state.get("active_version")
        frame = versions.get(active)
        if isinstance(frame, pd.DataFrame) and not frame.empty:
            return str(active), frame
        for key, frame in reversed(versions.items()):
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                return str(key), frame
    if isinstance(df_param, pd.DataFrame) and not df_param.empty:
        return "provided", df_param
    return "", None


def _render_download_buttons(df: pd.DataFrame, version_key: str) -> None:
    """One failed encoder must not hide the other formats or the rest of Tab 5."""
    st.markdown(section_header("⬇️ Export Clean Dataset"), unsafe_allow_html=True)
    safe_key = re.sub(r"[^\w.-]+", "_", version_key).strip("._-")[:80] or "dataset"

    def excel_bytes():
        buffer = io.BytesIO()
        df.to_excel(buffer, engine="openpyxl", index=False, sheet_name="Cleaned_Data")
        return buffer.getvalue()

    def parquet_bytes():
        try:
            return df.to_parquet(index=False, engine="pyarrow")
        except Exception as arrow_error:
            try:
                return df.to_parquet(index=False, engine="fastparquet")
            except ImportError:
                raise arrow_error

    formats = (
        ("📄 Download CSV", "csv", "text/csv", "download_csv", lambda: df.to_csv(index=False).encode("utf-8")),
        ("📊 Download Excel", "xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "download_excel", excel_bytes),
        ("📦 Download Parquet", "parquet", "application/octet-stream", "download_parquet", parquet_bytes),
    )
    for column, (label, ext, mime, key, encode) in zip(st.columns(3), formats):
        with column:
            try:
                payload = encode()
            except Exception as exc:
                payload = None
                st.warning(f"{ext.upper()} export unavailable: {exc}")
            st.download_button(
                label=label, data=payload if payload is not None else b"", disabled=payload is None,
                file_name=f"cleaned_dataset_{safe_key}.{ext}", mime=mime, key=key,
                width="stretch", on_click="ignore",
            )


# ==========================================
# Report & Pipeline Script Generators
# ==========================================

def _frame_fingerprint(df: pd.DataFrame) -> str | None:
    """Bind a download to the frame's schema and values without retaining its rows."""
    schema = (df.shape, list(map(repr, df.columns)), list(map(str, df.dtypes)), df.index.names)
    digest = hashlib.sha256(repr(schema).encode("utf-8", errors="backslashreplace"))

    def object_key(value):
        if pd.api.types.is_scalar(value):
            return f"{type(value).__qualname__}:{value!r}"
        text = json.dumps(value, sort_keys=True, allow_nan=False)
        if json.loads(text) != (list(value) if isinstance(value, tuple) else value):
            raise ValueError("Cell has no lossless JSON representation")
        return f"{type(value).__qualname__}:{text}"

    try:
        for _, values in ((None, df.index), *df.items()):
            if values.dtype == object:
                # Pandas alone can hash the integer 1 and the string "1" identically.
                kind = pd.api.types.infer_dtype(values, skipna=False)
                digest.update(kind.encode())
                if kind != "string":
                    values = values.map(object_key)
            digest.update(pd.util.hash_pandas_object(values, index=False).to_numpy())
    except (TypeError, ValueError, OverflowError, RecursionError, NotImplementedError):
        return None
    return digest.hexdigest()


def _render_pdf_report_generator(
    df: pd.DataFrame | None,
    version_key: str,
    module_results: dict[str, ModuleResult],
    action_ledger: list[TransformationAction],
    audit_logs: list[str],
) -> None:
    """Generate a full or partial audit report for the resolved export dataset."""
    st.markdown(section_header("📊 Generate Audit Report PDF"), unsafe_allow_html=True)

    try:
        from reportlab import platypus  # noqa: F401 - check the PDF renderer itself
        has_reportlab = True
    except ImportError:
        has_reportlab = False

    results = [result for result in module_results.values() if isinstance(result, ModuleResult)]
    recorded = {result.module_name for result in results}
    missing = [
        stage for stage in ("health_audit", "privacy", "imputation", "anomaly")
        if stage not in recorded
    ]
    partial = bool(missing) or not has_reportlab
    if missing:
        st.info(f"No results recorded for: {', '.join(missing)}. A partial report is available now.")
    if not has_reportlab:
        st.info(
            "ReportLab is unavailable. The partial report is metadata-only JSON, not a PDF. "
            "To restore PDF downloads, run `python -m pip install reportlab` in the app's "
            "environment and restart Streamlit."
        )

    dataset_name = st.session_state.get("current_filename")
    shape = df.shape if df is not None else None
    versions = st.session_state.get("dataset_versions", {})
    version_chain = [
        str(name) for name, frame in versions.items()
        if isinstance(frame, pd.DataFrame) and not frame.empty
    ] if isinstance(versions, dict) else []
    metadata = {
        "report_type": "partial" if partial else "full",
        "format": "PDF" if has_reportlab else "metadata-only JSON",
        "dataset": dataset_name,
        "version": version_key,
        "shape": {"rows": shape[0], "columns": shape[1]} if shape is not None else None,
        "version_chain": version_chain,
        "stages": [
            {"module": r.module_name, "version": r.dataset_version, "status": r.status.value}
            for r in results
        ],
        "missing_stages": missing,
        "action_count": len(action_ledger),
        "audit_log_count": len(audit_logs),
    }

    col1, col2 = st.columns([1, 2])
    with col1:
        generate = st.button(
            "Generate On-Demand Partial Report" if partial else "📄 Generate PDF Report",
            key="btn_generate_pdf", width="stretch",
            help=(
                "**What it does:** Compiles an audit-trail PDF (with version history, actions ledger, and quality metrics).\n\n"
                "**When to use:** After running your desired pipeline stages for compliance sign-off or handoff.\n\n"
                "**When NOT to use:** Before finalizing settings if you are still iterating."
            ),
        )
        if generate or "pdf_bytes_cache" in st.session_state:
            frame_id = _frame_fingerprint(df) if df is not None else None
            context = (
                metadata, st.session_state.get("processed_upload_fingerprint"),
                [(r.metrics, r.issues) for r in results], action_ledger, audit_logs, frame_id,
            )
            fingerprint = None
            if df is None or frame_id is not None:
                fingerprint = hashlib.sha256(repr(context).encode("utf-8", errors="backslashreplace")).hexdigest()
            if (
                generate or fingerprint is None or st.session_state.get("pdf_fingerprint_cache") != fingerprint
                or st.session_state.get("pdf_style_version") != _PDF_REPORT_STYLE_VERSION
            ):
                st.session_state.pop("pdf_bytes_cache", None)
                st.session_state.pop("pdf_filename_cache", None)

        if generate:
            with st.spinner("Preparing audit report..."):
                try:
                    if has_reportlab:
                        from modules.script_gen.exporter import export_audit_pdf

                        # Even simultaneous requests for identical reports must not share a file.
                        report_dir = tempfile.mkdtemp(prefix="report_", dir=DatasetManager().get_output_dir())
                        artifact = export_audit_pdf(
                            module_results=results, actions=action_ledger, audit_logs=audit_logs,
                            dataset_name=dataset_name or "Not recorded", version_chain=version_chain,
                            dataset_version=version_key, dataset_shape=shape, missing_stages=missing,
                            output_dir=report_dir,
                        )
                        data, filename = Path(artifact.filepath).read_bytes(), artifact.filename
                    else:
                        data = json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8")
                        filename = "partial_audit_metadata.json"

                    st.session_state["pdf_bytes_cache"] = data
                    st.session_state["pdf_filename_cache"] = filename
                    st.session_state["pdf_fingerprint_cache"] = fingerprint
                    st.session_state["pdf_style_version"] = _PDF_REPORT_STYLE_VERSION
                    st.success(f"Generated {filename} ({len(data):,} bytes).")
                    st.caption(f"SHA-256: `{hashlib.sha256(data).hexdigest()}`")
                except Exception as exc:
                    st.error(f"Report generation failed: {exc}")

        if "pdf_bytes_cache" in st.session_state:
            label = "Download Partial Audit Report (PDF)" if partial else "⬇️ Click Here to Download PDF"
            st.download_button(
                label=label if has_reportlab else "Download Metadata-Only Partial Report (JSON)",
                data=st.session_state["pdf_bytes_cache"],
                file_name=st.session_state["pdf_filename_cache"],
                mime="application/pdf" if has_reportlab else "application/json",
                width="stretch",
                key="btn_download_pdf_file",
                on_click="ignore",
            )

    with col2:
        st.markdown(f"**Status:** {len(results)} module results recorded")
        st.markdown(f"**Actions:** {len(action_ledger)} logged")
        st.markdown(f"**Versions:** {len(version_chain)} recorded")


def _pipeline_fingerprint(
    version_key: str, versions: dict[str, pd.DataFrame], action_ledger: list[TransformationAction],
    input_csv_path: str, df: pd.DataFrame | None, output_file: str,
) -> str:
    """Derive a session-private key for this dataset, lineage, ledger and input."""
    state = st.session_state
    if "_pipeline_session_key" not in state:
        state["_pipeline_session_key"] = secrets.token_hex(32)
    registered = version_key in versions
    identity = state.get("processed_upload_fingerprint") if registered else None
    if not identity:
        source = versions.get("v0_raw") if registered else None
        if source is None:
            source = df if df is not None else versions.get(version_key)
        identity = _frame_fingerprint(source) if isinstance(source, pd.DataFrame) else None
        if identity is None:
            return secrets.token_hex(32)
    payload = {
        "session": state["_pipeline_session_key"],
        "dataset": state.get("current_filename"),
        "identity": identity,
        "version": version_key,
        "chain": list(versions),
        "input": input_csv_path, "output": output_file, "replay_format_version": 2,
        "text_options": state.get("replay_text_options"),
        "actions": [a.to_dict() for a in action_ledger],
    }
    encoded = json.dumps(payload, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _render_pipeline_viewer(
    version_key: str, action_ledger: list[TransformationAction], df: pd.DataFrame | None = None,
) -> None:
    """Generate on demand or show the verified script for the current inputs."""
    st.markdown(section_header("⚙️ Generated Pipeline Script Viewer"), unsafe_allow_html=True)
    state = st.session_state
    dataset_name = str(state.get("current_filename") or "dataset")
    filename = PureWindowsPath(dataset_name).name
    input_csv_path = st.text_input(
        "Local input file for pipeline.py", value=filename if PureWindowsPath(filename).suffix.lower() in REPLAY_INPUT_SUFFIXES else "input.csv",
        help="Use a local delimited text, Excel, Parquet, Feather, JSON or JSON Lines file. "
             "For a database source, supply a local export; credentials are not included.",
    )
    output_suffix = st.selectbox("Replay output format", REPLAY_OUTPUT_SUFFIXES, key="pipeline_output_format")
    output_file = f"cleaned_dataset{output_suffix}"
    st.caption(
        f"{len(action_ledger)} actions are logged. The script replays their validated snippets "
        f"and writes {output_file}."
        if action_ledger else
        f"No actions are logged. Generate a starter that reads the input file and writes {output_file} "
        "without applying any transformations."
    )
    generate = st.button("Generate pipeline.py", key="btn_force_gen_script", width="stretch",
                         disabled=not input_csv_path.strip())
    if not input_csv_path.strip():
        st.info("Enter a local input path to enable generation.")
        return

    try:
        output_dir = DatasetManager().get_output_dir()
        cached = state.get("pipeline_bytes_cache")
        if not generate and cached is None and not (output_dir / "pipeline.py").is_file():
            st.info("No pipeline.py is available. Select Generate pipeline.py to create it for these inputs.")
            return
        history = state.get("dataset_versions")
        if not isinstance(history, dict):
            history = {}
        versions = {str(key): frame for key, frame in history.items()
                    if isinstance(frame, pd.DataFrame) and not frame.empty}
        fingerprint = _pipeline_fingerprint(version_key, versions, action_ledger, input_csv_path, df, output_file)
        if generate:
            version_chain = list(versions)
            if version_key and version_key not in version_chain:
                version_chain.append(version_key)
            with st.spinner("Validating and generating pipeline.py..."):
                pipeline_bytes = code_builder.build_pipeline(
                    action_ledger, dataset_name=dataset_name, version_chain=version_chain,
                    input_csv_path=input_csv_path, output_dir=output_dir, fingerprint=fingerprint, output_file=output_file,
                    **((state.get("replay_text_options") or {}) if PureWindowsPath(input_csv_path).suffix.lower() == PureWindowsPath(filename).suffix.lower() else {}),
                )
            st.success("Generated output/pipeline.py. No code was executed.")
        elif cached is not None and state.get("pipeline_fingerprint_cache") == fingerprint:
            pipeline_bytes = cached
        else:
            pipeline_bytes = code_builder.read_matching_pipeline(output_dir, fingerprint)
    except (OSError, TypeError, ValueError) as exc:
        st.error("Could not prepare pipeline.py. No new script was published.")
        st.text(str(exc))
        return

    if pipeline_bytes is None:
        st.info("No matching pipeline.py is available. Select Generate pipeline.py to create it for these inputs.")
        return
    state["pipeline_bytes_cache"] = pipeline_bytes
    state["pipeline_fingerprint_cache"] = fingerprint
    st.code(pipeline_bytes.decode("utf-8"), language="python")
    st.caption(f"File: `pipeline.py` ({len(pipeline_bytes):,} bytes)")
    st.download_button(
        "Download pipeline.py", data=pipeline_bytes, file_name="pipeline.py", mime="text/x-python",
        width="stretch", key="download_pipeline_script", on_click="ignore",
    )


# ==========================================
# Main Entry Point
# ==========================================

def render_export_tab(
    df: pd.DataFrame | None,
    module_results: dict | None = None,
    action_ledger: list | None = None,
    audit_logs: list | None = None,
) -> None:
    """Render the tabular dataset, audit report, replay script, and run history."""
    render_tab_guidance_header(
        title="Export & Versioning Studio",
        objective="Download the selected tabular dataset, audit its transformations, and reproduce the cleaning steps.",
        methodology=(
            "Compiles the immutable TransformationAction ledger into standalone "
            "pipeline.py scripts, ReportLab PDF executive reports, and Parquet/CSV/XLSX."
        ),
        deliverable="CSV, Excel or Parquet data, an audit report, and a validated pipeline.py replay script.",
    )
    st.markdown("# 📤 Export & Versioning Studio")

    if module_results is None:
        module_results = st.session_state.get("module_results") or {}
    if action_ledger is None:
        action_ledger = st.session_state.get("action_ledger") or []
    if audit_logs is None:
        audit_logs = st.session_state.get("audit_logs") or []

    export_version, clean_df = _resolve_active_dataframe(df)
    if clean_df is not None:
        rows, columns = clean_df.shape
        selected = st.session_state.get("active_version")
        notice = "The selected version has no exportable data. " if selected is not None and str(selected) != export_version else ""
        st.info(f"{notice}Exporting **{export_version}** ({rows:,} rows × {columns:,} columns).")
        history = st.session_state.get("dataset_versions")
        lineage = (
            [str(k) for k, v in history.items() if isinstance(v, pd.DataFrame) and not v.empty]
            if isinstance(history, dict)
            else []
        )
        lineage_text = " → ".join(lineage) if lineage else export_version
        cached_pdf = st.session_state.get("pdf_bytes_cache")
        cached_pipe = st.session_state.get("pipeline_bytes_cache")
        upload_fp = st.session_state.get("processed_upload_fingerprint")
        artifact_sha = (
            hashlib.sha256(cached_pipe).hexdigest()
            if isinstance(cached_pipe, (bytes, bytearray))
            else (
                hashlib.sha256(cached_pdf).hexdigest()
                if isinstance(cached_pdf, (bytes, bytearray))
                else (str(upload_fp) if upload_fp else None)
            )
        )
        checksum_suffix = f" | SHA-256: `{artifact_sha}`" if artifact_sha else ""
        st.caption(f"Version lineage: `{lineage_text}`{checksum_suffix}")
        _render_download_buttons(clean_df, version_key=export_version)
    else:
        st.info("No non-empty dataset to download. Upload a CSV or XLSX in the sidebar, or select a tabular version with rows and columns.")

    st.divider()
    _render_pdf_report_generator(clean_df, export_version, module_results, action_ledger, audit_logs)
    st.divider()
    _render_pipeline_viewer(export_version, action_ledger, clean_df)
    st.divider()
    ledger, log = st.columns(2)
    with ledger:
        _render_action_queue(action_ledger)
    with log:
        _render_audit_log(audit_logs)
