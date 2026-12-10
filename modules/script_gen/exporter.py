"""
AutoData-Hub Module 5: Pipeline Script Generator & Audit Report PDF Exporter.

Compiles the ordered list of TransformationAction objects logged during the
AutoData-Hub pipeline into two deliverable artifacts:

1. `pipeline.py`  — A standalone, self-contained, executable Python script
   containing all transformation code snippets, auto-deduplicated imports,
   and human-readable section headers. All snippets pass through the AST
   security sandbox before inclusion.

2. `audit_report.pdf` — A ReportLab-generated PDF containing:
   - Dataset metadata (row count, column count, version chain)
   - Module-by-module execution summary (status, metrics, issues)
   - Tabular anomaly and quality score summaries
   - Full audit trail log with ISO-8601 timestamps
   - SHA-256 integrity checksums for both output artifacts

Strictly decoupled from UI frameworks (zero Streamlit dependencies).
All file writes target the ./output/ directory (Tier 3 Persistent Deliverables).
"""

from __future__ import annotations

import ast
import csv
import datetime
import hashlib
import io
import json
import os
import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from xml.sax.saxutils import escape as xml_escape

from core.dataset_manager import DatasetManager
from core.schema_inference import (
    ExecutionStatus,
    ModuleResult,
    TransformationAction,
)
from utils.ast_sandbox import ASTSandboxError, validate_code


# ---------------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------------
_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output"
REPLAY_INPUT_SUFFIXES = frozenset({
    ".csv", ".tsv", ".txt", ".xls", ".xlsx", ".xlsm", ".xltx", ".xltm",
    ".parquet", ".pq", ".feather", ".ft", ".json", ".jsonl", ".ndjson",
})
REPLAY_OUTPUT_SUFFIXES = (".csv", ".tsv", ".xlsx", ".parquet", ".feather", ".json", ".jsonl")


# ---------------------------------------------------------------------------
# Deliverable Artifact Dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeliverableArtifact:
    """Metadata for a generated output artifact with integrity checksum."""
    filename: str
    filepath: str
    size_bytes: int
    sha256: str
    created_at: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "filepath": self.filepath,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "created_at": self.created_at,
        }


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: str) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_output_dir() -> Path:
    """Create ./output/ if it does not exist and return its Path."""
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return _OUTPUT_DIR


def _replay_suffix(path: str, allowed: Sequence[str] | frozenset[str]) -> str:
    destination = PureWindowsPath(path)
    scheme = re.match(r"^[a-z][a-z0-9+.-]*:", path.lstrip(), flags=re.IGNORECASE)
    if (not path.strip() or "\x00" in path or destination.drive.startswith("\\\\")
            or (scheme and not re.match(r"^[a-z]:[\\/]", path, flags=re.IGNORECASE))):
        raise ValueError("Replay requires a local file path, not a URL or network share.")
    suffix = destination.suffix.lower()
    if suffix not in allowed:
        raise ValueError(f"Unsupported replay format {suffix!r}. Expected one of: {', '.join(sorted(allowed))}.")
    return suffix


def _replay_reader(path: str, delimiter: str | None, encoding: str | None, sheet: str | int) -> str:
    suffix = _replay_suffix(path, REPLAY_INPUT_SUFFIXES)
    if suffix in {".csv", ".tsv", ".txt"}:
        sep = delimiter if delimiter is not None else {".csv": ",", ".tsv": "\t"}.get(suffix)
        if sep is not None and (not isinstance(sep, str) or len(sep) != 1):
            raise ValueError("Expected a single delimiter character.")
        return (f"df = pd.read_csv({path!r}, sep={sep!r}, encoding={str(encoding or 'utf-8')!r}"
                + (", engine='python'" if sep is None else "") + ")")
    if suffix in {".xls", ".xlsx", ".xlsm", ".xltx", ".xltm"}:
        if type(sheet) not in (str, int):
            raise ValueError("Expected a sheet name or sheet number.")
        engine = "xlrd" if suffix == ".xls" else "openpyxl"
        return f"df = pd.read_excel({path!r}, sheet_name={sheet!r}, engine={engine!r})"
    if suffix in {".parquet", ".pq"}:
        return f"df = pd.read_parquet({path!r}, engine='pyarrow')"
    if suffix in {".feather", ".ft"}:
        return f"df = pd.read_feather({path!r})"
    if suffix in {".jsonl", ".ndjson"}:
        return (f"records = pd.read_json({path!r}, lines=True, dtype=False, convert_dates=False, precise_float=True)\n"
                "df = pd.json_normalize(records.to_dict('records'))")
    # A Series preserves the distinction between an array of records and a wrapped/single object.
    return (f"document = pd.read_json({path!r}, typ='series', dtype=False, convert_axes=False, convert_dates=False, precise_float=True)\n"
            "if isinstance(document.index, pd.RangeIndex):\n"
            "    records = document.tolist()\n"
            "else:\n"
            "    obj = document.to_dict()\n"
            "    records = next((obj[k] for k in ('data', 'records', 'items', 'results') if isinstance(obj.get(k), list)), [obj])\n"
            "df = pd.json_normalize(records)")


def _replay_writer(path: str) -> str:
    suffix = _replay_suffix(path, REPLAY_OUTPUT_SUFFIXES)
    writer = {
        ".csv": "to_csv({path}, index=False)", ".tsv": "to_csv({path}, sep='\\t', index=False)",
        ".xlsx": "to_excel({path}, index=False, engine='openpyxl')",
        ".parquet": "to_parquet({path}, index=False, engine='pyarrow')", ".feather": "to_feather({path})",
        ".json": "to_json({path}, orient='records', date_format='iso', force_ascii=False)",
        ".jsonl": "to_json({path}, orient='records', lines=True, date_format='iso', force_ascii=False)",
    }[suffix]
    return "df." + writer.format(path=repr(path))


# ---------------------------------------------------------------------------
# Pipeline Script Generator
# ---------------------------------------------------------------------------


def _source_label(value: str) -> str:
    """Keep labels inside a docstring or a single comment, never in executable code."""
    return json.dumps(str(value), ensure_ascii=False)[1:-1]


class PipelineScriptGenerator:
    """
    Compiles TransformationAction objects into a self-contained pipeline.py.
    """

    SCRIPT_HEADER = '''"""
AutoData-Hub — Auto-Generated Cleaning Pipeline
Generated by: AutoData-Hub Script Generator (Module 5)
Generated at: {timestamp}
Dataset: {dataset_name}
Version chain: {version_chain}

This script is a standalone, executable Python cleaning pipeline.
Run: python pipeline.py
"""

'''

    def generate(
        self,
        actions: List[TransformationAction],
        dataset_name: str = "dataset",
        version_chain: Optional[List[str]] = None,
        input_csv_path: str = "input.csv",
        output_csv_path: str = "cleaned_dataset.csv",
        validate_snippets: bool = True,
        *, delimiter: str | None = None, encoding: str | None = None, sheet_name: str | int = 0,
    ) -> str:
        """
        Compiles all TransformationActions into a pipeline.py source string.

        Parameters
        ----------
        actions : List[TransformationAction]
            Ordered action ledger from the full pipeline run.
        dataset_name : str
            Display name for the dataset.
        version_chain : Optional[List[str]]
            List of version tags in order, e.g. ['v0_raw', 'v1_privacy', 'v2_imputed', 'v3_anomaly'].
        input_csv_path : str
            Local input path. The suffix selects the reader; the keyword name is retained for callers.
        output_csv_path : str
            Local output path. The suffix selects the writer; its parent directory must exist.
        validate_snippets : bool
            If True, runs each code snippet through the AST sandbox before inclusion.

        Returns
        -------
        str : Complete Python source code of the pipeline script.
        """
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        chain_str = " → ".join(map(str, version_chain or [])) or "not recorded"
        input_csv_path, output_csv_path = str(input_csv_path), str(output_csv_path)
        reader = _replay_reader(input_csv_path, delimiter, encoding, sheet_name)
        writer = _replay_writer(output_csv_path)
        if os.path.normcase(os.path.abspath(input_csv_path)) == os.path.normcase(os.path.abspath(output_csv_path)):
            raise ValueError("Replay input and output must be different files.")

        # Sort actions by step_id for deterministic ordering
        sorted_actions = sorted(actions, key=lambda a: a.step_id)

        steps = []
        for action in sorted_actions:
            snippet = action.code_snippet.strip()
            if not snippet:
                continue

            if validate_snippets:
                try:
                    validate_code(snippet, raise_on_first=True)
                except (ASTSandboxError, SyntaxError) as exc:
                    raise ASTSandboxError(
                        f"Step {action.step_id} ({action.module}/{action.action_type}) "
                        f"failed secure pipeline validation: {exc}"
                    ) from exc

            steps.append((action, snippet))

        # Build script lines
        lines: List[str] = []

        # Header
        lines.append(
            self.SCRIPT_HEADER.format(
                timestamp=ts,
                dataset_name=_source_label(dataset_name),
                version_chain=_source_label(chain_str),
            )
        )

        # Consolidated imports block
        lines.append("# ── IMPORTS ─────────────────────────────────────────────────────")
        lines.append("import pandas as pd")
        if steps:
            lines.append("import numpy as np")
        lines.append("")
        lines.append("")

        # Data loading block
        lines.append("# ── DATA LOADING ─────────────────────────────────────────────────")
        lines.append(reader)
        lines.append(f'print(f"Loaded dataset: {{df.shape[0]}} rows x {{df.shape[1]}} columns")')
        lines.append("")
        lines.append("")

        # Per-module transformation sections
        module_display = {
            "health_audit": "MODULE 1 — DATA HEALTH AUDIT",
            "privacy": "MODULE 4 — PRIVACY & PII FIREWALL",
            "imputation": "MODULE 2 — MISSING VALUE IMPUTATION",
            "anomaly": "MODULE 3 — ENSEMBLE ANOMALY DETECTION",
        }

        previous = None
        for action, snippet in steps:
            if action.module != previous:
                display = module_display.get(action.module, f"MODULE — {action.module.upper()}")
                lines.append(f"# ── {_source_label(display)} {'─' * max(0, 65 - len(display))}")
                previous = action.module
            label = f"Step {action.step_id}: {action.action_type.replace('_', ' ').title()}"
            lines.append(f"# {_source_label(label)}")
            # Remove only complete, top-level imports already supplied in the header.
            # Never lift nested imports or change the execution order of ledger steps.
            body = snippet.splitlines()
            for node in ast.parse(snippet).body:
                if isinstance(node, ast.Import) and body[node.lineno - 1] in ("import pandas as pd", "import numpy as np"):
                    body[node.lineno - 1] = ""
            lines.extend(body)
            lines.append("")

        # Save output
        lines.append("# ── OUTPUT ───────────────────────────────────────────────────────")
        lines.append(writer)
        lines.append(f"print('Cleaned dataset saved to:', {output_csv_path!r})")
        lines.append(f'print(f"Final shape: {{df.shape[0]}} rows x {{df.shape[1]}} columns")')
        lines.append("")

        source = "\n".join(lines)
        if validate_snippets:
            validate_code(source)  # Check the assembled result after import deduplication, too.
        return source

    def write(
        self,
        actions: List[TransformationAction],
        dataset_name: str = "dataset",
        version_chain: Optional[List[str]] = None,
        input_csv_path: str = "input.csv",
        output_dir: Optional[Union[str, Path]] = None,
        validate_snippets: bool = True,
        output_path: Optional[Union[str, Path]] = None,
        *, output_csv_path: str = "cleaned_dataset.csv", delimiter: str | None = None,
        encoding: str | None = None, sheet_name: str | int = 0,
    ) -> DeliverableArtifact:
        """
        Generates and writes pipeline.py to the output directory.

        Returns
        -------
        DeliverableArtifact with SHA-256 checksum.
        """
        if output_path is not None:
            out_path = Path(output_path)
            out_dir = out_path.parent
        else:
            out_dir = Path(output_dir) if output_dir else _ensure_output_dir()
            out_path = out_dir / "pipeline.py"

        out_dir.mkdir(parents=True, exist_ok=True)

        script_src = self.generate(
            actions=actions,
            dataset_name=dataset_name,
            version_chain=version_chain,
            input_csv_path=input_csv_path,
            output_csv_path=output_csv_path, delimiter=delimiter, encoding=encoding, sheet_name=sheet_name,
            validate_snippets=validate_snippets,
        )

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(script_src)

        size = out_path.stat().st_size
        sha = _sha256_file(str(out_path))
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()

        return DeliverableArtifact(
            filename=out_path.name,
            filepath=str(out_path),
            size_bytes=size,
            sha256=sha,
            created_at=ts,
        )


# ---------------------------------------------------------------------------
# PDF Audit Report Generator
# ---------------------------------------------------------------------------


class PDFReportGenerator:
    """
    Generates a structured ReportLab PDF audit report summarizing the
    AutoData-Hub pipeline execution.
    """

    # Brand colors (RGB 0-1 range for ReportLab)
    DARK_BG = (0.06, 0.07, 0.10)
    ACCENT_BLUE = (0.22, 0.74, 0.98)
    ACCENT_PURPLE = (0.60, 0.49, 0.98)
    TEXT_LIGHT = (0.92, 0.93, 0.95)
    SUCCESS_GREEN = (0.27, 0.87, 0.62)
    WARNING_ORANGE = (0.98, 0.57, 0.18)
    ERROR_RED = (0.97, 0.44, 0.44)

    def generate(
        self,
        module_results: List[ModuleResult],
        actions: List[TransformationAction],
        dataset_name: str = "dataset",
        version_chain: Optional[List[str]] = None,
        audit_logs: Optional[List[str]] = None,
        output_dir: Optional[str] = None,
        *,
        dataset_version: Optional[str] = None,
        dataset_shape: Optional[Tuple[int, int]] = None,
        missing_stages: Sequence[str] = (),
    ) -> DeliverableArtifact:
        """
        Generates and saves audit_report.pdf.

        Parameters
        ----------
        module_results : List[ModuleResult]
            Results from all executed modules.
        actions : List[TransformationAction]
            Full action ledger.
        dataset_name : str
            Dataset display name.
        version_chain : Optional[List[str]]
            Version progression tags.
        audit_logs : Optional[List[str]]
            Combined audit log strings from all modules.
        output_dir : Optional[str]
            Override output directory path.
        dataset_version, dataset_shape
            Label and dimensions of the resolved export dataset, if available.
        missing_stages : Sequence[str]
            Unreported stages. A nonempty list produces a partial, summary-only PDF.

        Returns
        -------
        DeliverableArtifact with SHA-256 checksum.
        """
        from numbers import Real

        try:
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import cm
            from reportlab.platypus import (
                SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                HRFlowable, PageBreak,
            )
            from reportlab.lib.enums import TA_LEFT, TA_CENTER
        except ImportError:
            raise ImportError(
                "reportlab is required for PDF generation. "
                "Install with: pip install reportlab"
            )

        out_dir = Path(output_dir) if output_dir else _ensure_output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / ("partial_audit_report.pdf" if missing_stages else "audit_report.pdf")

        ts_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        title = "Partial Pipeline Execution Audit Report" if missing_stages else "Pipeline Execution Audit Report"

        doc = SimpleDocTemplate(
            str(out_path),
            title=title,
            pagesize=A4,
            rightMargin=1.8 * cm,
            leftMargin=1.8 * cm,
            topMargin=2 * cm,
            bottomMargin=2 * cm,
        )

        styles = getSampleStyleSheet()
        story = []

        # --- Style Definitions ---
        h1_style = ParagraphStyle(
            "H1Custom",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=27,
            spaceAfter=8,
            spaceBefore=4,
            textColor=colors.HexColor("#0C4A6E"),
        )
        h2_style = ParagraphStyle(
            "H2Custom",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            spaceAfter=6,
            spaceBefore=12,
            textColor=colors.HexColor("#3730A3"),
        )
        body_style = ParagraphStyle(
            "BodyCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            spaceAfter=4,
            textColor=colors.HexColor("#111827"),
            leading=14.5,
        )
        mono_style = ParagraphStyle(
            "MonoCustom",
            parent=styles["Code"],
            fontName="Courier",
            fontSize=8,
            textColor=colors.HexColor("#1F2937"),
            leading=11.5,
            leftIndent=4,
            rightIndent=4,
            spaceAfter=2,
        )
        caption_style = ParagraphStyle(
            "CaptionCustom",
            parent=styles["Normal"],
            fontSize=8,
            textColor=colors.HexColor("#475569"),
            spaceAfter=2,
        )

        table_header_style = ParagraphStyle(
            "TableHeaderCustom",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=colors.white,
        )
        table_cell_style = ParagraphStyle(
            "TableCellCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=11,
            textColor=colors.HexColor("#0F172A"),
        )
        table_label_style = ParagraphStyle(
            "TableLabelCustom",
            parent=table_cell_style,
            fontName="Helvetica-Bold",
            textColor=colors.HexColor("#1E3A5F"),
        )

        def _cell(value: Any, style: ParagraphStyle = table_cell_style) -> Paragraph:
            safe_text = xml_escape(str(value)).replace("\n", "<br/>")
            return Paragraph(safe_text, style)

        def _table_style(header_color: str = "#164E63") -> TableStyle:
            return TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("FONTSIZE", (0, 1), (-1, -1), 8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#0F172A")),
                ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#94A3B8")),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ])

        def _key_value_table_style() -> TableStyle:
            return TableStyle([
                ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E2E8F0")),
                ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#94A3B8")),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ])

        rule_color = colors.HexColor("#94A3B8")

        # ── TITLE PAGE ──────────────────────────────────────────────────────
        story.append(Spacer(1, 1 * cm))
        story.append(Paragraph("AutoData-Hub", h1_style))
        story.append(Paragraph(title, h2_style))
        story.append(HRFlowable(width="100%", thickness=1, color=rule_color))
        story.append(Spacer(1, 0.4 * cm))

        raw_meta_data = [
            ["Dataset", dataset_name],
            ["Reported Version", dataset_version or "Not recorded"],
            ["Dataset Shape", (f"{dataset_shape[0]:,} rows x {dataset_shape[1]:,} columns"
                               if dataset_shape is not None else "Unavailable")],
            ["Generated At", ts_str],
            ["Version Chain", " -> ".join(version_chain or ()) or "Not recorded"],
            ["Total Actions", str(len(actions))],
            ["Modules Executed", str(len(module_results))],
            ["Audit Log Entries", str(len(audit_logs or []))],
        ]
        if missing_stages:
            raw_meta_data.append(["Results Not Recorded", ", ".join(missing_stages)])
        meta_data = [
            [_cell(label, table_label_style), _cell(value)]
            for label, value in raw_meta_data
        ]
        meta_table = Table(meta_data, colWidths=[4 * cm, 12 * cm])
        meta_table.setStyle(_key_value_table_style())
        story.append(meta_table)
        story.append(Spacer(1, 0.6 * cm))

        # ── MODULE EXECUTION SUMMARY ─────────────────────────────────────────
        story.append(Paragraph("1. Module Execution Summary", h2_style))
        story.append(HRFlowable(width="100%", thickness=0.5, color=rule_color))
        story.append(Spacer(1, 0.2 * cm))

        summary_header = ["Module", "Status", "Version", "Key Metric", "Issues"]
        summary_rows = [[_cell(value, table_header_style) for value in summary_header]]

        for mr in module_results:
            # Pick the most informative single key metric
            key_metric = "-"
            metrics = mr.metrics or {}
            if isinstance(metrics.get("quality_score"), Real):
                key_metric = f"Quality: {metrics['quality_score']:.1f}/100"
            elif isinstance(metrics.get("n_anomalies"), Real):
                key_metric = f"Anomalies: {metrics['n_anomalies']}"
                if isinstance(metrics.get("anomaly_rate_pct"), Real):
                    key_metric += f" ({metrics['anomaly_rate_pct']:.1f}%)"
            elif isinstance(metrics.get("n_missing_imputed"), Real):
                key_metric = f"Imputed: {metrics['n_missing_imputed']}"
            elif isinstance(metrics.get("pii_columns_detected"), Real):
                key_metric = f"PII cols: {metrics['pii_columns_detected']}"

            status_str = mr.status.value.upper()
            issue_count = len(mr.issues or [])
            summary_rows.append([
                _cell(mr.module_name),
                _cell(status_str),
                _cell(mr.dataset_version),
                _cell(key_metric),
                _cell(str(issue_count)),
            ])

        if len(summary_rows) > 1:
            summary_table = Table(
                summary_rows,
                colWidths=[3.5 * cm, 2 * cm, 3 * cm, 5.5 * cm, 1.5 * cm],
                repeatRows=1,
            )
            summary_table.setStyle(_table_style())
            story.append(summary_table)
        else:
            story.append(Paragraph("No module results available.", body_style))

        story.append(Spacer(1, 0.6 * cm))

        # ── ACTION LEDGER ────────────────────────────────────────────────────
        story.append(Paragraph("2. Transformation Action Ledger", h2_style))
        story.append(HRFlowable(width="100%", thickness=0.5, color=rule_color))
        story.append(Spacer(1, 0.2 * cm))

        action_header = ["Step", "Module", "Action Type", "Target Columns"]
        action_rows = [[_cell(value, table_header_style) for value in action_header]]

        sorted_actions = sorted(actions, key=lambda a: a.step_id)
        for action in sorted_actions:
            cols_str = ", ".join(map(str, action.target_columns[:4]))
            if len(action.target_columns) > 4:
                cols_str += f" +{len(action.target_columns) - 4} more"
            action_rows.append([
                _cell(str(action.step_id)),
                _cell(action.module),
                _cell(action.action_type.replace("_", " ")),
                _cell(cols_str or "-"),
            ])

        if len(action_rows) > 1:
            action_table = Table(
                action_rows,
                colWidths=[1.2 * cm, 3 * cm, 5 * cm, 6.5 * cm],
                repeatRows=1,
            )
            action_table.setStyle(_table_style())
            story.append(action_table)
        else:
            story.append(Paragraph("No transformation actions recorded.", body_style))

        story.append(Spacer(1, 0.6 * cm))

        # ── PER-MODULE METRIC DETAILS ────────────────────────────────────────
        if missing_stages:
            story.append(Paragraph(
                "This partial report includes recorded stage summaries and action metadata only. "
                "Detailed metrics, issues and free-text audit entries are omitted.", body_style
            ))
        else:
            story.append(Paragraph("3. Per-Module Metric Details", h2_style))
            story.append(HRFlowable(width="100%", thickness=0.5, color=rule_color))

        def _metric_cells(metrics, prefix=""):
            # Never stringify an opaque table, record list or nested sample payload.
            for key, value in metrics.items():
                name = str(key).lower()
                if name in {"columns", "samples", "rows", "raw_rows", "records", "flagged_records"} or name.startswith("sample_"):
                    continue
                label = f"{prefix}.{key}" if prefix else str(key)
                if isinstance(value, dict):
                    yield from _metric_cells(value, label)
                elif isinstance(value, (list, tuple)):
                    if (name in {"all_null_columns", "zero_variance_columns", "active_algorithms"}
                            or prefix == "pii_findings") and all(isinstance(v, (str, Real)) for v in value):
                        yield [_cell(label), _cell(str(value)[:160])]
                elif value is None or isinstance(value, (str, Real)):
                    yield [_cell(label), _cell(str(value)[:160])]

        for mr in (() if missing_stages else module_results):
            story.append(Spacer(1, 0.3 * cm))
            module_title = xml_escape(mr.module_name.replace("_", " ").title())
            story.append(Paragraph(f"Module: {module_title} ({mr.status.value.upper()})", h2_style))

            if mr.metrics:
                metric_rows = [[
                    _cell("Metric", table_header_style),
                    _cell("Value", table_header_style),
                ]]
                metric_rows.extend(_metric_cells(mr.metrics))

                metric_table = Table(
                    metric_rows,
                    colWidths=[7 * cm, 8.7 * cm],
                    repeatRows=1,
                )
                metric_table.setStyle(_table_style())
                story.append(metric_table)

            if mr.issues:
                story.append(Spacer(1, 0.2 * cm))
                story.append(Paragraph("Issues:", body_style))
                for issue in mr.issues:
                    story.append(Paragraph(f"- {xml_escape(str(issue)[:200])}", mono_style))

        # ── AUDIT TRAIL LOG ──────────────────────────────────────────────────
        if not missing_stages:
            story.append(PageBreak())
            story.append(Paragraph("4. Full Audit Trail Log", h2_style))
            story.append(HRFlowable(width="100%", thickness=0.5, color=rule_color))
            story.append(Spacer(1, 0.2 * cm))

            combined_logs = audit_logs or []
            for entry in combined_logs[:500]:
                text = str(entry)
                # The imputer's mode log contains a literal source cell, not just its strategy.
                if "[IMPUTATION] Imputed column " in text and " using Mode (" in text:
                    text = text.partition(" using Mode (")[0] + " using Mode."
                story.append(Paragraph(xml_escape(text[:200]), mono_style))
            if len(combined_logs) > 500:
                story.append(Paragraph(
                    f"... {len(combined_logs) - 500} additional log entries truncated.", caption_style
                ))
            if not combined_logs:
                story.append(Paragraph("No audit log entries recorded.", body_style))

        story.append(Spacer(1, 0.6 * cm))

        # ── INTEGRITY CHECKSUMS PLACEHOLDER ─────────────────────────────────
        story.append(Paragraph(f"{3 if missing_stages else 5}. Artifact Integrity", h2_style))
        story.append(HRFlowable(width="100%", thickness=0.5, color=rule_color))
        story.append(Spacer(1, 0.2 * cm))
        story.append(Paragraph(
            "The exporter calculates a SHA-256 checksum from the finished PDF.",
            body_style,
        ))

        # ── BUILD PDF ────────────────────────────────────────────────────────
        def _draw_page_footer(canvas, document) -> None:
            canvas.saveState()
            page_width, _ = A4
            footer_y = 1.15 * cm
            canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
            canvas.setLineWidth(0.5)
            canvas.line(document.leftMargin, footer_y + 0.3 * cm,
                        page_width - document.rightMargin, footer_y + 0.3 * cm)
            canvas.setFillColor(colors.HexColor("#334155"))
            canvas.setFont("Helvetica", 7.5)
            canvas.drawString(document.leftMargin, footer_y, "AutoData-Hub | Audit Report")
            canvas.drawRightString(
                page_width - document.rightMargin,
                footer_y,
                f"Page {document.page}",
            )
            canvas.restoreState()

        doc.build(
            story,
            onFirstPage=_draw_page_footer,
            onLaterPages=_draw_page_footer,
        )

        size = out_path.stat().st_size
        sha = _sha256_file(str(out_path))
        created_ts = datetime.datetime.now(datetime.timezone.utc).isoformat()

        return DeliverableArtifact(
            filename=out_path.name,
            filepath=str(out_path),
            size_bytes=size,
            sha256=sha,
            created_at=created_ts,
        )


# ---------------------------------------------------------------------------
# Convenience API
# ---------------------------------------------------------------------------


def export_pipeline_script(
    actions: List[Any],
    dataset_name: str = "dataset",
    version_chain: Optional[List[str]] = None,
    input_csv_path: str = "input.csv",
    output_dir: Optional[Union[str, Path]] = None,
    output_path: Optional[Union[str, Path]] = None,
    validate_snippets: bool = True,
    *, output_csv_path: str = "cleaned_dataset.csv", delimiter: str | None = None,
    encoding: str | None = None, sheet_name: str | int = 0,
) -> DeliverableArtifact:
    """
    Generates and saves the standalone pipeline.py cleaning script.

    Parameters
    ----------
    actions : List[TransformationAction]
        Ordered ledger of transformation actions from the full pipeline.
    dataset_name : str
        Display name for the dataset (used in script header).
    version_chain : Optional[List[str]]
        Dataset version progression labels.
    input_csv_path : str
        Local input path embedded in the script; its suffix selects the file format.
    output_dir : Optional[Union[str, Path]]
        Directory to save the pipeline script. Defaults to DatasetManager().get_output_dir().
    output_path : Optional[Union[str, Path]]
        Specific path for the pipeline script (overrides output_dir).
    validate_snippets : bool
        Run AST security sandbox validation on each snippet before inclusion.

    Returns
    -------
    DeliverableArtifact : Metadata including filepath and SHA-256 checksum.
    """
    # Standardize target output path
    if output_path is not None:
        target_file = Path(output_path)
        target_dir = target_file.parent
    else:
        target_dir = Path(output_dir) if output_dir else DatasetManager().get_output_dir()
        target_file = target_dir / "pipeline.py"

    target_dir.mkdir(parents=True, exist_ok=True)

    # Generate code string from actions and write to target_file
    return PipelineScriptGenerator().write(
        actions=actions,
        dataset_name=dataset_name,
        version_chain=version_chain,
        input_csv_path=input_csv_path,
        output_path=target_file,
        output_csv_path=output_csv_path, delimiter=delimiter, encoding=encoding, sheet_name=sheet_name,
        validate_snippets=validate_snippets,
    )


def export_audit_pdf(
    module_results: List[ModuleResult],
    actions: List[TransformationAction],
    dataset_name: str = "dataset",
    version_chain: Optional[List[str]] = None,
    audit_logs: Optional[List[str]] = None,
    output_dir: Optional[str] = None,
    *,
    dataset_version: Optional[str] = None,
    dataset_shape: Optional[Tuple[int, int]] = None,
    missing_stages: Sequence[str] = (),
) -> DeliverableArtifact:
    """
    Generates and saves the audit_report.pdf.

    Parameters
    ----------
    module_results : List[ModuleResult]
        Execution results from all pipeline modules.
    actions : List[TransformationAction]
        Full action ledger.
    dataset_name : str
        Dataset display name.
    version_chain : Optional[List[str]]
        Dataset version progression tags.
    audit_logs : Optional[List[str]]
        Combined audit log strings from all modules.
    output_dir : Optional[str]
        Override output directory. Defaults to ./output/.
    dataset_version, dataset_shape
        Label and dimensions of the resolved dataset.
    missing_stages : Sequence[str]
        Unreported stages to identify on a partial PDF.

    Returns
    -------
    DeliverableArtifact : Metadata including filepath and SHA-256 checksum.
    """
    generator = PDFReportGenerator()
    return generator.generate(
        module_results=module_results,
        actions=actions,
        dataset_name=dataset_name,
        version_chain=version_chain,
        audit_logs=audit_logs,
        output_dir=output_dir,
        dataset_version=dataset_version,
        dataset_shape=dataset_shape,
        missing_stages=missing_stages,
    )
