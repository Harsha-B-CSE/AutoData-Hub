"""Test suite for Module 5: Script Generator & PDF Exporter."""
import os

import numpy as np
import pandas as pd
from core.schema_inference import (
    TransformationAction, ExecutionStatus, ModuleResult
)
from modules.script_gen.exporter import (
    PipelineScriptGenerator, export_pipeline_script, DeliverableArtifact
)
from utils.ast_sandbox import validate_code, ASTSandboxError, is_safe

# --------------------------------------------------------------------------
# Test 1: AST Sandbox — safe code passes
# --------------------------------------------------------------------------
safe_snippet = """
import pandas as pd
import numpy as np
df['age'] = df['age'].fillna(df['age'].median())
"""
violations = validate_code(safe_snippet, raise_on_first=False)
assert violations == [], f"Unexpected violations: {violations}"
print("Test 1 PASS: AST sandbox accepts safe Pandas code")

# --------------------------------------------------------------------------
# Test 2: AST Sandbox — blocked imports caught
# --------------------------------------------------------------------------
dangerous_snippets = [
    "import os\nos.system('rm -rf /')",
    "import subprocess\nsubprocess.run(['ls'])",
    "eval('__import__(\"os\").system(\"whoami\")')",
    "exec('import sys')",
]
for snip in dangerous_snippets:
    assert not is_safe(snip), f"Should have blocked: {snip[:40]}"
print("Test 2 PASS: AST sandbox blocks os/subprocess/eval/exec correctly")

# --------------------------------------------------------------------------
# Test 3: AST Sandbox — network imports blocked
# --------------------------------------------------------------------------
net_snips = [
    "import requests\nrequests.get('http://evil.com')",
    "from urllib import request",
]
for snip in net_snips:
    assert not is_safe(snip), f"Should have blocked: {snip[:40]}"
print("Test 3 PASS: AST sandbox blocks network imports correctly")

# --------------------------------------------------------------------------
# Test 4: Script Generator — basic compilation
# --------------------------------------------------------------------------
actions = [
    TransformationAction(
        step_id=1,
        module="imputation",
        action_type="impute_median",
        target_columns=["age"],
        parameters={"strategy": "median"},
        code_snippet="df['age'] = df['age'].fillna(df['age'].median())",
    ),
    TransformationAction(
        step_id=2,
        module="imputation",
        action_type="impute_mode",
        target_columns=["dept"],
        parameters={"strategy": "most_frequent"},
        code_snippet="df['dept'] = df['dept'].fillna(df['dept'].mode()[0])",
    ),
    TransformationAction(
        step_id=3,
        module="anomaly",
        action_type="ensemble_anomaly_detection",
        target_columns=["anomaly_flag", "anomaly_score_ensemble"],
        parameters={"contamination": 0.05},
        code_snippet=(
            "from sklearn.ensemble import IsolationForest\n"
            "from sklearn.preprocessing import RobustScaler\n"
            "X = df[['age']].fillna(0).to_numpy()\n"
            "X_scaled = RobustScaler().fit_transform(X)\n"
            "iso = IsolationForest(contamination=0.05, random_state=42)\n"
            "iso.fit(X_scaled)\n"
            "df['anomaly_flag'] = (iso.predict(X_scaled) == -1).astype(int)"
        ),
    ),
]

gen = PipelineScriptGenerator()
script_src = gen.generate(
    actions=actions,
    dataset_name="test_dataset",
    version_chain=["v0_raw", "v1_privacy", "v2_imputed", "v3_anomaly"],
    input_csv_path="data/test.csv",
    validate_snippets=True,
)
assert "import pandas as pd" in script_src
assert "import numpy as np" in script_src
assert "IsolationForest" in script_src
assert "impute median" in script_src.lower() or "Impute Median" in script_src or "impute_median" in script_src.lower()
assert "# ── DATA LOADING" in script_src
assert "# ── MODULE 2" in script_src or "imputation" in script_src.lower()
assert "# ── MODULE 3" in script_src or "anomaly" in script_src.lower()
print("Test 4 PASS: Script generator produces valid Python with correct sections")

# --------------------------------------------------------------------------
# Test 5: Script is valid Python (parseable)
# --------------------------------------------------------------------------
import ast
ast.parse(script_src)  # Will raise SyntaxError if invalid
print("Test 5 PASS: Generated pipeline.py is syntactically valid Python")

# --------------------------------------------------------------------------
# Test 6: Import deduplication
# --------------------------------------------------------------------------
assert script_src.count("import pandas as pd") == 1, "pandas should appear exactly once"
assert script_src.count("import numpy as np") == 1, "numpy should appear exactly once"
# IsolationForest import appears in snippet, should be deduplicated in header
print("Test 6 PASS: Import deduplication works correctly")

# --------------------------------------------------------------------------
# Test 7: Dangerous snippet is excluded (not silently passing)
# --------------------------------------------------------------------------
evil_action = TransformationAction(
    step_id=99,
    module="rogue",
    action_type="os_shell",
    target_columns=[],
    parameters={},
    code_snippet="import os\nos.system('whoami')",
)
try:
    gen.generate(actions=[evil_action], validate_snippets=True)
    raise AssertionError("Dangerous snippets must fail pipeline synthesis.")
except ASTSandboxError:
    pass
print("Test 7 PASS: Dangerous snippet fails pipeline synthesis closed")

# --------------------------------------------------------------------------
# Test 8: write() produces DeliverableArtifact with checksum
# --------------------------------------------------------------------------
import tempfile
with tempfile.TemporaryDirectory() as tmp_dir:
    artifact = export_pipeline_script(
        actions=actions,
        dataset_name="test_ds",
        output_dir=tmp_dir,
        validate_snippets=True,
    )
    assert artifact.filename == "pipeline.py"
    assert os.path.exists(artifact.filepath)
    assert artifact.size_bytes > 0
    assert len(artifact.sha256) == 64  # SHA-256 is 64 hex chars
    assert artifact.created_at != ""
    print(f"  Generated: {artifact.filename} ({artifact.size_bytes} bytes)")
    print(f"  SHA-256: {artifact.sha256[:16]}...")
print("Test 8 PASS: export_pipeline_script() produces valid DeliverableArtifact with SHA-256")

# --------------------------------------------------------------------------
# Test 9: Empty action list produces minimal valid script
# --------------------------------------------------------------------------
empty_script = gen.generate(actions=[], validate_snippets=False)
assert "import pandas as pd" in empty_script
assert "pd.read_csv" in empty_script
ast.parse(empty_script)
print("Test 9 PASS: Empty action list produces valid minimal script")

print()
print("=== ALL 9 TESTS PASSED === Module 5 Script Generator & AST Sandbox validated.")


# Only run scripts generated here from fixed, trusted actions and temporary files.
import json
import runpy
import struct
import pytest


@pytest.mark.parametrize(("ext", "out_ext"), [
    ("csv", "csv"), ("tsv", "tsv"), ("txt", "xlsx"), ("xlsx", "parquet"),
    ("parquet", "feather"), ("feather", "json"), ("json", "jsonl"), ("ndjson", "csv"),
])
def test_replay_runs_in_step_order_across_file_formats(tmp_path, ext, out_ext):
    source = tmp_path / f"O'Brien.{ext.upper()}"
    destination = tmp_path / f"result.{out_ext}"
    frame = pd.DataFrame({"value": [2, 5], "label": ["café", "two"]})
    options = {}
    if ext in ("csv", "tsv", "txt"):
        sep = {"csv": ";", "tsv": "\t", "txt": "|"}[ext]
        frame.to_csv(source, sep=sep, encoding="cp1252", index=False)
        options = {"encoding": "cp1252", "delimiter": sep}
    elif ext == "xlsx":
        with pd.ExcelWriter(source, engine="openpyxl") as writer:
            frame.iloc[:0].to_excel(writer, sheet_name="Cover", index=False)
            frame.to_excel(writer, sheet_name="Data", index=False)
        options = {"sheet_name": "Data"}
    elif ext == "feather":
        frame.to_feather(source)
    elif ext == "parquet":
        frame.to_parquet(source)
    else:
        rows = [{"reading": {"value": v}, "label": label} for v, label in frame.itertuples(index=False)]
        source.write_text(json.dumps({"records": rows}) if ext == "json" else "\n".join(map(json.dumps, rows)), encoding="utf-8")
    key = "reading.value" if ext in ("json", "ndjson") else "value"
    steps = [
        TransformationAction(3, "review", "finish", [], code_snippet="df['result'] = df['result'] + 1"),
        TransformationAction(1, "review", "start", [], code_snippet=f"df['result'] = df[{key!r}]"),
        TransformationAction(2, "scale", "double", [], code_snippet="df['result'] = df['result'] * 2"),
    ]
    script = export_pipeline_script(steps, input_csv_path=str(source), output_csv_path=str(destination),
                                    output_dir=tmp_path, **options)
    runpy.run_path(script.filepath)
    if out_ext in ("csv", "tsv"):
        result = pd.read_csv(destination, sep="," if out_ext == "csv" else "\t")
    elif out_ext in ("json", "jsonl"):
        result = pd.read_json(destination, lines=out_ext == "jsonl")
    else:
        result = {"xlsx": pd.read_excel, "parquet": pd.read_parquet, "feather": pd.read_feather}[out_ext](destination)
    assert result["result"].tolist() == [5, 11]
    assert result["label"].tolist() == ["café", "two"]


def test_replay_reads_real_binary_xls(tmp_path):
    def record(kind, payload):
        return struct.pack("<HH", kind, len(payload)) + payload

    # A minimal BIFF2 worksheet, not an XLSX file with its suffix changed.
    src = tmp_path / "legacy.xls"
    src.write_bytes(record(9, struct.pack("<HH", 2, 0x10))
                    + record(4, struct.pack("<HH3xB", 0, 0, 5) + b"value")
                    + record(3, struct.pack("<HH3xd", 1, 0, 7.0)) + record(10, b""))
    dest = tmp_path / "out.csv"
    script = export_pipeline_script([], input_csv_path=str(src), output_csv_path=str(dest), output_dir=tmp_path)
    runpy.run_path(script.filepath)
    assert pd.read_csv(dest).to_dict("list") == {"value": [7]}


@pytest.mark.parametrize(("input_path", "output_path"), [
    ("unknown.bin", "out.csv"), ("input.csv", "out.bin"),
    ("input.csv", "input.csv"), ("https://example.invalid/input.csv", "out.csv"),
])
def test_replay_refuses_unsupported_or_ambiguous_files(input_path, output_path):
    with pytest.raises(ValueError):
        PipelineScriptGenerator().generate([], input_csv_path=input_path, output_csv_path=output_path)
