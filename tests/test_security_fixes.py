"""
Security Fixes Verification Tests
"""
import os
import tempfile
from pathlib import Path

import pytest

from core.dataset_manager import DatasetManager
from utils.ast_sandbox import validate_code, ASTSandboxError


def test_path_traversal_prevention():
    """Verify that save_scratch_file('../../etc/passwd', ...) raises ValueError."""
    dm = DatasetManager()
    with pytest.raises(ValueError):
        dm.save_scratch_file("../../etc/passwd", "test")


def test_ast_unapproved_import_rejection():
    """Verify that dynamic imports of unapproved modules trigger AST security violations."""
    with pytest.raises(ASTSandboxError):
        validate_code("import os")

    with pytest.raises(ASTSandboxError):
        validate_code("import subprocess")

    with pytest.raises(ASTSandboxError):
        validate_code("import sys")


def test_ast_sandbox_strictly_blocks_unknown_imports_and_escapes():
    for payload in (
        "import json",
        "from pathlib import Path",
        "from . import helper",
        "eval('1+1')",
        "exec('x=1')",
        "__import__('os').system('echo hi')",
        "x = ().__class__.__base__.__subclasses__()",
        "def f(): pass\ng = f.__globals__",
        "o = object().__mro__",
    ):
        with pytest.raises(ASTSandboxError):
            validate_code(payload, raise_on_first=True)
        assert validate_code(payload, raise_on_first=False)


def test_pii_surrogate_id_safeguard_and_privacy_before_ml():
    import pandas as pd
    from modules.privacy.detector import PIIDetector
    from modules.privacy.masker import PIIMasker

    df = pd.DataFrame({
        "customer_id": [100000001, 100000002, 100000003, 100000004],
        "transaction_code": ["9876543210", "9876543211", "9876543212", "9876543213"],
        "first_name": [101, 102, 103, 104],
        "email": ["alice@example.com", "bob@example.com", "carol@example.com", "dave@example.com"],
    })
    detections = PIIDetector().detect(df)
    assert "customer_id" not in detections
    assert "transaction_code" not in detections
    assert "first_name" not in detections
    assert "email" in detections

    masked = PIIMasker(session_salt="unit-salt").mask_dataframe(df, detections=detections)
    assert masked.transformed_df["customer_id"].tolist() == df["customer_id"].tolist()
    assert masked.transformed_df["email"].tolist() != df["email"].tolist()
    assert not any("@example.com" in str(v) for v in masked.transformed_df["email"])
