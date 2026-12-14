"""AppTest verification for the 'Run Imputation' button in Tab 3."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

SCRIPT = """
import streamlit as st
from ui.tabs.tab_impute import render_impute_tab

render_impute_tab(
    st.session_state["source_df"],
    module_result=None,
    transform_result=None,
    bench_result={},
)
"""


def _make_df_with_missing() -> pd.DataFrame:
    """DataFrame with real NaN and string missing sentinels ("NA", "", "nan")."""
    return pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "age": [25.0, np.nan, 45.0, np.nan, 35.0],
        "city": ["NY", "NA", "LA", "SF", ""],
        "score": [1.0, 2.0, "nan", 4.0, 5.0],
    })


def test_run_imputation_eliminates_missing_values():
    source_df = _make_df_with_missing()

    app = AppTest.from_string(SCRIPT, default_timeout=60)
    app.session_state["source_df"] = source_df.copy(deep=True)
    app.session_state["dataset_versions"] = {
        "v0_raw": source_df.copy(deep=True),
        "v1_privacy": source_df.copy(deep=True),
    }
    app.session_state["active_version"] = "v1_privacy"
    app.run()
    assert not app.exception, [str(e) for e in (app.exception or [])]

    app.button(key="btn_run_impute").click().run()
    assert not app.exception, [str(e) for e in (app.exception or [])]
    assert not app.error, [str(e) for e in (app.error or [])]

    versions = app.session_state.get("dataset_versions", {})
    assert "v2_imputed" in versions, "v2_imputed was not committed to dataset_versions"

    imputed = versions["v2_imputed"]
    assert isinstance(imputed, pd.DataFrame)
    remaining_missing = int(imputed.isna().sum().sum())
    assert remaining_missing == 0, f"{remaining_missing} missing values remain after imputation"

    # Canonical active dataset keys all hold the imputed frame with 0 missing.
    for key in ("df", "working_df", "imputed_df"):
        frame = app.session_state.get(key)
        assert frame is not None, f"st.session_state[{key!r}] was not written"
        assert int(frame.isna().sum().sum()) == 0, f"{key} still has missing values"

    # Imputation report persisted in session state.
    report = app.session_state.get("imputation_report")
    assert report is not None, "imputation_report was not stored in session state"
    assert report["dataset_version"] == "v2_imputed"
    assert report["status"] == "success"
    assert report["n_missing_imputed"] > 0

    # Active version points to v2_imputed.
    assert app.session_state.get("active_version") == "v2_imputed"
