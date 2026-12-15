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


def _make_mixed_type_df_with_missing() -> pd.DataFrame:
    """DataFrame with mixed object + float64 columns matching the target dataset shape:
    society (object), balcony (float64), bath (float64), size (object), location (object), price (float64).
    Includes real NaN and string missing sentinels ("NA", "", "nan", "?")."""
    return pd.DataFrame({
        "society": ["Society A", "NA", "Society C", "", "Society E", "Society F", "Society G", "Society H"],
        "balcony": [1.0, np.nan, 2.0, 1.0, np.nan, 3.0, 2.0, 1.0],
        "bath": [2.0, 2.0, np.nan, 3.0, 2.0, np.nan, 1.0, 2.0],
        "size": ["1200 sqft", "1500 sqft", "NA", "1800 sqft", "2000 sqft", "?", "1600 sqft", "nan"],
        "location": ["Downtown", "Suburbs", "Downtown", "NA", "Uptown", "Midtown", "", "Downtown"],
        "price": [500000.0, 750000.0, np.nan, 1200000.0, 950000.0, 800000.0, np.nan, 600000.0],
    })


def test_run_imputation_eliminates_missing_values():
    source_df = _make_mixed_type_df_with_missing()

    app = AppTest.from_string(SCRIPT, default_timeout=120)
    app.session_state["source_df"] = source_df.copy(deep=True)
    app.session_state["dataset_versions"] = {
        "v0_raw": source_df.copy(deep=True),
        "v1_privacy": source_df.copy(deep=True),
    }
    app.session_state["active_version"] = "v1_privacy"
    app.run()
    assert not app.exception, [str(e) for e in (app.exception or [])]

    # Select hybrid_auto strategy
    app.selectbox(key="impute_global_strategy").select("hybrid_auto").run()
    assert not app.exception, [str(e) for e in (app.exception or [])]

    # Click Run Imputation button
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

    # KPI cards should show VALUES IMPUTED > 0 and STRATEGY USED: HYBRID_AUTO
    # Check via the imputation report metrics
    assert report["metrics"]["strategy_used"].upper() == "HYBRID_AUTO"
    assert report["metrics"]["n_missing_imputed"] > 0


def test_run_imputation_auto_cv_strategy():
    """Test that auto_cv strategy also works with mixed-type data."""
    source_df = _make_mixed_type_df_with_missing()

    app = AppTest.from_string(SCRIPT, default_timeout=120)
    app.session_state["source_df"] = source_df.copy(deep=True)
    app.session_state["dataset_versions"] = {
        "v0_raw": source_df.copy(deep=True),
        "v1_privacy": source_df.copy(deep=True),
    }
    app.session_state["active_version"] = "v1_privacy"
    app.run()
    assert not app.exception, [str(e) for e in (app.exception or [])]

    # Select auto_cv strategy (default)
    app.selectbox(key="impute_global_strategy").select("auto_cv").run()
    assert not app.exception, [str(e) for e in (app.exception or [])]

    # Click Run Imputation button
    app.button(key="btn_run_impute").click().run()
    assert not app.exception, [str(e) for e in (app.exception or [])]
    assert not app.error, [str(e) for e in (app.error or [])]

    versions = app.session_state.get("dataset_versions", {})
    assert "v2_imputed" in versions, "v2_imputed was not committed to dataset_versions"

    imputed = versions["v2_imputed"]
    remaining_missing = int(imputed.isna().sum().sum())
    assert remaining_missing == 0, f"{remaining_missing} missing values remain after imputation"

    report = app.session_state.get("imputation_report")
    assert report is not None, "imputation_report was not stored in session state"
    assert report["metrics"]["strategy_used"].upper() == "AUTO_CV"
    assert report["metrics"]["n_missing_imputed"] > 0


def test_dataset_manager_active_version_switches():
    """Verify DatasetManager properly registers and activates v2_imputed."""
    source_df = _make_mixed_type_df_with_missing()

    app = AppTest.from_string(SCRIPT, default_timeout=120)
    app.session_state["source_df"] = source_df.copy(deep=True)
    app.session_state["dataset_versions"] = {
        "v0_raw": source_df.copy(deep=True),
        "v1_privacy": source_df.copy(deep=True),
    }
    app.session_state["active_version"] = "v1_privacy"
    app.run()
    assert not app.exception, [str(e) for e in (app.exception or [])]

    app.selectbox(key="impute_global_strategy").select("hybrid_auto").run()
    app.button(key="btn_run_impute").click().run()
    assert not app.exception, [str(e) for e in (app.exception or [])]
    assert not app.error, [str(e) for e in (app.error or [])]

    # Check DatasetManager has v2_imputed as active
    from core.dataset_manager import DatasetManager
    dm = DatasetManager()
    # The session state should have the version registered
    versions = app.session_state.get("dataset_versions", {})
    assert "v2_imputed" in versions
    assert app.session_state.get("active_version") == "v2_imputed"
    assert versions["v2_imputed"].isna().sum().sum() == 0
