"""
AutoData-Hub Tab 3: Missing Value Imputation.

Displays imputation strategy controls, CV-RMSE benchmarking results,
per-column imputer recommendations, and post-imputation data preview.
"""

from __future__ import annotations
from html import escape
from typing import Optional

import pandas as pd
import streamlit as st

from core.schema_inference import ExecutionStatus, ModuleResult
from core.dataset_manager import DatasetManager
from modules.imputation.imputer import normalize_missing_tokens
from ui.theme import (
    COLORS,
    PLOTLY_LAYOUT,
    badge,
    kpi_row,
    render_plotly_artifact,
    section_header,
)
from ui.utils_ux import render_tab_guidance_header


_SAFE_FRAGMENT = getattr(st, "fragment", lambda f: f)


def _rerun_app() -> None:
    """Rerun the whole app so sibling tabs and the sidebar see committed state."""
    try:
        st.rerun(scope="app")
    except TypeError:  # Older Streamlit builds without scoped reruns.
        st.rerun()


def _resolve_imputation_source_version(state) -> str:
    """Return the canonical version Imputation should read from and commit from.

    Privacy output (``v1_privacy``) is the intended input, but the workspace
    may legitimately start from ``v0_raw`` when the firewall was skipped. The
    source must match what the tab renders and what downstream tabs consume.
    """
    versions = state.get("dataset_versions") or {}
    if isinstance(versions, dict) and versions.get("v1_privacy") is not None:
        return "v1_privacy"
    active = state.get("active_version")
    if isinstance(versions, dict) and active in versions and versions[active] is not None:
        return str(active)
    if isinstance(versions, dict):
        for version, frame in reversed(list(versions.items())):
            if isinstance(frame, pd.DataFrame):
                return str(version)
    return "v1_privacy"



def _dataset_fingerprint(df: pd.DataFrame) -> int:
    """Deterministic content fingerprint used as a cache key."""
    if df is None:
        return 0
    try:
        value_hash = int(pd.util.hash_pandas_object(df, index=True).sum())
    except (TypeError, ValueError):
        value_hash = hash(df.shape)
    return value_hash ^ hash(tuple(str(column) for column in df.columns))


@st.cache_data(max_entries=3, ttl=1800, show_spinner=False)
def _cached_impute(
    source_version: str,
    dataset_fingerprint: int,
    strategy: str,
    add_mnar: bool,
    drop_high: bool,
    column_strategies: tuple,
    step_id: int,
):
    """Cache the expensive imputation fit/transform for a source + config."""
    del dataset_fingerprint
    from modules.imputation.imputer import (
        ImputationStrategy,
        MissingValueImputer,
    )

    src_df = st.session_state["dataset_versions"][source_version]
    imputer = MissingValueImputer(
        default_strategy=ImputationStrategy(strategy),
        drop_high_missing=drop_high,
    )
    return imputer.impute(
        df=src_df,
        strategy=strategy,
        column_strategies=dict(column_strategies) if column_strategies else None,
        add_mnar_indicators=add_mnar,
        dataset_version=source_version,
                        start_step_id=step_id,
                    )


@st.cache_data(max_entries=4, ttl=1800, show_spinner=False)
def _cached_missingness_summary(dataset_fingerprint: int, source_version: str) -> pd.DataFrame:
    """Cache the 📋 Column Missingness Summary keyed by dataset fingerprint."""
    src_df = normalize_missing_tokens(st.session_state["dataset_versions"][source_version])
    null_info = src_df.isnull().sum()
    return pd.DataFrame({
        "Column": null_info.index,
        "Null Count": null_info.values,
        "Null %": (null_info / len(src_df) * 100).round(2),
        "Dtype": [str(src_df[c].dtype) for c in null_info.index],
    }).sort_values("Null %", ascending=False).reset_index(drop=True)


@st.cache_data(max_entries=4, ttl=1800, show_spinner=False)
def _cached_cv_benchmark(
    dataset_fingerprint: int,
    drop_threshold: float,
    source_version: str,
    strategy: str,
) -> dict:
    """
    Cache the auto_cv CV-RMSE evaluation keyed ONLY by (dataset_fingerprint, drop_threshold)
    (plus source_version/strategy) so toggling MNAR indicators or preview settings never
    re-runs the expensive MICE/KNN CV benchmark.
    """
    from modules.imputation.imputer import (
        ImputationStrategy,
        MissingValueImputer,
    )

    src_df = normalize_missing_tokens(
        st.session_state["dataset_versions"][source_version]
    )
    imputer = MissingValueImputer(
        default_strategy=ImputationStrategy(strategy),
        drop_high_missing=bool(drop_threshold),
    )
    cols = [c for c in src_df.columns if src_df[c].isna().sum() > 0]
    if not cols:
        return {"scores": {}, "recommendations": {}}
    return imputer.benchmark_dataset(src_df, target_cols=cols)


@_SAFE_FRAGMENT
def _render_strategy_panel() -> tuple[str, dict, bool, bool, bool]:
    """Renders imputation strategy controls (fragment-isolated from full app reruns)."""
    return _render_strategy_controls()


def _render_strategy_controls() -> tuple[str, dict, bool, bool, bool]:
    """Renders imputation strategy controls and returns selected config."""
    st.markdown(section_header("🧩 Imputation Strategy"), unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        strategy = st.selectbox(
            "Global Strategy",
            options=["auto_cv", "hybrid_auto", "knn", "mice_ridge", "mice_rf", "median", "mean", "most_frequent"],
            index=["auto_cv", "hybrid_auto", "knn", "mice_ridge", "mice_rf", "median", "mean", "most_frequent"].index(
                st.session_state.get("cfg_impute_strategy", "auto_cv")
                if st.session_state.get("cfg_impute_strategy", "auto_cv") in ["auto_cv", "hybrid_auto", "knn", "mice_ridge", "mice_rf", "median", "mean", "most_frequent"]
                else "auto_cv"
            ),
            key="impute_global_strategy",
            help=(
                "**What it does:** Chooses how missing (`NaN`/null) values are filled to create `v2_imputed`.\n\n"
                "**When to use:**\n"
                "- **auto_cv (Recommended):** Benchmarks strategies per column via cross-validation RMSE and picks the lowest-error method automatically.\n"
                "- **hybrid_auto:** Routes per column by distribution — skewed/heavy-tailed numeric columns to HistGradientBoosting iterative imputation, symmetric continuous columns to bounded MICE/KNN, and categorical/ordinal columns to a classifier imputer; then runs the KS distribution-fidelity gate.\n"
                "- **knn / mice_ridge:** Use when numeric columns are correlated so neighbors/regressors predict missing cells accurately.\n"
                "- **mice_rf:** Use for non-linear tabular relationships (slower on large tables).\n"
                "- **median / mean:** Use for ultra-fast baselines or skewed numeric distributions (`median` resists outliers).\n"
                "- **most_frequent:** Use for categorical/string columns.\n\n"
                "**When NOT to use:** Avoid `mean` on heavily skewed/outlier-rich columns, and avoid `mice_rf` on 100k+ row tables if speed matters."
            ),
        )
        st.session_state["cfg_impute_strategy"] = strategy

    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        run_impute = st.button(
            "🔧 Run Imputation",
            key="btn_run_impute",
            width="stretch",
            help="Fills missing values using the selected strategy and registers `v2_imputed`.",
        )

    with st.expander("Advanced Options", expanded=False):
        col_a, col_b = st.columns(2)
        with col_a:
            add_mnar = st.toggle(
                "Add MNAR indicator columns",
                value=st.session_state.get("cfg_mnar_indicators", True),
                key="impute_mnar_toggle",
                help=(
                    "**What it does:** Appends binary `{col}_is_missing` flags (`0`/`1`) for columns with ≥15% missingness.\n\n"
                    "**When to use:** When missingness itself carries signal (MNAR — e.g. blank income means unemployed) so ML models preserve that signal.\n\n"
                    "**When NOT to use:** When missingness is purely random sensor drop or downstream schemas require fixed column counts."
                ),
            )
            st.session_state["cfg_mnar_indicators"] = add_mnar
        with col_b:
            drop_high = st.toggle(
                "Drop columns ≥95% missing",
                value=st.session_state.get("cfg_drop_high_missing", False),
                key="impute_drop_toggle",
                help=(
                    "**What it does:** Removes columns where ≥95% of values are null before imputation.\n\n"
                    "**When to use:** Mostly empty columns whose imputation would just fabricate constant/noisy guesses.\n\n"
                    "**When NOT to use:** Sparse medical/event columns where the rare non-null 2% is critical."
                ),
            )
            st.session_state["cfg_drop_high_missing"] = drop_high

    # Per-column override (only visible when not auto_cv)
    col_strategies = {}
    if strategy != "auto_cv":
        st.markdown(section_header("Per-Column Overrides (Optional)"), unsafe_allow_html=True)
        # This will be populated when we have the dataframe

    return strategy, col_strategies, add_mnar, drop_high, run_impute


def _render_benchmark_results(bench_data: dict, df: pd.DataFrame) -> None:
    """Renders CV-RMSE benchmarking chart and recommendations."""
    st.markdown(section_header("📊 CV-RMSE Benchmark Results"), unsafe_allow_html=True)

    scores = bench_data.get("scores", {})
    recommendations = bench_data.get("recommendations", {})

    if not scores:
        st.info("Run imputation with **Auto CV** strategy to see cross-validation benchmarks.")
        return

    try:
        import plotly.graph_objects as go

        # Build comparison bar chart: per column, show RMSE for each strategy
        columns = list(scores.keys())
        if not columns:
            return

        strategies = ["mean", "median", "knn", "mice_ridge"]
        colors = {"mean": "#38BDF8", "median": "#818CF8", "knn": "#A78BFA", "mice_ridge": "#FB923C"}

        fig = go.Figure()

        for strat in strategies:
            vals = []
            for col in columns:
                val = scores.get(col, {}).get(strat, None)
                vals.append(val if val is not None else 0)
            fig.add_trace(go.Bar(
                name=strat.title(),
                x=columns,
                y=vals,
                marker_color=colors[strat],
                opacity=0.85,
                hovertemplate="Column: %{x}<br>Strategy: " + strat + "<br>RMSE: %{y:.4f}<extra></extra>",
            ))

        # Highlight recommended strategy per column
        for i, col in enumerate(columns):
            rec = recommendations.get(col, "")
            if rec and rec in strategies:
                idx = strategies.index(rec)
                fig.add_annotation(
                    x=col,
                    y=scores[col].get(rec, 0),
                    text="★",
                    showarrow=True,
                    arrowcolor=colors[rec],
                    arrowsize=1.5,
                    ax=0,
                    ay=-25,
                    font=dict(size=16, color=colors[rec]),
                )

        layout = dict(PLOTLY_LAYOUT)
        layout["title"] = "Cross-Validation RMSE by Strategy (★ = Recommended)"
        layout["xaxis"]["title"] = "Column"
        layout["yaxis"]["title"] = "RMSE (lower is better)"
        layout["barmode"] = "group"
        layout["height"] = max(350, len(columns) * 35)
        fig.update_layout(**layout)

        render_plotly_artifact(fig, key_prefix="imputation_benchmark")

    except Exception as exc:
        st.warning(f"Could not render benchmark chart: {exc}")

    # Recommendation table
    st.markdown(section_header("Per-Column Recommendations"), unsafe_allow_html=True)
    rec_rows = []
    for col in sorted(recommendations.keys()):
        rec = recommendations[col]
        col_scores = scores.get(col, {})
        best_rmse = col_scores.get(rec, "—")
        rec_rows.append({
            "Column": col,
            "Recommended": rec.upper(),
            "CV-RMSE": f"{best_rmse:.4f}" if isinstance(best_rmse, (int, float)) else "—",
            "Missing %": round(df[col].isna().sum() / len(df) * 100, 1),
        })

    if rec_rows:
        rec_df = pd.DataFrame(rec_rows)
        st.dataframe(rec_df, width="stretch", hide_index=True)


def _render_imputation_preview(
    original_df: pd.DataFrame,
    imputed_df: pd.DataFrame,
    transform_result,
) -> None:
    """Renders before/after preview of imputed columns."""
    st.markdown(section_header("👁️ Imputation Preview (Before → After)"), unsafe_allow_html=True)

    # Find columns that were actually imputed
    imputed_cols = [c for c in original_df.columns if original_df[c].isna().any() and c in imputed_df.columns]

    if not imputed_cols:
        st.success("No missing values to impute in the active dataset.")
        return

    # Show only columns that had missing values
    max_preview = 6
    preview_cols = imputed_cols[:max_preview]

    before_tab, after_tab, diff_tab = st.tabs(["🔴 Before", "🟢 After", "📋 Summary"])

    with before_tab:
        render_tab_guidance_header(
            title="Before Imputation",
            objective="Find missing cells to compare against the imputed values.",
            methodology=(
                "Inspect the first 20 source rows for up to six retained columns that had nulls. "
                "Use the row index and column name to locate the same cell in After."
            ),
            deliverable="A read-only baseline sample; a column can have missing values outside these rows.",
        )
        before_preview = original_df[preview_cols].head(500)
        st.dataframe(before_preview, width="stretch", hide_index=False)
        st.caption(
            f"Showing {len(before_preview):,} of {len(original_df):,} rows. "
            "Downloads export the full dataset."
        )

    with after_tab:
        render_tab_guidance_header(
            title="After Imputation",
            objective="Check whether the estimated replacements are plausible for each feature.",
            methodology=(
                "Compare the same rows and columns with Before. Look for implausible magnitudes "
                "or unexpected categories where a cell used to be null."
            ),
            deliverable="A sample of `v2_imputed` to inspect before anomaly detection; filled cells are estimates, not observations.",
        )
        after_preview = imputed_df[preview_cols].head(500)
        st.dataframe(after_preview, width="stretch", hide_index=False)
        st.caption(
            f"Showing {len(after_preview):,} of {len(imputed_df):,} rows. "
            "Downloads export the full dataset."
        )

    with diff_tab:
        render_tab_guidance_header(
            title="Imputation Summary",
            objective="Check how many missing values remain across the full dataset, not just the sample.",
            methodology=(
                "For each retained column that had nulls, compare Nulls Before with Nulls After. "
                "Filled is the difference; columns dropped during imputation are excluded."
            ),
            deliverable="Per-column fill counts and source types that identify features still needing attention.",
        )
        summary_rows = []
        for col in imputed_cols:
            orig_nulls = int(original_df[col].isna().sum())
            if orig_nulls > 0:
                new_nulls = int(imputed_df[col].isna().sum())
                summary_rows.append({
                    "Column": col,
                    "Dtype": str(original_df[col].dtype),
                    "Nulls Before": orig_nulls,
                    "Nulls After": new_nulls,
                    "Filled": orig_nulls - new_nulls,
                })

        if summary_rows:
            st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    # Show audit log
    if transform_result and transform_result.audit_log:
        with st.expander("📋 Imputation Audit Log", expanded=False):
            for entry in transform_result.audit_log:
                st.markdown(
                    f'<p style="font-size:0.75rem;font-family:monospace;'
                    f'color:{COLORS["text_muted"]};margin:0;">'
                    f'{escape(str(entry))}</p>',
                    unsafe_allow_html=True,
                )


def _render_distribution_fidelity_and_lineage(
    original_df: pd.DataFrame,
    transform_result,
    module_result,
    strategy_value: str,
) -> None:
    """Compact Distribution Fidelity & Lineage expander with manifest download."""
    fidelity: dict = {}
    if transform_result is not None and getattr(transform_result, "metadata", None):
        fidelity = transform_result.metadata.get("distribution_fidelity") or {}
    if not fidelity and module_result is not None:
        fidelity = (module_result.metrics or {}).get("distribution_fidelity") or {}

    imputed_df = getattr(transform_result, "transformed_df", None) if transform_result else None
    if not fidelity and imputed_df is not None:
        try:
            from modules.imputation.imputer import evaluate_distribution_fidelity

            fidelity = evaluate_distribution_fidelity(original_df, imputed_df)
        except Exception:
            fidelity = {}
    if not fidelity and imputed_df is None:
        return

    mean_ks = float(fidelity.get("mean_ks_stat", 0.0) or 0.0)
    max_ks = float(fidelity.get("max_ks_stat", 0.0) or 0.0)
    flagged = [str(column) for column in fidelity.get("flagged_columns", [])]

    with st.expander("Distribution Fidelity & Lineage", expanded=False):
        st.markdown(
            f"**Mean KS Drift:** {mean_ks:.4f} &nbsp;|&nbsp; **Max KS Drift:** {max_ks:.4f}",
            unsafe_allow_html=True,
        )
        if flagged:
            st.warning(
                "Flagged columns (KS > 0.15 or variance shrinkage > 25%): "
                + ", ".join(flagged)
            )
        else:
            st.success("No flagged columns — imputed distributions preserved (KS ≤ 0.15).")

        per_column = fidelity.get("columns") or fidelity.get("per_column") or {}
        if per_column:
            detail_rows = [
                {
                    "Column": column,
                    "KS Stat": round(float(detail.get("ks_stat", 0.0)), 4),
                    "Norm. Wasserstein": round(float(detail.get("normalized_wasserstein", 0.0)), 4),
                    "Variance Shrinkage": round(float(detail.get("variance_shrinkage", 0.0)), 4),
                    "Flagged": "⚠️" if detail.get("flagged") else "✓",
                }
                for column, detail in per_column.items()
            ]
            st.dataframe(pd.DataFrame(detail_rows), width="stretch", hide_index=True)

        try:
            from core.lineage import PipelineManifest

            snippet = (
                "from modules.imputation.imputer import impute_missing_values\n"
                f"result = impute_missing_values(df, strategy={str(strategy_value)!r})\n"
                "df_imputed = result.transformed_df"
            )
            manifest = PipelineManifest.for_dataframe(
                original_df,
                modality="tabular",
                parameters={
                    "strategy": str(strategy_value),
                    "module": "imputation",
                },
                quality_delta={
                    "mean_ks_stat": mean_ks,
                    "max_ks_stat": max_ks,
                    "mean_normalized_wasserstein": float(
                        fidelity.get("mean_normalized_wasserstein", 0.0) or 0.0
                    ),
                    "flagged_columns": flagged,
                },
                reproducible_snippet=snippet,
            )
            st.download_button(
                label="Download Lineage Manifest (.json)",
                data=manifest.to_json().encode("utf-8"),
                file_name="pipeline_manifest.json",
                mime="application/json",
                key="download_lineage_manifest",
                width="stretch",
            )
        except Exception as exc:
            st.warning(f"Lineage manifest unavailable: {exc}")


def _commit_imputed_dataset(
    tr,
    source_version: str,
    strategy: str,
    session_state=None,
) -> ModuleResult:
    """Atomically publish the imputed frame as the canonical ``v2_imputed`` state.

    Writes the same ``dataset_versions`` entry that Anomaly, Audit, Export, and
    the sidebar read, invalidates derived module/transform results, and clears
    stale export caches. Returns the committed ``ModuleResult``.
    """
    state = st.session_state if session_state is None else session_state
    versions = state.setdefault("dataset_versions", {})
    src_df = versions.get(source_version)
    if src_df is None:
        raise KeyError(f"Imputation source version {source_version!r} is unavailable.")

    transformed_df = tr.transformed_df
    normalized_source = normalize_missing_tokens(src_df)
    common_columns = [
        column for column in normalized_source.columns if column in transformed_df.columns
    ]
    n_imputed = sum(
        int(
            (
                normalized_source[column].isna()
                & transformed_df[column].notna()
            ).sum()
        )
        for column in common_columns
    )
    duplicate_metadata = tr.metadata or {}
    new_duplicates = int(duplicate_metadata.get("new_duplicates", 0))

    imputation_result = ModuleResult(
        status=ExecutionStatus.SUCCESS,
        module_name="imputation",
        dataset_version="v2_imputed",
        metrics={
            "n_missing_imputed": n_imputed,
            "n_dropped_high_missing": sum(
                len(action.target_columns)
                for action in tr.applied_actions
                if action.action_type == "drop_high_missing"
            ),
            "n_mnar_indicators_added": sum(
                action.action_type == "mnar_indicator"
                for action in tr.applied_actions
            ),
            "strategy_used": strategy,
            "benchmark_scores": duplicate_metadata.get("benchmark_scores", {}),
            "distribution_fidelity": duplicate_metadata.get(
                "distribution_fidelity", {}
            ),
            "hybrid_routing": duplicate_metadata.get("hybrid_routing", {}),
            "pre_imputation_duplicate_count": int(
                duplicate_metadata.get("pre_imputation_duplicate_count", 0)
            ),
            "post_imputation_duplicate_count": int(
                duplicate_metadata.get("post_imputation_duplicate_count", 0)
            ),
            "new_duplicates": new_duplicates,
        },
        issues=(
            [f"Imputation introduced {new_duplicates} new exact duplicate rows."]
            if new_duplicates > 0
            else []
        ),
        artifacts={},
    )

    # Canonical version ledger read by every downstream tab and the sidebar.
    versions.pop("v2_imputed", None)
    versions.pop("v3_anomaly", None)
    versions["v2_imputed"] = transformed_df.copy(deep=True)

    # Mirror the committed frame to all canonical active dataset keys so the
    # sidebar, preview table, and downstream tabs (Anomaly, Privacy, Export)
    # all read the same imputed frame immediately.
    state["df"] = transformed_df.copy(deep=True)
    state["working_df"] = transformed_df.copy(deep=True)
    state["imputed_df"] = transformed_df.copy(deep=True)

    # Register v2_imputed in the DatasetManager tier-1 ledger used by
    # sidebar/export/anomaly/privacy flows.
    try:
        _dm = DatasetManager()
        if _dm.has_version("v2_imputed"):
            _dm.delete_version("v2_imputed")
        _dm.register_version("v2_imputed", transformed_df.copy(deep=True), set_active=True)
    except Exception:
        pass

    # Persist an imputation report/manifest for downstream consumers.
    state["imputation_report"] = {
        "module": "imputation",
        "dataset_version": "v2_imputed",
        "status": "success",
        "n_missing_imputed": n_imputed,
        "n_dropped_high_missing": sum(
            len(action.target_columns)
            for action in tr.applied_actions
            if action.action_type == "drop_high_missing"
        ),
        "n_mnar_indicators_added": sum(
            action.action_type == "mnar_indicator"
            for action in tr.applied_actions
        ),
        "strategy_used": strategy,
        "source_version": source_version,
        "metrics": imputation_result.metrics,
        "audit_log": list(tr.audit_log),
    }

    downstream_modules = {"imputation", "anomaly"}
    module_results = state.setdefault("module_results", {})
    transform_results = state.setdefault("transform_results", {})
    for module_name in downstream_modules:
        module_results.pop(module_name, None)
        transform_results.pop(module_name, None)
    health_result = module_results.get("health_audit")
    if (
        health_result is not None
        and health_result.dataset_version in {"v2_imputed", "v3_anomaly"}
    ):
        module_results.pop("health_audit", None)
    module_results["imputation"] = imputation_result
    transform_results["imputation"] = tr

    retained_actions = [
        action
        for action in state.get("action_ledger", [])
        if getattr(action, "module", None) not in downstream_modules
    ]
    state["active_version"] = "v2_imputed"
    state["_pending_active_version"] = "v2_imputed"
    state["action_ledger"] = retained_actions + tr.applied_actions
    state["audit_logs"] = [
        entry
        for entry in state.get("audit_logs", [])
        if not any(
            tag in str(entry).upper() for tag in ("[IMPUTATION]", "[ANOMALY]")
        )
    ] + tr.audit_log
    state["imputation_flash_message"] = (
        f"Imputation complete: {n_imputed} values filled. "
        "Anomaly, Audit, Export, and the sidebar now use v2_imputed."
    )
    for cache_key in (
        "pdf_bytes_cache",
        "pdf_filename_cache",
        "pipeline_bytes_cache",
        "pipeline_fingerprint_cache",
        "_anomaly_winsor_preflight",
    ):
        state.pop(cache_key, None)
    return imputation_result


def render_impute_tab(
    df: pd.DataFrame,
    module_result=None,
    transform_result=None,
    bench_result=None,
) -> None:
    """
    Renders the Missing Value Imputation tab (Tab 3).

    Parameters
    ----------
    df : pd.DataFrame
        The active dataset (v1_privacy or later).
    module_result : ModuleResult | None
        ModuleResult from modules.imputation if pipeline ran.
    transform_result : TransformResult | None
        TransformResult containing the imputed DataFrame (v2_imputed).
    bench_result : dict | None
        Benchmark results from MissingValueImputer.benchmark_dataset().
    """
    render_tab_guidance_header(
        title="Missing Value Imputation",
        objective="Estimate missing values in the privacy-filtered dataset while keeping track of where data was absent.",
        methodology=(
            "Auto CV masks known numeric values to compare mean, median, KNN, and MICE Ridge by RMSE. "
            "Categorical gaps use a classifier or a fallback. Optional indicators mark missing cells "
            "in columns with at least 15% missingness."
        ),
        deliverable=(
            "A new `v2_imputed` dataset with before/after counts. When benchmarks are available, "
            "compare per-column errors before accepting the estimates."
        ),
    )
    if df is None or df.empty:
        st.info("Upload a dataset and run the Privacy Firewall first, then run Imputation.")
        return

    # Normalize string sentinels ("NA", "", "None", "?") before counting so the
    # zero-missingness guard can never hide real missing cells.
    df = normalize_missing_tokens(df)

    # Zero-missingness fast path: skip CV benchmarking entirely (<5 ms banner).
    total_missing = int(df.isna().sum().sum())
    if total_missing == 0:
        st.success("No missing values detected — dataset is 100% complete")
        return

    flash_message = st.session_state.pop("imputation_flash_message", None)
    if flash_message:
        st.success(flash_message)

    existing_new_duplicates = int(
        (module_result.metrics if module_result else {}).get("new_duplicates", 0)
    )
    if existing_new_duplicates > 0:
        st.warning(
            f"Post-imputation audit found {existing_new_duplicates} newly duplicated rows."
        )

    # Render controls and get user config (fragment-isolated so widget changes
    # do not re-run app.py / ui/sidebar.py).
    strategy, col_strategies, add_mnar, drop_high, run_impute = _render_strategy_panel()

    # Show metrics from previous run if available
    metrics = module_result.metrics if module_result else {}
    n_imputed = int(metrics.get("n_missing_imputed", 0))
    n_dropped = int(metrics.get("n_dropped_high_missing", 0))
    n_mnar = int(metrics.get("n_mnar_indicators_added", 0))

    st.markdown(
        kpi_row([
            {"label": "Values Imputed", "value": f"{n_imputed:,}", "color": COLORS["success"] if n_imputed > 0 else ""},
            {"label": "Columns Dropped", "value": str(n_dropped)},
            {"label": "MNAR Indicators", "value": str(n_mnar)},
            {"label": "Strategy Used", "value": metrics.get("strategy_used", strategy).upper()},
        ]),
        unsafe_allow_html=True,
    )

    # Run imputation on button click (event-gated)
    if run_impute:
        source_version = _resolve_imputation_source_version(st.session_state)
        src_df = st.session_state["dataset_versions"].get(source_version)
        if src_df is None:
            st.error("Upload a dataset before running imputation.")
        else:
            with st.spinner("Evaluating CV-RMSE across MICE, KNN, and Simple Imputers..."):
                try:
                    retained_actions = [
                        action
                        for action in st.session_state.get("action_ledger", [])
                        if getattr(action, "module", None) not in {"imputation", "anomaly"}
                    ]
                    step_id = max(
                        (getattr(action, "step_id", 0) for action in retained_actions),
                        default=0,
                    ) + 1

                    tr = _cached_impute(
                        source_version,
                        _dataset_fingerprint(src_df),
                        strategy,
                        add_mnar,
                        drop_high,
                        tuple(sorted(col_strategies.items())) if col_strategies else (),
                        step_id,
                    )

                    if tr.status == ExecutionStatus.SUCCESS and tr.transformed_df is not None:
                        _commit_imputed_dataset(
                            tr,
                            source_version,
                            strategy,
                            st.session_state,
                        )
                        # Refresh sibling tabs and the sidebar so the committed
                        # missing-value and shape metrics are visible immediately.
                        _rerun_app()
                    else:
                        st.error(tr.error_message or "Imputation returned no output.")

                except Exception as exc:
                    st.error(f"Imputation failed: {exc}")

    # Render benchmark results if available
    if bench_result or (module_result and hasattr(module_result, "metrics") and "benchmark_scores" in module_result.metrics):
        bench = bench_result or module_result.metrics.get("benchmark_scores", {})
        if bench:
            _render_benchmark_results(bench, df)

    # Render preview if transform result available
    if transform_result and transform_result.transformed_df is not None:
        _render_imputation_preview(df, transform_result.transformed_df, transform_result)
    elif "v2_imputed" in st.session_state.get("dataset_versions", {}):
        # Also show preview if v2_imputed exists in session but we're viewing a different version
        pass

    _render_distribution_fidelity_and_lineage(
        df,
        transform_result,
        module_result,
        str(metrics.get("strategy_used", strategy)),
    )

    # Show column-level missingness summary (cached by dataset fingerprint)
    st.markdown(section_header("📋 Column Missingness Summary"), unsafe_allow_html=True)
    source_version = _resolve_imputation_source_version(st.session_state)
    missing_df = _cached_missingness_summary(_dataset_fingerprint(df), source_version)

    missing_preview = missing_df.head(500)
    st.dataframe(missing_preview, width="stretch", hide_index=True)
    st.caption(
        f"Showing {len(missing_preview):,} of {len(missing_df):,} columns. "
        "Downloads export the full dataset."
    )
