from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import math
import pandas as pd
import numpy as np
from scipy import stats

from core.ingestion_engine import (
    detect_delimiter,
    detect_encoding,
    ingest_dataset,
)
from modules.health_audit.auditor import DataHealthAuditor
from backend.engines.tabular.encoder import is_identifier_or_name_column

_TABULAR_EXTENSIONS = {".csv", ".tsv", ".txt", ".xlsx", ".xls", ".parquet", ".feather", ".json", ".jsonl"}


def detect_delimiter_and_encoding(file_path: Path) -> Tuple[str, str]:
    """Delegate delimiter and encoding detection to ``core.ingestion_engine``."""
    resolved = Path(file_path)
    encoding = detect_encoding(resolved)
    delimiter = detect_delimiter(resolved, encoding=encoding)
    return delimiter, encoding


def load_tabular_file(file_path: Path, sheet_name: Optional[str] = None) -> pd.DataFrame:
    """Delegate file loading (CSV, TSV, XLS, XLSX, Parquet, JSON) to ``core.ingestion_engine``."""
    resolved = Path(file_path)
    ext = resolved.suffix.lower()
    if ext not in _TABULAR_EXTENSIONS:
        raise ValueError(f"Unsupported tabular extension: {ext}")
    return ingest_dataset(
        resolved,
        sheet_name=sheet_name if sheet_name is not None else 0,
        sanitize=False,
        parse_dates=False,
    )

class TabularProfiler:
    @staticmethod
    def profile(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Computes missing value ratios, unique values, memory footprint, skewness,
        kurtosis, outlier counts, and correlation matrix.
        """
        total_rows, total_cols = df.shape
        memory_bytes = int(df.memory_usage(deep=True).sum())
        duplicate_rows = int(df.duplicated().sum())

        columns_profile: Dict[str, Dict[str, Any]] = {}
        numeric_cols: List[str] = []

        for col in df.columns:
            series = df[col]
            null_count = int(series.isna().sum())
            null_percent = float((null_count / total_rows) * 100.0) if total_rows > 0 else 0.0
            unique_count = int(series.nunique(dropna=True))
            dtype_str = str(series.dtype)

            is_ident = is_identifier_or_name_column(str(col), series)
            col_meta: Dict[str, Any] = {
                "name": str(col),
                "dtype": dtype_str,
                "null_count": null_count,
                "null_percent": round(null_percent, 2),
                "unique_count": unique_count,
                "is_numeric": pd.api.types.is_numeric_dtype(series),
                "is_identifier_or_name": is_ident,
                "sample_values": [None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)
                                  for v in series.dropna().head(5).tolist()]
            }

            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                numeric_cols.append(col)
                valid_num = series.dropna()
                if len(valid_num) > 0:
                    q25 = float(valid_num.quantile(0.25))
                    q75 = float(valid_num.quantile(0.75))
                    iqr = q75 - q25
                    lower_bound = q25 - 1.5 * iqr
                    upper_bound = q75 + 1.5 * iqr
                    iqr_outliers = int(((valid_num < lower_bound) | (valid_num > upper_bound)).sum())

                    mean_val = float(valid_num.mean())
                    std_val = float(valid_num.std()) if len(valid_num) > 1 else 0.0
                    if std_val > 0:
                        z_scores = np.abs((valid_num - mean_val) / std_val)
                        zscore_outliers = int((z_scores > 3.0).sum())
                    else:
                        zscore_outliers = 0

                    skew_val = float(stats.skew(valid_num, nan_policy="omit")) if len(valid_num) > 2 else 0.0
                    kurt_val = float(stats.kurtosis(valid_num, nan_policy="omit")) if len(valid_num) > 3 else 0.0

                    col_meta.update({
                        "min": float(valid_num.min()),
                        "max": float(valid_num.max()),
                        "mean": round(mean_val, 4),
                        "median": round(float(valid_num.median()), 4),
                        "std": round(std_val, 4),
                        "q25": round(q25, 4),
                        "q75": round(q75, 4),
                        "iqr": round(iqr, 4),
                        "iqr_outliers": iqr_outliers,
                        "zscore_outliers": zscore_outliers,
                        "skewness": round(skew_val if not math.isnan(skew_val) else 0.0, 4),
                        "kurtosis": round(kurt_val if not math.isnan(kurt_val) else 0.0, 4),
                    })

            columns_profile[str(col)] = col_meta

        # Correlation matrix for numerical features
        corr_matrix: Dict[str, Dict[str, float]] = {}
        if len(numeric_cols) > 1:
            corr_df = df[numeric_cols].corr(method="pearson").round(4)
            for c1 in numeric_cols:
                corr_matrix[str(c1)] = {}
                for c2 in numeric_cols:
                    val = corr_df.loc[c1, c2]
                    corr_matrix[str(c1)][str(c2)] = None if pd.isna(val) else float(val)

        categorical_cols = [
            str(c) for c in df.select_dtypes(include=["object", "string", "category"]).columns
        ]
        identifier_cols = [
            str(c) for c in df.columns if is_identifier_or_name_column(str(c), df[c])
        ]

        audit_res = DataHealthAuditor().audit(df)
        return {
            "total_rows": total_rows,
            "total_cols": total_cols,
            "memory_bytes": memory_bytes,
            "memory_mb": round(memory_bytes / (1024 * 1024), 2),
            "duplicate_rows": duplicate_rows,
            "columns": columns_profile,
            "correlation_matrix": corr_matrix,
            "numeric_columns": [str(c) for c in numeric_cols],
            "categorical_columns": categorical_cols,
            "identifier_columns": identifier_cols,
            "health_audit_score": audit_res.metrics.get("quality_score"),
        }
