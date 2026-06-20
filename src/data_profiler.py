"""Dataset profiling utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


def _column_type(series: pd.Series) -> str:
    """Infer a friendly dtype category for a pandas Series."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_object_dtype(series):
        non_null = series.dropna()
        if non_null.empty:
            return "text"
        unique_ratio = non_null.nunique(dropna=True) / max(len(non_null), 1)
        avg_len = non_null.astype(str).str.len().mean()
        return "text" if avg_len > 40 or unique_ratio > 0.5 else "categorical"
    return "categorical"


@st.cache_data(show_spinner=False)
def profile_dataset(df: pd.DataFrame) -> dict:
    """Return shape, dtypes, missingness, statistics, cardinality, and samples."""
    column_types = {col: _column_type(df[col]) for col in df.columns}
    missing_values = {
        col: {"count": int(count), "pct": round(float(count / max(len(df), 1) * 100), 2)}
        for col, count in df.isna().sum().items()
        if count > 0
    }

    numeric_stats = {}
    for col in df.select_dtypes(include=np.number).columns:
        s = df[col].dropna()
        numeric_stats[col] = {
            "mean": None if s.empty else round(float(s.mean()), 4),
            "median": None if s.empty else round(float(s.median()), 4),
            "std": None if s.empty else round(float(s.std()), 4) if len(s) > 1 else 0.0,
            "min": None if s.empty else round(float(s.min()), 4),
            "max": None if s.empty else round(float(s.max()), 4),
            "skewness": None if len(s) < 3 else round(float(s.skew()), 4),
            "kurtosis": None if len(s) < 4 else round(float(s.kurtosis()), 4),
        }

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_types": column_types,
        "missing_values": missing_values,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_mb": round(float(df.memory_usage(deep=True).sum() / (1024**2)), 2),
        "numeric_stats": numeric_stats,
        "cardinality": {col: int(df[col].nunique(dropna=True)) for col in df.columns},
        "sample_values": {col: [str(v) for v in df[col].dropna().head(3).tolist()] for col in df.columns},
    }
