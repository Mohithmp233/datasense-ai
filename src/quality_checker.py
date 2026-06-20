"""Rule-based data quality checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


@st.cache_data(show_spinner=False)
def run_quality_checks(
    df: pd.DataFrame,
    corr_threshold: float = 0.85,
    iqr_multiplier: float = 1.5,
    high_missing_threshold: float = 30.0,
) -> dict:
    """Run missing, duplicate, outlier, correlation, imbalance, and dtype checks."""
    row_count = max(len(df), 1)
    missing = (df.isna().mean() * 100)
    missing = missing[missing > 0].sort_values(ascending=False)
    high_missing = missing[missing > high_missing_threshold].index.tolist()

    outliers = {}
    for col in df.select_dtypes(include=np.number).columns:
        s = df[col].dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0 or pd.isna(iqr):
            continue
        lower, upper = q1 - iqr_multiplier * iqr, q3 + iqr_multiplier * iqr
        count = int(((s < lower) | (s > upper)).sum())
        if count:
            outliers[col] = {"count": count, "pct": round(float(count / row_count * 100), 2)}

    high_correlation = []
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.shape[1] >= 2:
        corr = numeric_df.corr(numeric_only=True)
        for i, col_a in enumerate(corr.columns):
            for col_b in corr.columns[i + 1 :]:
                value = corr.loc[col_a, col_b]
                if pd.notna(value) and abs(value) > corr_threshold:
                    high_correlation.append((col_a, col_b, round(float(value), 4)))

    class_imbalance = {}
    categorical_cols = [
        c for c in df.columns
        if df[c].dtype == "object" or pd.api.types.is_categorical_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c])
    ]
    for col in categorical_cols:
        unique = df[col].nunique(dropna=True)
        if 1 < unique < 10:
            counts = df[col].dropna().astype(str).value_counts(normalize=True)
            if not counts.empty and counts.iloc[0] * 100 > 70:
                class_imbalance[col] = {
                    "majority_class": str(counts.index[0]),
                    "majority_pct": round(float(counts.iloc[0] * 100), 2),
                    "minority_class": str(counts.index[-1]),
                    "minority_pct": round(float(counts.iloc[-1] * 100), 2),
                }

    constant_columns = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]
    high_cardinality = [
        col for col in df.columns
        if len(df) > 0 and df[col].nunique(dropna=True) / len(df) > 0.9
    ]
    skewed_columns = [
        col for col in numeric_df.columns
        if numeric_df[col].dropna().shape[0] >= 3 and abs(float(numeric_df[col].skew())) > 2
    ]

    data_type_issues = []
    for col in df.select_dtypes(include=["object"]).columns:
        non_null = df[col].dropna().astype(str).str.replace(",", "", regex=False).str.strip()
        if len(non_null) and pd.to_numeric(non_null, errors="coerce").notna().mean() > 0.8:
            data_type_issues.append(col)

    return {
        "missing": missing,
        "high_missing": high_missing,
        "duplicates": int(df.duplicated().sum()),
        "outliers": outliers,
        "high_correlation": high_correlation,
        "class_imbalance": class_imbalance,
        "constant_columns": constant_columns,
        "high_cardinality": high_cardinality,
        "skewed_columns": skewed_columns,
        "data_type_issues": data_type_issues,
    }
