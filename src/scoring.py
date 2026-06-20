"""Dataset health scoring."""

from __future__ import annotations

import pandas as pd
import streamlit as st


@st.cache_data(show_spinner=False)
def calculate_health_score(df: pd.DataFrame, quality: dict) -> tuple[int, dict]:
    """Calculate a 0-100 dataset health score and detailed component scores."""
    avg_missing_pct = float(df.isna().mean().mean()) if not df.empty else 1.0
    completeness = max(0, min(20, round(20 * (1 - avg_missing_pct))))

    duplicate_ratio = quality.get("duplicates", 0) / max(len(df), 1)
    duplicates = 0 if duplicate_ratio >= 0.10 else round(20 * (1 - duplicate_ratio / 0.10))

    correlation = max(0, 20 - 3 * len(quality.get("high_correlation", [])))
    outliers = max(0, 20 - 2 * len(quality.get("outliers", {})))
    imbalance = max(0, 20 - 5 * len(quality.get("class_imbalance", {})))

    details = {
        "completeness": int(completeness),
        "duplicates": int(duplicates),
        "correlation": int(correlation),
        "outliers": int(outliers),
        "imbalance": int(imbalance),
    }
    overall = max(0, min(100, int(sum(details.values()))))
    details["grade"] = "A" if overall >= 85 else "B" if overall >= 70 else "C" if overall >= 55 else "D" if overall >= 40 else "F"
    return overall, details
