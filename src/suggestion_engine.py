"""Rule-based recommendation engine for dataset cleanup and modeling prep."""

from __future__ import annotations

import pandas as pd


def _add(suggestions: list, category: str, severity: str, message: str, action: str) -> None:
    """Append a normalized suggestion dictionary."""
    suggestions.append({"category": category, "severity": severity, "message": message, "action": action})


def generate_suggestions(df: pd.DataFrame, quality: dict, target_column: str | None) -> list[dict]:
    """Generate rule-based preprocessing recommendations from quality findings."""
    suggestions: list[dict] = []

    for col, pct in quality.get("missing", {}).items():
        pct_float = float(pct)
        if pct_float > 50:
            _add(suggestions, "Missing Values", "high", f"{col} has {pct_float:.1f}% missing values. Consider removing it unless it is business-critical.", "Drop column")
        elif pct_float >= 5:
            strategy = "median" if pd.api.types.is_numeric_dtype(df[col]) else "mode"
            _add(suggestions, "Missing Values", "medium", f"{col} has {pct_float:.1f}% missing values. Impute with {strategy} or use a model-aware imputer.", "Impute values")

    if quality.get("duplicates", 0) > 0:
        _add(suggestions, "Duplicates", "medium", f"Found {quality['duplicates']} duplicate rows that can bias analysis and training.", "df.drop_duplicates()")

    if quality.get("outliers"):
        cols = ", ".join(quality["outliers"].keys())
        _add(suggestions, "Outliers", "medium", f"Outliers detected in {cols}. Validate whether they are errors or meaningful extremes.", "Clip or transform")

    if quality.get("high_correlation"):
        pairs = ", ".join([f"{a}/{b}" for a, b, _ in quality["high_correlation"][:5]])
        _add(suggestions, "Features", "medium", f"Highly correlated feature pairs found: {pairs}. Drop one feature from each redundant pair.", "Remove redundancy")

    if quality.get("class_imbalance"):
        _add(suggestions, "Imbalance", "high", "One or more categorical columns are dominated by a majority class. Use stratified splits and imbalance-aware modeling.", "Apply SMOTE")

    if quality.get("constant_columns"):
        _add(suggestions, "Features", "high", f"Constant columns add no predictive signal: {', '.join(quality['constant_columns'])}.", "Drop constants")

    text_high_cardinality = [c for c in quality.get("high_cardinality", []) if not pd.api.types.is_numeric_dtype(df[c])]
    if text_high_cardinality:
        _add(suggestions, "Encoding", "low", f"High-cardinality text columns may behave like IDs: {', '.join(text_high_cardinality)}.", "Target encode/drop")

    if quality.get("skewed_columns"):
        _add(suggestions, "Scaling", "low", f"Highly skewed numeric columns found: {', '.join(quality['skewed_columns'])}.", "Log1p transform")

    if quality.get("data_type_issues"):
        _add(suggestions, "Data Types", "medium", f"Columns look numeric but are stored as text: {', '.join(quality['data_type_issues'])}.", "pd.to_numeric")

    if target_column and target_column in quality.get("high_cardinality", []) and df[target_column].nunique(dropna=True) == len(df):
        _add(suggestions, "Features", "medium", f"The selected target {target_column} has all unique values; classification is unlikely to be appropriate.", "Review target")

    return suggestions
