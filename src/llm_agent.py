"""Anthropic-powered AI assistant functions for dataset analysis."""

from __future__ import annotations

import ast
import json

import anthropic
import pandas as pd
import streamlit as st


MODEL_NAME = "claude-haiku-4-5"


def _api_key() -> str | None:
    """Read the Anthropic API key from Streamlit secrets only."""
    try:
        return st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:
        return None


def _client() -> anthropic.Anthropic | None:
    """Create an Anthropic client when a Streamlit secret is configured."""
    key = _api_key()
    return anthropic.Anthropic(api_key=key) if key else None


def _call(system: str, messages: list[dict], max_tokens: int = 1200) -> str:
    """Call Anthropic and return plain assistant text, or a helpful fallback."""
    client = _client()
    if client is None:
        return "AI features need an Anthropic API key. Add ANTHROPIC_API_KEY to .streamlit/secrets.toml, then rerun the app."
    try:
        response = client.messages.create(model=MODEL_NAME, max_tokens=max_tokens, system=system, messages=messages)
        return "\n".join(block.text for block in response.content if getattr(block, "type", "") == "text")
    except Exception as exc:
        return f"AI request failed gracefully: {exc}"


def _dataset_context(profile: dict, quality: dict, health_score: int) -> str:
    """Build a compact dataset context string for prompts."""
    return json.dumps(
        {
            "shape": [profile.get("rows"), profile.get("columns")],
            "column_types": profile.get("column_types"),
            "health_score": health_score,
            "grade": profile.get("grade"),
            "missing_columns": list(getattr(quality.get("missing"), "index", [])),
            "duplicates": quality.get("duplicates"),
            "outliers": quality.get("outliers"),
            "high_correlation": quality.get("high_correlation"),
            "class_imbalance": quality.get("class_imbalance"),
        },
        default=str,
        indent=2,
    )


def ask_dataset_question(question: str, profile: dict, quality: dict, health_score: int, chat_history: list[dict] | None = None) -> str:
    """Answer a user's dataset question using dataset context and chat history."""
    chat_history = chat_history or []
    system = (
        "You are DataSense AI, a concise senior data scientist. Use the dataset context to answer clearly, "
        "flag uncertainty, and give practical next actions.\n\nDataset context:\n"
        f"{_dataset_context(profile, quality, health_score)}"
    )
    messages = chat_history + [{"role": "user", "content": question}]
    return _call(system, messages)


def suggest_ml_model(profile: dict, quality: dict, target_column: str, health_score: int, df: pd.DataFrame) -> str:
    """Ask the LLM for model recommendations, metrics, and data warnings."""
    if not target_column:
        return "Select a target column before generating ML model recommendations."
    target = df[target_column]
    distribution = target.astype(str).value_counts(normalize=True).head(20).mul(100).round(2).to_dict() if target.nunique(dropna=True) <= 30 else {}
    prompt = f"""
Recommend the top 3 ML models for this dataset.

Dataset shape: {profile.get("rows")} rows x {profile.get("columns")} columns
Column types: {profile.get("column_types")}
Target column: {target_column}
Target dtype: {target.dtype}
Class distribution if categorical: {distribution}
Health score: {health_score}
Quality warnings: {quality}

Return markdown with: top 3 models and reasoning, best evaluation metric, preprocessing requirements, and data warnings.
"""
    return _call("You are an expert machine learning advisor.", [{"role": "user", "content": prompt}], max_tokens=1600)


def generate_preprocessing_code(profile: dict, quality: dict, target_column: str | None, df: pd.DataFrame) -> str:
    """Ask the LLM to generate runnable sklearn preprocessing pipeline code."""
    prompt = f"""
Generate clean, runnable Python sklearn code for this dataset.

Profile: {profile}
Quality issues: {quality}
Target column: {target_column}
Columns and dtypes: {df.dtypes.astype(str).to_dict()}

Requirements:
- Use pandas and sklearn.
- Handle missing values with ColumnTransformer.
- Use median imputation for numeric features and most_frequent for categorical features.
- Use OneHotEncoder(handle_unknown='ignore') for categorical columns.
- Use StandardScaler for numeric columns.
- Include train_test_split.
- Include a basic Pipeline with a simple classifier or regressor chosen from the target.
- Output only code, no markdown fences.
"""
    return _call("You write production-quality Python code for ML preprocessing.", [{"role": "user", "content": prompt}], max_tokens=2200)


def generate_column_name_suggestions(df: pd.DataFrame) -> dict:
    """Ask the LLM to suggest improved names for poorly named columns only."""
    prompt = f"""
Column names: {list(df.columns)}

Identify only poorly named columns such as col1, x_23, var_temp, unnamed, meaningless abbreviations, or generated spreadsheet names.
Return a Python dictionary mapping original_name to suggested_name.
If all names are acceptable, return {{}}.
"""
    result = _call("You improve dataframe column names. Return only a valid Python dictionary.", [{"role": "user", "content": prompt}], max_tokens=600)
    if result.startswith("AI features need") or result.startswith("AI request failed"):
        return {}
    try:
        parsed = ast.literal_eval(result.strip().strip("`"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}
