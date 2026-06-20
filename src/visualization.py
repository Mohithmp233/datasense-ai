"""Plotly visualizations for DataSense AI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import gaussian_kde


PLOTLY_LAYOUT = {
    "template": "plotly_dark",
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "transition": {"duration": 500, "easing": "cubic-in-out"},
}


def _style(fig: go.Figure) -> go.Figure:
    """Apply the shared transparent dark theme to a Plotly figure."""
    fig.update_layout(**PLOTLY_LAYOUT)
    return fig


def plot_missing_values(df: pd.DataFrame):
    """Return a horizontal bar chart of missing value percentages."""
    missing = (df.isna().mean() * 100).sort_values(ascending=True)
    missing = missing[missing > 0]
    if missing.empty:
        return None
    fig = px.bar(x=missing.values, y=missing.index, orientation="h", labels={"x": "Missing %", "y": "Column"}, title="Missing Values")
    return _style(fig)


def plot_correlation_heatmap(df: pd.DataFrame):
    """Return an annotated lower-triangle numeric correlation heatmap."""
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.shape[1] < 2:
        return None
    corr = numeric_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    z = corr.mask(mask)
    text = z.round(2).astype(str).mask(mask, "")
    fig = go.Figure(data=go.Heatmap(z=z.values, x=z.columns, y=z.index, colorscale="RdBu_r", zmin=-1, zmax=1, text=text.values, texttemplate="%{text}", hoverongaps=False))
    fig.update_layout(title="Correlation Heatmap")
    return _style(fig)


def plot_target_distribution(df: pd.DataFrame, target_column: str | None):
    """Return a bar or histogram figure for the selected target column."""
    if target_column is None or target_column not in df.columns:
        return None
    if pd.api.types.is_numeric_dtype(df[target_column]) and df[target_column].nunique(dropna=True) > 20:
        fig = px.histogram(df, x=target_column, nbins=30, title=f"Target Distribution: {target_column}")
    else:
        counts = df[target_column].astype(str).value_counts().reset_index()
        counts.columns = [target_column, "count"]
        fig = px.bar(counts, x=target_column, y="count", title=f"Target Distribution: {target_column}")
    return _style(fig)


def plot_numeric_distributions(df: pd.DataFrame, max_cols: int = 6) -> list[go.Figure]:
    """Return histogram figures with KDE overlays for numeric columns."""
    figures = []
    for col in df.select_dtypes(include=np.number).columns[:max_cols]:
        s = df[col].dropna()
        if s.empty:
            continue
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=s, histnorm="probability density", name="Histogram", marker_color="#2563EB", opacity=0.7))
        if s.nunique() > 1 and len(s) > 2:
            xs = np.linspace(float(s.min()), float(s.max()), 200)
            kde = gaussian_kde(s)
            fig.add_trace(go.Scatter(x=xs, y=kde(xs), mode="lines", name="KDE", line={"color": "#FBBF24", "width": 2}))
        fig.update_layout(title=f"Distribution: {col}", xaxis_title=col, yaxis_title="Density", bargap=0.05)
        figures.append(_style(fig))
    return figures


def plot_health_gauge(overall_score: int, details: dict):
    """Return an animated Plotly gauge for the overall health score."""
    grade = details.get("grade", "")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=overall_score,
        title={"text": f"Dataset Health Score<br><span style='font-size:0.8em'>Grade {grade}</span>"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#2563EB"},
            "steps": [
                {"range": [0, 40], "color": "#7F1D1D"},
                {"range": [40, 60], "color": "#9A3412"},
                {"range": [60, 75], "color": "#A16207"},
                {"range": [75, 100], "color": "#166534"},
            ],
        },
    ))
    fig.update_layout(height=320)
    return _style(fig)


def plot_score_breakdown(details: dict):
    """Return a horizontal bar chart of health score components."""
    names = ["completeness", "duplicates", "correlation", "outliers", "imbalance"]
    values = [int(details.get(name, 0)) for name in names]
    colors = ["#EF4444" if v < 10 else "#F59E0B" if v < 15 else "#22C55E" for v in values]
    fig = px.bar(x=values, y=[n.title() for n in names], orientation="h", range_x=[0, 20], labels={"x": "Score / 20", "y": "Dimension"}, title="Score Breakdown")
    fig.update_traces(marker_color=colors)
    return _style(fig)


def plot_outlier_summary(quality: dict):
    """Return a bar chart of outlier counts by affected column."""
    outliers = quality.get("outliers", {})
    if not outliers:
        return None
    data = pd.DataFrame({"column": list(outliers.keys()), "count": [v["count"] for v in outliers.values()]})
    fig = px.bar(data, x="column", y="count", title="Outlier Summary", labels={"column": "Column", "count": "Outlier Count"})
    return _style(fig)


def plot_cardinality(df: pd.DataFrame):
    """Return a horizontal bar chart of unique value counts per column."""
    cardinality = df.nunique(dropna=True).sort_values(ascending=True)
    fig = px.bar(x=cardinality.values, y=cardinality.index, orientation="h", title="Column Cardinality", labels={"x": "Unique Values", "y": "Column"})
    return _style(fig)


def plot_data_types_pie(profile: dict):
    """Return a pie chart of inferred column type counts."""
    counts = pd.Series(profile.get("column_types", {})).value_counts()
    fig = px.pie(values=counts.values, names=counts.index, title="Column Type Distribution", hole=0.35)
    return _style(fig)
