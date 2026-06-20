"""DataSense AI - Intelligent Dataset Analysis Platform."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import get_file_info, load_data
from src.data_profiler import profile_dataset
from src.llm_agent import ask_dataset_question, generate_column_name_suggestions, generate_preprocessing_code, suggest_ml_model
from src.notebook_exporter import generate_notebook
from src.quality_checker import run_quality_checks
from src.report_exporter import generate_pdf_report
from src.scoring import calculate_health_score
from src.suggestion_engine import generate_suggestions
from src.visualization import (
    plot_cardinality,
    plot_correlation_heatmap,
    plot_data_types_pie,
    plot_health_gauge,
    plot_missing_values,
    plot_numeric_distributions,
    plot_outlier_summary,
    plot_score_breakdown,
    plot_target_distribution,
)


st.set_page_config(page_title="Dataset Intelligence AI", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")


CSS = """
<style>
/* Hero gradient header */
.hero-header {
  background: linear-gradient(135deg, #1e3a5f 0%, #1e40af 50%, #1d4ed8 100%);
  padding: 1.5rem 2rem;
  border-radius: 16px;
  margin-bottom: 1.5rem;
  border: 1px solid rgba(59,130,246,0.3);
}
.hero-header h1 { color: white; font-size: 2rem; margin: 0; }
.hero-header p { color: rgba(255,255,255,0.85); margin: 0.4rem 0 0; font-size: 1rem; }

/* Metric cards */
.metric-card {
  background: #1E293B;
  border-radius: 12px;
  padding: 1rem;
  border: 1px solid rgba(255,255,255,0.08);
  text-align: center;
}
.metric-card .value { font-size: 2rem; font-weight: 600; }
.metric-card .label { font-size: 0.75rem; color: #94A3B8; margin-top: 2px; }

/* Severity badges */
.badge { display: inline-block; padding: 2px 10px; border-radius: 20px; font-size: 11px; font-weight: 600; }
.badge-high { background: rgba(239,68,68,0.15); color: #F87171; border: 1px solid rgba(239,68,68,0.3); }
.badge-medium { background: rgba(245,158,11,0.15); color: #FBBF24; border: 1px solid rgba(245,158,11,0.3); }
.badge-low { background: rgba(34,197,94,0.15); color: #4ADE80; border: 1px solid rgba(34,197,94,0.3); }

/* Suggestion cards */
.suggestion-card {
  background: #1E293B;
  border-radius: 10px;
  padding: 0.85rem 1rem;
  margin-bottom: 8px;
  border-left: 3px solid #2563EB;
  border-top: 1px solid rgba(255,255,255,0.06);
  border-right: 1px solid rgba(255,255,255,0.06);
  border-bottom: 1px solid rgba(255,255,255,0.06);
}

/* Score grade color classes */
.grade-a { color: #4ADE80; }
.grade-b { color: #86EFAC; }
.grade-c { color: #FBBF24; }
.grade-d { color: #FB923C; }
.grade-f { color: #F87171; }

/* Chat messages */
.chat-user { background: rgba(37,99,235,0.15); border-radius: 12px; padding: 0.75rem; margin: 4px 0; }
.chat-assistant { background: rgba(255,255,255,0.04); border-radius: 12px; padding: 0.75rem; margin: 4px 0; }

/* Quick action buttons */
.stButton > button {
  border-radius: 8px;
  font-weight: 500;
  transition: all 0.2s ease;
}
.stButton > button:hover {
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(37,99,235,0.3);
}

/* Code blocks */
.stCode { border-radius: 8px; border: 1px solid rgba(255,255,255,0.08); }

/* Tabs */
.stTabs [data-baseweb="tab"] { border-radius: 8px 8px 0 0; font-weight: 500; }
.stTabs [aria-selected="true"] { background: rgba(37,99,235,0.15); }

/* Extra polish */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: #334155; border-radius: 999px; }
::-webkit-scrollbar-track { background: #0F172A; }
.section-card { background:#1E293B; border:1px solid rgba(255,255,255,0.08); border-radius:12px; padding:1rem; margin-bottom:1rem; }
code, pre { background:#020617 !important; border-radius:8px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def init_state() -> None:
    """Initialize Streamlit session state keys."""
    defaults = {
        "chat_history": [],
        "model_suggestion": None,
        "preprocessing_code": None,
        "notebook_content": None,
        "pdf_bytes": None,
        "analysis_done": False,
        "column_renames": {},
        "rename_candidates": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def has_api_key() -> bool:
    """Return whether Anthropic credentials are configured in Streamlit secrets."""
    try:
        return bool(st.secrets.get("ANTHROPIC_API_KEY"))
    except Exception:
        return False


def severity_badge(severity: str) -> str:
    """Return a styled severity badge."""
    return f'<span class="badge badge-{severity}">{severity.upper()}</span>'


def metric_card(label: str, value: str, color_class: str = "") -> None:
    """Render a custom metric card."""
    st.markdown(f'<div class="metric-card"><div class="value {color_class}">{value}</div><div class="label">{label}</div></div>', unsafe_allow_html=True)


def count_issues(quality: dict) -> int:
    """Count the major detected issue instances."""
    total = 0
    for key in ["high_missing", "outliers", "high_correlation", "class_imbalance", "constant_columns", "high_cardinality", "data_type_issues"]:
        value = quality.get(key, {})
        total += len(value) if hasattr(value, "__len__") else int(bool(value))
    total += int(quality.get("duplicates", 0) > 0)
    return total


def build_column_summary(df: pd.DataFrame, profile: dict) -> pd.DataFrame:
    """Build a compact column summary dataframe for display."""
    rows = []
    for col in df.columns:
        rows.append({
            "Column": col,
            "Data Type": profile["column_types"].get(col, "unknown"),
            "Missing %": profile["missing_values"].get(col, {}).get("pct", 0.0),
            "Unique Values": profile["cardinality"].get(col, 0),
            "Sample Values": ", ".join(profile["sample_values"].get(col, [])),
        })
    return pd.DataFrame(rows)


def style_column_summary(summary_df: pd.DataFrame):
    """Style missing percentages without matplotlib-backed pandas gradients."""
    def missing_color(value):
        """Return a CSS background color based on missing percentage."""
        try:
            pct = float(value)
        except (TypeError, ValueError):
            return ""
        if pct >= 50:
            return "background-color: rgba(239,68,68,0.35); color: #F8FAFC;"
        if pct >= 30:
            return "background-color: rgba(245,158,11,0.30); color: #F8FAFC;"
        if pct > 0:
            return "background-color: rgba(250,204,21,0.20); color: #F8FAFC;"
        return "background-color: rgba(34,197,94,0.12); color: #F8FAFC;"

    return summary_df.style.map(missing_color, subset=["Missing %"])


def run_quick_benchmark(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    """Run a small three-model cross-validation benchmark."""
    data = df.dropna(subset=[target_column]).copy()
    X = data.drop(columns=[target_column])
    y = data[target_column]
    is_classification = y.dtype == "object" or y.dtype == "bool" or y.nunique(dropna=True) <= 20
    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
    ])
    if is_classification:
        models = {
            "LogisticRegression": LogisticRegression(max_iter=1000),
            "RandomForestClassifier": RandomForestClassifier(n_estimators=120, random_state=42),
            "GradientBoostingClassifier": GradientBoostingClassifier(random_state=42),
        }
        scoring = "accuracy"
    else:
        models = {
            "LinearRegression": LinearRegression(),
            "RandomForestRegressor": RandomForestRegressor(n_estimators=120, random_state=42),
            "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
        }
        scoring = "r2"
    rows = []
    cv = min(5, max(2, y.value_counts().min() if is_classification else len(y) // 5))
    for name, model in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", model)])
        scores = cross_val_score(pipe, X, y, cv=cv, scoring=scoring)
        rows.append({"Model": name, "Mean Score": float(scores.mean()), "Std": float(scores.std()), "Metric": scoring})
    return pd.DataFrame(rows)


init_state()

with st.sidebar:
    st.markdown(
        '<div style="font-size: 2rem; font-weight: 800; color: #F8FAFC; line-height: 1.1; margin-bottom: 0.35rem;">DataSense AI</div>',
        unsafe_allow_html=True,
    )
    st.caption("Intelligent Dataset Analysis Platform")
    uploaded_file = st.file_uploader("Upload dataset", type=["csv", "xlsx", "xls", "json"], help="Drag and drop CSV, Excel, or JSON files here.")
    file_info = None
    if uploaded_file:
        file_info = get_file_info(uploaded_file)
        st.success(file_info["filename"])
        st.caption(f"{file_info['size_kb']} KB • uploaded {datetime.now().strftime('%H:%M:%S')}")
        if file_info["size_kb"] > 50 * 1024:
            st.warning("File is larger than 50MB. Consider sampling for faster interactive analysis.")
    target_placeholder = st.empty()
    st.divider()
    with st.expander("Analysis Settings", expanded=False):
        corr_threshold = st.slider("Max correlation threshold", 0.70, 0.95, 0.85, 0.01)
        iqr_multiplier = st.slider("Outlier IQR multiplier", 1.0, 3.0, 1.5, 0.1)
        high_missing_threshold = st.slider("High-missing threshold (%)", 10, 80, 30, 5)


if not uploaded_file:
    st.markdown("""
    <div class="hero-header">
      <h1>DataSense AI — Intelligent Dataset Analysis Platform</h1>
      <p>Upload a dataset and get instant profiling, data quality diagnostics, model guidance, exportable reports, and a conversational EDA copilot.</p>
    </div>
    """, unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a:
        st.markdown('<div class="section-card"><h3>Auto EDA</h3><p>Profiles schema, missingness, duplicates, outliers, correlations, skew, and cardinality.</p></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="section-card"><h3>AI Insights</h3><p>Ask dataset questions, generate preprocessing code, and get model recommendations.</p></div>', unsafe_allow_html=True)
    with c:
        st.markdown('<div class="section-card"><h3>Export Reports</h3><p>Download polished PDF summaries and reproducible Jupyter notebooks.</p></div>', unsafe_allow_html=True)
    st.plotly_chart(plot_health_gauge(75, {"grade": "B"}), use_container_width=True)
    st.stop()


try:
    df = load_data(uploaded_file)
except Exception as exc:
    st.error(str(exc))
    st.info("Hint: confirm that the file extension matches the actual format and that CSV files are not empty.")
    st.stop()

if st.session_state.column_renames:
    df = df.rename(columns=st.session_state.column_renames)

with st.sidebar:
    target_options = ["None"] + list(df.columns)
    selected_target = target_placeholder.selectbox("Target column", target_options)
    target_column = None if selected_target == "None" else selected_target

with st.spinner("Analyzing dataset..."):
    profile = profile_dataset(df)
    quality = run_quality_checks(df, corr_threshold, iqr_multiplier, high_missing_threshold)
    health_score, score_details = calculate_health_score(df, quality)
    suggestions = generate_suggestions(df, quality, target_column)
    if not st.session_state.analysis_done:
        st.session_state.analysis_done = True
        st.toast("✅ Analysis complete!")

if not has_api_key():
    st.warning("AI features are optional. To enable them, add ANTHROPIC_API_KEY to .streamlit/secrets.toml.")

if df.shape[1] == 1:
    st.info("Single-column dataset detected. Correlation analysis and multi-feature modeling are limited.")
if not len(df.select_dtypes(include=np.number).columns):
    st.info("No numeric columns detected. Numeric plots and correlation analysis will be skipped.")
if not any(df[c].dtype == "object" or df[c].dtype == "bool" for c in df.columns):
    st.info("No categorical columns detected. Class imbalance checks may be limited.")
if target_column and df[target_column].nunique(dropna=True) == len(df):
    st.warning("The selected target has all unique values. Regression or target redesign may be more appropriate than classification.")

st.markdown(f"""
<div class="hero-header">
  <h1>DataSense AI — Intelligent Dataset Analysis Platform</h1>
  <p>{file_info['filename']} • {profile['rows']:,} rows • {profile['columns']:,} columns</p>
</div>
""", unsafe_allow_html=True)

color_class = "grade-f" if health_score < 55 else "grade-c" if health_score < 70 else "grade-a"
m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    metric_card("Health Score", f"{health_score}/100", color_class)
with m2:
    metric_card("Grade", score_details["grade"], f"grade-{score_details['grade'].lower()}")
with m3:
    metric_card("Rows", f"{profile['rows']:,}")
with m4:
    metric_card("Columns", f"{profile['columns']:,}")
with m5:
    metric_card("Issues Found", str(count_issues(quality)))

g1, g2 = st.columns(2)
with g1:
    st.plotly_chart(plot_health_gauge(health_score, score_details), use_container_width=True)
with g2:
    st.plotly_chart(plot_score_breakdown(score_details), use_container_width=True)

q1, q2, q3, q4 = st.columns(4)
with q1:
    if st.button("📄 Download PDF Report", use_container_width=True):
        with st.spinner("Generating PDF report..."):
            st.session_state.pdf_bytes = generate_pdf_report(df, profile, quality, health_score, score_details, suggestions, file_info["filename"])
            st.toast("PDF generated")
    if st.session_state.pdf_bytes:
        st.download_button("Save PDF", st.session_state.pdf_bytes, file_name="datasense_report.pdf", mime="application/pdf", use_container_width=True)
with q2:
    if st.button("📓 Export Notebook", use_container_width=True):
        st.session_state.notebook_content = generate_notebook(profile, quality, suggestions, st.session_state.preprocessing_code or "", df)
        st.toast("Notebook exported")
    if st.session_state.notebook_content:
        st.download_button("Save Notebook", st.session_state.notebook_content, file_name="datasense_analysis.ipynb", mime="application/x-ipynb+json", use_container_width=True)
with q3:
    if st.button("🔄 Re-analyze", use_container_width=True):
        st.cache_data.clear()
        st.session_state.analysis_done = False
        st.rerun()
with q4:
    if st.button("💬 Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📊 Overview", "🔍 Quality Analysis", "📈 Visualizations", "💡 AI Recommendations", "🔬 Advanced", "💬 AI Chat"])

with tab1:
    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)
    st.subheader("Column Summary")
    summary_df = build_column_summary(df, profile)
    st.dataframe(style_column_summary(summary_df), use_container_width=True, hide_index=True)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.plotly_chart(plot_data_types_pie(profile), use_container_width=True)
    with c2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.metric("Memory Usage", f"{profile['memory_usage_mb']} MB")
        st.metric("Duplicate Rows", profile["duplicate_rows"])
        st.metric("Numeric Columns", len(profile["numeric_stats"]))
        st.markdown("</div>", unsafe_allow_html=True)
        if profile["numeric_stats"]:
            st.dataframe(pd.DataFrame(profile["numeric_stats"]).T, use_container_width=True)

with tab2:
    left, right = st.columns([1.1, 1])
    with left:
        fig = plot_missing_values(df)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("No missing values detected.")
        fig = plot_outlier_summary(quality)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("No outliers detected by the IQR rule.")
    with right:
        issue_sections = [
            ("Missing Values", "medium", quality["missing"].to_dict() if not quality["missing"].empty else {}),
            ("Duplicates", "medium", quality["duplicates"]),
            ("Outliers", "medium", quality["outliers"]),
            ("High Correlation", "medium", quality["high_correlation"]),
            ("Class Imbalance", "high", quality["class_imbalance"]),
            ("Constant Columns", "high", quality["constant_columns"]),
            ("High Cardinality", "low", quality["high_cardinality"]),
            ("Data Type Issues", "medium", quality["data_type_issues"]),
        ]
        for title, sev, value in issue_sections:
            with st.expander(f"{title}", expanded=bool(value)):
                st.markdown(severity_badge(sev), unsafe_allow_html=True)
                if value:
                    st.write(value)
                else:
                    st.success("No issue detected.")

with tab3:
    fig = plot_correlation_heatmap(df)
    if fig:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Correlation heatmap requires at least two numeric columns.")
    dist_figs = plot_numeric_distributions(df)
    if dist_figs:
        cols = st.columns(2)
        for i, fig in enumerate(dist_figs):
            with cols[i % 2]:
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No numeric columns available for distribution plots.")
    fig = plot_target_distribution(df, target_column)
    if fig:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Select a target column to view target distribution.")
    st.plotly_chart(plot_cardinality(df), use_container_width=True)

with tab4:
    severity_rank = {"high": 0, "medium": 1, "low": 2}
    grouped = sorted(suggestions, key=lambda s: (severity_rank.get(s["severity"], 9), s["category"]))
    if grouped:
        for s in grouped:
            st.markdown(f"""
            <div class="suggestion-card">
              <span class="badge badge-low">{s['category']}</span> {severity_badge(s['severity'])}
              <p>{s['message']}</p>
              <strong>Action:</strong> {s['action']}
            </div>
            """, unsafe_allow_html=True)
    else:
        st.success("No major recommendations. The dataset looks clean from the configured checks.")
    b1, b2 = st.columns(2)
    with b1:
        if st.button("Generate ML Model Recommendation", disabled=not bool(target_column), use_container_width=True):
            with st.spinner("Asking DataSense AI for model guidance..."):
                st.session_state.model_suggestion = suggest_ml_model(profile, quality, target_column, health_score, df)
    with b2:
        if st.button("Generate Preprocessing Code", use_container_width=True):
            with st.spinner("Generating preprocessing code..."):
                st.session_state.preprocessing_code = generate_preprocessing_code(profile, quality, target_column, df)
                st.toast("Code generated")
    if st.session_state.model_suggestion:
        with st.expander("ML Model Recommendation", expanded=True):
            st.markdown(st.session_state.model_suggestion)
    if st.session_state.preprocessing_code:
        st.code(st.session_state.preprocessing_code, language="python")
        st.download_button("Download preprocessing.py", st.session_state.preprocessing_code, "preprocessing.py", "text/x-python")

with tab5:
    st.subheader("Column Name Optimizer")
    if st.button("Analyze Column Names"):
        with st.spinner("Analyzing column names..."):
            st.session_state.rename_candidates = generate_column_name_suggestions(df)
    if st.session_state.rename_candidates:
        selected = {}
        for original, suggested in st.session_state.rename_candidates.items():
            cols = st.columns([2, 2, 1])
            cols[0].write(original)
            cols[1].write(suggested)
            if cols[2].checkbox("Rename", value=True, key=f"rename_{original}"):
                selected[original] = suggested
        if st.button("Apply Selected Renames"):
            st.session_state.column_renames.update(selected)
            st.toast("Column names applied")
            st.cache_data.clear()
            st.rerun()
    else:
        st.caption("No rename suggestions yet, or names look acceptable.")
    st.subheader("Dataset Comparison")
    st.info("Upload a second file in the sidebar to compare datasets - coming soon")
    st.subheader("AutoML Quick Benchmark")
    if not target_column:
        st.info("Select a target column to run the benchmark.")
    elif st.button("Run Quick Benchmark (3 models)"):
        with st.spinner("Running 5-fold cross-validation benchmark..."):
            try:
                bench = run_quick_benchmark(df, target_column)
                st.dataframe(bench, use_container_width=True, hide_index=True)
                fig = px.bar(bench, x="Model", y="Mean Score", error_y="Std", title=f"Quick Benchmark ({bench['Metric'].iloc[0]})")
                fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
            except Exception as exc:
                st.error(f"Benchmark could not run: {exc}")

with tab6:
    st.info(f"Context sent to AI: {profile['rows']} rows, {profile['columns']} columns, score {health_score}/100, grade {score_details['grade']}.")
    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.rerun()
    if not st.session_state.chat_history:
        starters = [
            "Is this dataset ready for machine learning?",
            "Which columns should I drop and why?",
            "What's the best way to handle the missing values?",
            "Which features are most likely to be useful for prediction?",
        ]
        cols = st.columns(2)
        for i, starter in enumerate(starters):
            if cols[i % 2].button(starter, key=f"starter_{i}"):
                st.session_state.pending_question = starter
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("Ask DataSense AI about this dataset...")
    question = question or st.session_state.pop("pending_question", None)
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.spinner("Thinking about your dataset..."):
            answer = ask_dataset_question(question, profile, quality, health_score, st.session_state.chat_history[:-1])
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)
