# 🧠 DataSense AI — Intelligent Dataset Analysis Platform

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-ff4b4b)
![Anthropic](https://img.shields.io/badge/Anthropic-Claude%20Haiku-111827)

An AI-powered EDA copilot for profiling datasets, diagnosing quality issues, generating ML guidance, and exporting analysis reports.

<img width="1912" height="867" alt="image" src="https://github.com/user-attachments/assets/042c88cd-7be7-4816-9f98-544694fbbeb6" />


App Link: https://your-demo-link.example.com](https://datasense-ai-fntdecbt3kf6ua9sdzywv8.streamlit.app/

## Features

**Auto EDA**
- CSV, Excel, and JSON drag-and-drop uploads
- Shape, dtype, memory, missingness, cardinality, samples, and numeric stats
- Plotly-only charts with dark transparent styling
- Missing value, outlier, correlation, target, cardinality, and type distribution views

**Data Quality**
- Missing and high-missing detection
- Duplicate row checks
- IQR outlier summaries
- High-correlation pairs
- Class imbalance checks
- Constant, high-cardinality, skewed, and suspicious dtype columns

**AI Copilot**
- Anthropic-powered dataset chat
- ML model recommendations
- Preprocessing pipeline generation
- Column name optimizer

**Exports**
- Five-page PDF analysis report
- Reproducible Jupyter notebook export
- Downloadable preprocessing code

## Tech Stack

| Tool | Purpose | Version |
|---|---|---|
| Streamlit | Web application UI | >=1.35.0 |
| pandas | Data loading and analysis | >=2.0.0 |
| NumPy | Numeric operations | >=1.26.0 |
| Plotly | Interactive charts | >=5.20.0 |
| Anthropic SDK | LLM integration | >=0.25.0 |
| scikit-learn | AutoML benchmark and pipelines | >=1.4.0 |
| SciPy | KDE overlays | >=1.13.0 |
| fpdf2 | PDF report generation | >=2.7.0 |
| nbformat | Notebook export | >=5.9.0 |
| openpyxl/xlrd | Excel support | >=3.1.0 / >=2.0.1 |
| SQLAlchemy | Future database integrations | >=2.0.0 |

## Installation

```bash
git clone https://github.com/your-org/datasense-ai.git
cd "DataSense AI"
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Anthropic API Key

Recommended Streamlit secrets method:

```toml
# .streamlit/secrets.toml
ANTHROPIC_API_KEY = "your_api_key_here"
```

Environment variable method for local shells:

```bash
set ANTHROPIC_API_KEY=your_api_key_here
```

The application reads the key from Streamlit secrets. Non-LLM analysis, charts, scoring, PDF export, notebook export, and benchmarking still work without an API key.

## Project Structure

```text
DataSense AI/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
└── src/
    ├── __init__.py
    ├── data_loader.py
    ├── data_profiler.py
    ├── quality_checker.py
    ├── scoring.py
    ├── suggestion_engine.py
    ├── visualization.py
    ├── llm_agent.py
    ├── report_exporter.py
    └── notebook_exporter.py
```

## Roadmap

- [x] Streamlit production UI
- [x] CSV, Excel, and JSON ingestion
- [x] Plotly EDA dashboard
- [x] Rule-based data quality scoring
- [x] Anthropic AI copilot
- [x] PDF and notebook export
- [x] Quick AutoML benchmark
- [ ] Dataset comparison workflow
- [ ] SQL database uploads
- [ ] Great Expectations integration
- [ ] Deeper feature importance analysis

## Contributing

Issues and pull requests are welcome. Keep changes focused, add tests for non-trivial logic, and preserve the Plotly-only visualization layer.

## License

MIT
