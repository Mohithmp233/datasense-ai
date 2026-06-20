"""PDF report generation for DataSense AI."""

from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
from fpdf import FPDF


class ReportPDF(FPDF):
    """Small FPDF subclass with reusable section styling."""

    def header(self) -> None:
        """Render a branded report header on every page."""
        self.set_fill_color(37, 99, 235)
        self.rect(0, 0, 210, 12, "F")
        self.set_y(16)

    def section_title(self, title: str) -> None:
        """Render a blue section title block."""
        self.set_fill_color(238, 242, 247)
        self.set_text_color(15, 23, 42)
        self.set_font("Helvetica", "B", 13)
        self.cell(0, 10, title, ln=True, fill=True)
        self.ln(2)

    def body_text(self, text: str, size: int = 10) -> None:
        """Render wrapped body text."""
        self.set_text_color(30, 41, 59)
        self.set_font("Helvetica", "", size)
        self.set_x(self.l_margin)
        self.multi_cell(self.epw, 6, _safe(text))


def _safe(text) -> str:
    """Convert text to a Latin-1 friendly PDF string."""
    return str(text).encode("latin-1", "replace").decode("latin-1")


def _has_findings(value) -> bool:
    """Return whether an issue value contains reportable findings."""
    if hasattr(value, "empty"):
        return not value.empty
    if isinstance(value, (dict, list, tuple, set)):
        return len(value) > 0
    if isinstance(value, (int, float)):
        return value != 0
    return value is not None


def generate_pdf_report(
    df: pd.DataFrame,
    profile: dict,
    quality: dict,
    health_score: int,
    score_details: dict,
    suggestions: list[dict],
    filename: str = "dataset",
) -> bytes:
    """Generate a five-page PDF analysis report and return it as bytes."""
    pdf = ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(14, 14, 14)

    pdf.add_page()
    pdf.set_text_color(37, 99, 235)
    pdf.set_font("Helvetica", "B", 22)
    pdf.multi_cell(0, 12, _safe("Dataset Intelligence AI - Analysis Report"), align="C")
    pdf.ln(8)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(0, 8, _safe(f"Dataset: {filename}"), ln=True, align="C")
    pdf.cell(0, 8, _safe(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"), ln=True, align="C")
    pdf.ln(16)
    pdf.set_font("Helvetica", "B", 34)
    pdf.cell(0, 18, _safe(f"{health_score}/100"), ln=True, align="C")
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, _safe(f"Grade {score_details.get('grade')}"), ln=True, align="C")

    pdf.add_page()
    pdf.section_title("Dataset Overview")
    pdf.body_text(f"Rows: {profile.get('rows')}    Columns: {profile.get('columns')}    Memory: {profile.get('memory_usage_mb')} MB")
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 8)
    widths = [58, 34, 28, 28, 36]
    headers = ["Column", "Type", "Missing %", "Unique", "Samples"]
    for w, h in zip(widths, headers):
        pdf.cell(w, 7, h, border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 7)
    for col in df.columns[:42]:
        missing_pct = profile.get("missing_values", {}).get(col, {}).get("pct", 0)
        row = [col, profile["column_types"].get(col, ""), missing_pct, profile["cardinality"].get(col, 0), ", ".join(profile["sample_values"].get(col, []))[:28]]
        for w, value in zip(widths, row):
            pdf.cell(w, 6, _safe(value)[:32], border=1)
        pdf.ln()

    pdf.add_page()
    pdf.section_title("Data Quality Issues")
    issue_blocks = {
        "Missing": quality.get("missing"),
        "Duplicates": quality.get("duplicates"),
        "Outliers": quality.get("outliers"),
        "Correlation": quality.get("high_correlation"),
        "Imbalance": quality.get("class_imbalance"),
    }
    for title, value in issue_blocks.items():
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, title, ln=True)
        pdf.body_text(_safe(value if _has_findings(value) else "No major findings."))
        pdf.ln(2)

    pdf.add_page()
    pdf.section_title("AI Recommendations")
    if suggestions:
        for i, suggestion in enumerate(suggestions, 1):
            pdf.body_text(f"{i}. [{suggestion['severity'].upper()}] {suggestion['category']}: {suggestion['message']} Action: {suggestion['action']}")
    else:
        pdf.body_text("No major recommendations generated.")

    pdf.add_page()
    pdf.section_title("Score Breakdown")
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(70, 8, "Dimension", border=1)
    pdf.cell(40, 8, "Score", border=1)
    pdf.cell(0, 8, "Maximum", border=1, ln=True)
    pdf.set_font("Helvetica", "", 10)
    for key in ["completeness", "duplicates", "correlation", "outliers", "imbalance"]:
        pdf.cell(70, 8, key.title(), border=1)
        pdf.cell(40, 8, str(score_details.get(key, 0)), border=1)
        pdf.cell(0, 8, "20", border=1, ln=True)

    output = pdf.output(dest="S")
    if isinstance(output, str):
        return output.encode("latin-1")
    if isinstance(output, bytearray):
        return bytes(output)
    buffer = io.BytesIO()
    buffer.write(output)
    return buffer.getvalue()
