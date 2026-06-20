"""Dataset loading helpers for uploaded CSV, Excel, and JSON files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def get_file_info(uploaded_file) -> dict:
    """Return basic metadata for a Streamlit UploadedFile."""
    name = getattr(uploaded_file, "name", "uploaded_file")
    size = getattr(uploaded_file, "size", 0) or 0
    return {
        "filename": name,
        "size_kb": round(size / 1024, 2),
        "extension": Path(name).suffix.lower().lstrip("."),
    }


def load_data(uploaded_file) -> pd.DataFrame:
    """Load a Streamlit UploadedFile into a pandas DataFrame with clear errors."""
    if uploaded_file is None:
        raise ValueError("No file was uploaded.")

    info = get_file_info(uploaded_file)
    ext = info["extension"]

    try:
        uploaded_file.seek(0)
        if ext == "csv":
            df = pd.read_csv(uploaded_file, sep=None, engine="python")
        elif ext in {"xlsx", "xls"}:
            df = pd.read_excel(uploaded_file)
        elif ext == "json":
            df = pd.read_json(uploaded_file)
        else:
            raise ValueError("Unsupported file type. Please upload CSV, XLSX, XLS, or JSON.")
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Dataset is empty - please upload a file with data.") from exc
    except UnicodeDecodeError as exc:
        raise ValueError("Could not decode the file. Please save it as UTF-8 and try again.") from exc
    except Exception as exc:
        raise ValueError(f"Could not read {ext.upper()} file. Check that the file is not corrupted and matches its extension.") from exc

    if df.empty or df.shape[0] == 0:
        raise ValueError("Dataset is empty - please upload a file with data.")
    return df
