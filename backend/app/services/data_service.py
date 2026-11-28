import io
from pathlib import Path

import pandas as pd
from fastapi import HTTPException

from app.config import settings
from app.utils.helpers import (
    dataframe_preview,
    generate_id,
    validate_extension,
    validate_size,
)


def save_upload(filename: str, content: bytes) -> dict:
    """Validate and store an uploaded CSV, then return its summary."""
    validate_extension(filename)
    validate_size(len(content))

    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the CSV file.")

    if df.empty or len(df.columns) < 2:
        raise HTTPException(
            status_code=400,
            detail="CSV must contain at least 2 columns and 1 row.",
        )

    # Clean column names (strip spaces)
    df.columns = [str(c).strip() for c in df.columns]

    file_id = generate_id("file")
    path = settings.upload_dir / f"{file_id}.csv"
    df.to_csv(path, index=False)

    return {
        "file_id": file_id,
        "filename": filename,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "preview": dataframe_preview(df),
    }


def get_file_path(file_id: str) -> Path:
    """Return the stored CSV path or raise 404."""
    # Block path tricks such as ../ in the id
    if not file_id.replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail="Invalid file_id.")

    path = settings.upload_dir / f"{file_id}.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found.")
    return path


def load_dataframe(file_id: str) -> pd.DataFrame:
    """Load a previously uploaded CSV as a DataFrame."""
    return pd.read_csv(get_file_path(file_id))