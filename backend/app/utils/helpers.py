import uuid
from typing import Any

import numpy as np
import pandas as pd
from fastapi import HTTPException

from app.config import settings


def generate_id(prefix: str = "") -> str:
    """Short unique ID, e.g. 'file_3f9a1c2b'."""
    short = uuid.uuid4().hex[:8]
    return f"{prefix}_{short}" if prefix else short


def validate_extension(filename: str) -> None:
    """Raise 400 if the file extension is not allowed."""
    name = filename.lower()
    if not name.endswith(tuple(settings.allowed_extensions)):
        allowed = ", ".join(settings.allowed_extensions)
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {allowed}",
        )


def validate_size(size_bytes: int) -> None:
    """Raise 413 if the upload is larger than the configured limit."""
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max size is {settings.max_upload_mb} MB.",
        )


def to_python(value: Any) -> Any:
    """Convert numpy/pandas values into plain Python so they are JSON-safe."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    return value


def dataframe_preview(df: pd.DataFrame, n: int = 5) -> list[dict[str, Any]]:
    """First n rows as a list of JSON-safe dicts."""
    records = df.head(n).to_dict(orient="records")
    return [{k: to_python(v) for k, v in row.items()} for row in records]


def detect_task_type(series: pd.Series) -> str:
    """Guess 'classification' or 'regression' from the target column."""
    if series.dtype == "object" or series.dtype == "bool" or str(series.dtype) == "category":
        return "classification"
    if pd.api.types.is_integer_dtype(series) and series.nunique() <= 20:
        return "classification"
    if series.nunique() <= 10:
        return "classification"
    return "regression"