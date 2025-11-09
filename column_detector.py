import pandas as pd
import numpy as np

def _is_date_column(column: pd.Series) -> bool:
    """Check if a column is a date column."""
    try:
        pd.to_datetime(column.dropna().sample(min(10, len(column))), errors="raise")
        return True
    except Exception:
        return False

def _is_text_column(column: pd.Series, threshold: float = 0.8) -> bool:
    """Check if a column is mostly text."""
    if column.dtype == "object":
        non_null = column.dropna()
        text_ratio = non_null.apply(lambda x: isinstance(x, str)).mean()
        return text_ratio >= threshold
    return False

def detect_column_types(
    dataframe: pd.DataFrame,
    categorical_threshold: int = 20,
    text_threshold: float = 0.8,
    date_detection: bool = True,
) -> dict:
    """Detect types of columns in a DataFrame."""
    column_types = {}

    for col in dataframe.columns:
        series = dataframe[col]

        # Date detection
        if date_detection and _is_date_column(series):
            column_types[col] = "date"
        # Text detection
        elif _is_text_column(series, text_threshold):
            column_types[col] = "text"
        # Numeric columns
        elif np.issubdtype(series.dropna().dtype, np.number):
            # Decide between numeric or categorical
            unique_vals = series.nunique()
            if unique_vals <= categorical_threshold:
                column_types[col] = "categorical"
            else:
                column_types[col] = "numeric"
        else:
            column_types[col] = "unknown"

    return column_types
