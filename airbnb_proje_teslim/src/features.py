"""Feature engineering and data loading utilities for NYC Airbnb boosting benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "AB_NYC_2019.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

CATEGORICAL_COLS = ["neighbourhood_group", "neighbourhood", "room_type"]
DEFAULT_REF_DATE = pd.Timestamp("2019-07-08")

# Key NYC geospatial anchor points (lat, lon)
NYC_ANCHORS = {
    "midtown": (40.7580, -73.9855),     # Times Square / Midtown Manhattan
    "downtown": (40.7074, -74.0113),    # Financial District / Lower Manhattan
    "jfk": (40.6413, -73.7781),         # JFK International Airport
}

BASE_NUMERIC_COLS = [
    "latitude",
    "longitude",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",          # Intentionally preserves ~10,052 NaNs
    "days_since_last_review",     # Intentionally preserves ~10,052 NaNs
    "calculated_host_listings_count",
    "dist_midtown_km",
    "dist_downtown_km",
    "dist_jfk_km",
    "name_len",                   # Preserves 16 NaNs from missing listing names
    "name_word_count",
]


def haversine_km(
    lat1: np.ndarray | pd.Series | float,
    lon1: np.ndarray | pd.Series | float,
    lat2: float,
    lon2: float,
) -> np.ndarray | float:
    """Compute great-circle distance in kilometers between coordinates and an anchor."""
    r = 6371.0
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(a))


def load_raw_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw AB_NYC_2019.csv dataset."""
    return pd.read_csv(path)


def build_feature_frame(
    df: pd.DataFrame,
    target: str = "price",
    ref_date: pd.Timestamp = DEFAULT_REF_DATE,
) -> pd.DataFrame:
    """Engineer spatial, temporal, and text-length features while preserving native NaNs.

    Preserving NaNs in `reviews_per_month`, `days_since_last_review`, and `name_len`
    allows XGBoost's sparsity-aware split finding and LightGBM/CatBoost's native
    missing-value routing to learn optimal split directions without manual imputation.
    """
    out = pd.DataFrame(index=df.index)

    for col in CATEGORICAL_COLS:
        out[col] = df[col].astype(str)

    out["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    out["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    out["minimum_nights"] = pd.to_numeric(df["minimum_nights"], errors="coerce")
    out["number_of_reviews"] = pd.to_numeric(df["number_of_reviews"], errors="coerce")
    out["reviews_per_month"] = pd.to_numeric(df["reviews_per_month"], errors="coerce")

    if "days_since_last_review" in df.columns:
        out["days_since_last_review"] = pd.to_numeric(
            df["days_since_last_review"], errors="coerce"
        )
    else:
        parsed_last = pd.to_datetime(df["last_review"], errors="coerce")
        out["days_since_last_review"] = (ref_date - parsed_last).dt.days.astype(float)

    out["calculated_host_listings_count"] = pd.to_numeric(
        df["calculated_host_listings_count"], errors="coerce"
    )

    out["dist_midtown_km"] = haversine_km(
        out["latitude"], out["longitude"], *NYC_ANCHORS["midtown"]
    )
    out["dist_downtown_km"] = haversine_km(
        out["latitude"], out["longitude"], *NYC_ANCHORS["downtown"]
    )
    out["dist_jfk_km"] = haversine_km(
        out["latitude"], out["longitude"], *NYC_ANCHORS["jfk"]
    )

    if "name_len" in df.columns and "name_word_count" in df.columns:
        out["name_len"] = pd.to_numeric(df["name_len"], errors="coerce")
        out["name_word_count"] = pd.to_numeric(df["name_word_count"], errors="coerce")
    else:
        name_series = df["name"].astype("string")
        out["name_len"] = pd.to_numeric(
            name_series.str.len(), errors="coerce"
        ).to_numpy(dtype=float, na_value=np.nan)
        out["name_word_count"] = pd.to_numeric(
            name_series.str.split().str.len(), errors="coerce"
        ).to_numpy(dtype=float, na_value=np.nan)

    if target == "price":
        out["availability_365"] = pd.to_numeric(df["availability_365"], errors="coerce")
    elif target == "availability":
        price_num = pd.to_numeric(df["price"], errors="coerce")
        out["price"] = price_num
        out["log_price"] = np.log1p(np.clip(price_num, a_min=0, a_max=None))
    else:
        raise ValueError(f"Unsupported target '{target}'. Expected 'price' or 'availability'.")

    return out


def prepare_dataset(
    df: pd.DataFrame,
    target: str = "price",
    max_price: float | None = 1000.0,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Filter valid rows and return (X, y, cleaned_df) for the requested target.

    For `price`, rows with price <= 0 are excluded (and optionally > max_price outliers),
    and `y` is log1p(price) so models optimize relative/percentage price errors cleanly.
    For `availability`, `y` is raw `availability_365` in [0, 365].
    """
    clean = df.copy()
    clean = clean[clean["price"] > 0]
    if target == "price" and max_price is not None:
        clean = clean[clean["price"] <= max_price]
    clean = clean.reset_index(drop=True)

    X = build_feature_frame(clean, target=target)
    if target == "price":
        y = np.log1p(clean["price"].astype(float))
    elif target == "availability":
        y = clean["availability_365"].astype(float)
    else:
        raise ValueError(f"Unsupported target '{target}'.")

    return X, y, clean


def format_for_tree_lib(
    X: pd.DataFrame,
    cat_cols: Iterable[str] = CATEGORICAL_COLS,
    categories_map: dict[str, list[str]] | None = None,
    mode: str = "categorical",
) -> pd.DataFrame:
    """Return a copy of X formatted for XGBoost/LightGBM ('categorical') or CatBoost ('str')."""
    out = X.copy()
    for col in cat_cols:
        if mode == "categorical":
            if categories_map and col in categories_map:
                out[col] = pd.Categorical(out[col].astype(str), categories=categories_map[col])
            else:
                out[col] = out[col].astype("category")
        elif mode == "str":
            out[col] = out[col].astype(str)
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return out


def build_categories_map(
    X: pd.DataFrame, cat_cols: Iterable[str] = CATEGORICAL_COLS
) -> dict[str, list[str]]:
    """Extract sorted unique category lists from training data for consistent inference."""
    return {col: sorted(X[col].astype(str).unique().tolist()) for col in cat_cols}
