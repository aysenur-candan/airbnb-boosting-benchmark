"""Inference helper for loading saved boosting models and running single-row predictions."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.features import (
    ARTIFACTS_DIR,
    CATEGORICAL_COLS,
    build_feature_frame,
    format_for_tree_lib,
)


@lru_cache(maxsize=2)
def load_target_bundle(target: str, artifacts_dir: Path = ARTIFACTS_DIR) -> dict:
    """Load trained XGBoost, CatBoost, LightGBM models and benchmark metadata."""
    target_dir = Path(artifacts_dir) / target
    with open(target_dir / "benchmark_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    xgb_model = joblib.load(target_dir / "xgboost_model.joblib")
    lgb_model = joblib.load(target_dir / "lightgbm_model.joblib")
    cb_model = CatBoostRegressor()
    cb_model.load_model(str(target_dir / "catboost_model.cbm"))

    preds_sample = pd.read_parquet(target_dir / "test_predictions_sample.parquet")

    return {
        "summary": summary,
        "xgb": xgb_model,
        "catboost": cb_model,
        "lgb": lgb_model,
        "preds_sample": preds_sample,
    }


@lru_cache(maxsize=1)
def load_ui_metadata(artifacts_dir: Path = ARTIFACTS_DIR) -> dict:
    """Load neighborhood lookup statistics and UI metadata."""
    with open(Path(artifacts_dir) / "ui_metadata.json", "r", encoding="utf-8") as f:
        return json.load(f)


def predict_single_listing(
    listing_input: dict,
    target: str = "price",
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, float]:
    """Run prediction across XGBoost, CatBoost, LightGBM, and their ensemble average."""
    bundle = load_target_bundle(target, artifacts_dir)
    summary = bundle["summary"]
    categories_map = summary["categories_map"]
    feature_names = summary["feature_names"]

    raw_row = pd.DataFrame([listing_input])
    X_row = build_feature_frame(raw_row, target=target)[feature_names]

    X_cat = format_for_tree_lib(X_row, CATEGORICAL_COLS, categories_map, mode="categorical")
    X_cb = format_for_tree_lib(X_row, CATEGORICAL_COLS, categories_map, mode="str")

    raw_xgb = float(bundle["xgb"].predict(X_cat)[0])
    raw_cb = float(bundle["catboost"].predict(X_cb)[0])
    raw_lgb = float(bundle["lgb"].predict(X_cat)[0])

    if target == "price":
        pred_xgb = float(np.clip(np.expm1(raw_xgb), 1.0, None))
        pred_cb = float(np.clip(np.expm1(raw_cb), 1.0, None))
        pred_lgb = float(np.clip(np.expm1(raw_lgb), 1.0, None))
    else:
        pred_xgb = float(np.clip(raw_xgb, 0.0, 365.0))
        pred_cb = float(np.clip(raw_cb, 0.0, 365.0))
        pred_lgb = float(np.clip(raw_lgb, 0.0, 365.0))

    pred_ens = float((pred_xgb + pred_cb + pred_lgb) / 3.0)
    return {
        "XGBoost": round(pred_xgb, 2),
        "CatBoost": round(pred_cb, 2),
        "LightGBM": round(pred_lgb, 2),
        "Ensemble": round(pred_ens, 2),
    }
