"""Train and benchmark XGBoost, CatBoost, and LightGBM on NYC Airbnb dataset."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.features import (
    ARTIFACTS_DIR,
    CATEGORICAL_COLS,
    RAW_DATA_PATH,
    build_categories_map,
    format_for_tree_lib,
    load_raw_data,
    prepare_dataset,
)

RANDOM_STATE = 42


def compute_metrics(
    y_true_raw: np.ndarray,
    y_pred_raw: np.ndarray,
    target: str,
) -> dict[str, float]:
    """Compute regression metrics on the original target scale."""
    rmse = float(np.sqrt(mean_squared_error(y_true_raw, y_pred_raw)))
    mae = float(mean_absolute_error(y_true_raw, y_pred_raw))
    r2 = float(r2_score(y_true_raw, y_pred_raw))
    metrics = {"rmse": rmse, "mae": mae, "r2": r2}

    if target == "price":
        y_true_pos = np.clip(y_true_raw, 1e-6, None)
        y_pred_pos = np.clip(y_pred_raw, 1e-6, None)
        rmsle = float(np.sqrt(mean_squared_error(np.log1p(y_true_pos), np.log1p(y_pred_pos))))
        mape = float(np.mean(np.abs((y_true_pos - y_pred_pos) / y_true_pos)) * 100.0)
        metrics["rmsle"] = rmsle
        metrics["mape"] = mape

    return metrics


def _get_model_configs(target: str) -> dict[str, dict]:
    """Return consistent, strong hyperparameters for the three boosting libraries."""
    return {
        "XGBoost": {
            "n_estimators": 800,
            "learning_rate": 0.05,
            "max_depth": 7,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 5,
            "reg_lambda": 2.0,
            "tree_method": "hist",
            "enable_categorical": True,
            "max_cat_to_onehot": 4,
            "n_jobs": -1,
            "random_state": RANDOM_STATE,
        },
        "CatBoost": {
            "iterations": 800,
            "learning_rate": 0.06,
            "depth": 7,
            "l2_leaf_reg": 4.0,
            "loss_function": "RMSE",
            "random_seed": RANDOM_STATE,
            "thread_count": -1,
            "verbose": 0,
        },
        "LightGBM": {
            "n_estimators": 800,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "max_depth": -1,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "min_child_samples": 25,
            "reg_lambda": 2.0,
            "n_jobs": -1,
            "random_state": RANDOM_STATE,
            "verbose": -1,
        },
    }


def _extract_feature_importance(model, model_name: str, feature_names: list[str]) -> list[dict]:
    """Return normalized feature importance sorted descending."""
    if model_name == "XGBoost":
        raw_imp = model.feature_importances_
    elif model_name == "CatBoost":
        raw_imp = model.get_feature_importance()
    elif model_name == "LightGBM":
        raw_imp = model.feature_importances_
    else:
        raise ValueError(model_name)

    raw_imp = np.asarray(raw_imp, dtype=float)
    total = raw_imp.sum() if raw_imp.sum() > 0 else 1.0
    norm_imp = (raw_imp / total) * 100.0
    items = [
        {"feature": feat, "importance_pct": round(float(val), 2)}
        for feat, val in zip(feature_names, norm_imp)
    ]
    items.sort(key=lambda x: x["importance_pct"], reverse=True)
    return items


def train_for_target(
    raw_df: pd.DataFrame,
    target: str,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict:
    """Train XGBoost, CatBoost, and LightGBM for a given target and save artifacts."""
    X, y, clean_df = prepare_dataset(
        raw_df,
        target=target,
        max_price=1000.0 if target == "price" else None,
    )

    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X,
        y,
        clean_df,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=clean_df["neighbourhood_group"],
    )

    categories_map = build_categories_map(X_train, CATEGORICAL_COLS)
    X_train_cat = format_for_tree_lib(X_train, CATEGORICAL_COLS, categories_map, mode="categorical")
    X_test_cat = format_for_tree_lib(X_test, CATEGORICAL_COLS, categories_map, mode="categorical")

    X_train_cb = format_for_tree_lib(X_train, CATEGORICAL_COLS, categories_map, mode="str")
    X_test_cb = format_for_tree_lib(X_test, CATEGORICAL_COLS, categories_map, mode="str")

    y_test_raw = np.expm1(y_test.to_numpy()) if target == "price" else y_test.to_numpy()
    feature_names = list(X_train.columns)
    configs = _get_model_configs(target)

    target_dir = artifacts_dir / target
    target_dir.mkdir(parents=True, exist_ok=True)

    results = []
    feature_importances = {}
    preds_raw_dict = {}

    # 1. XGBoost (native NaN + native categorical)
    xgb_model = xgb.XGBRegressor(**configs["XGBoost"])
    t0 = time.perf_counter()
    xgb_model.fit(X_train_cat, y_train)
    xgb_train_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    xgb_pred = xgb_model.predict(X_test_cat)
    xgb_pred_ms = (time.perf_counter() - t0) * 1000.0
    xgb_pred_raw = np.clip(np.expm1(xgb_pred), 1.0, None) if target == "price" else np.clip(xgb_pred, 0.0, 365.0)
    preds_raw_dict["XGBoost"] = xgb_pred_raw
    xgb_metrics = compute_metrics(y_test_raw, xgb_pred_raw, target)
    results.append({
        "model": "XGBoost",
        "train_time_sec": round(xgb_train_sec, 3),
        "predict_time_ms": round(xgb_pred_ms, 2),
        **{k: round(v, 4) for k, v in xgb_metrics.items()},
    })
    feature_importances["XGBoost"] = _extract_feature_importance(xgb_model, "XGBoost", feature_names)
    joblib.dump(xgb_model, target_dir / "xgboost_model.joblib")

    # 2. CatBoost (Ordered Target Statistics for categoricals + native NaN)
    cb_model = CatBoostRegressor(**configs["CatBoost"])
    t0 = time.perf_counter()
    cb_model.fit(X_train_cb, y_train, cat_features=CATEGORICAL_COLS)
    cb_train_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    cb_pred = cb_model.predict(X_test_cb)
    cb_pred_ms = (time.perf_counter() - t0) * 1000.0
    cb_pred_raw = np.clip(np.expm1(cb_pred), 1.0, None) if target == "price" else np.clip(cb_pred, 0.0, 365.0)
    preds_raw_dict["CatBoost"] = cb_pred_raw
    cb_metrics = compute_metrics(y_test_raw, cb_pred_raw, target)
    results.append({
        "model": "CatBoost",
        "train_time_sec": round(cb_train_sec, 3),
        "predict_time_ms": round(cb_pred_ms, 2),
        **{k: round(v, 4) for k, v in cb_metrics.items()},
    })
    feature_importances["CatBoost"] = _extract_feature_importance(cb_model, "CatBoost", feature_names)
    cb_model.save_model(str(target_dir / "catboost_model.cbm"))

    # 3. LightGBM (Histogram-based speed + native categorical + native NaN)
    lgb_model = lgb.LGBMRegressor(**configs["LightGBM"])
    t0 = time.perf_counter()
    lgb_model.fit(X_train_cat, y_train)
    lgb_train_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    lgb_pred = lgb_model.predict(X_test_cat)
    lgb_pred_ms = (time.perf_counter() - t0) * 1000.0
    lgb_pred_raw = np.clip(np.expm1(lgb_pred), 1.0, None) if target == "price" else np.clip(lgb_pred, 0.0, 365.0)
    preds_raw_dict["LightGBM"] = lgb_pred_raw
    lgb_metrics = compute_metrics(y_test_raw, lgb_pred_raw, target)
    results.append({
        "model": "LightGBM",
        "train_time_sec": round(lgb_train_sec, 3),
        "predict_time_ms": round(lgb_pred_ms, 2),
        **{k: round(v, 4) for k, v in lgb_metrics.items()},
    })
    feature_importances["LightGBM"] = _extract_feature_importance(lgb_model, "LightGBM", feature_names)
    joblib.dump(lgb_model, target_dir / "lightgbm_model.joblib")

    # Ensemble average metrics
    ens_pred_raw = (
        preds_raw_dict["XGBoost"] + preds_raw_dict["CatBoost"] + preds_raw_dict["LightGBM"]
    ) / 3.0
    ens_metrics = compute_metrics(y_test_raw, ens_pred_raw, target)

    # Save test predictions sample (up to 2500 rows for fast UI scatter plotting)
    sample_idx = np.linspace(0, len(y_test_raw) - 1, min(2500, len(y_test_raw)), dtype=int)
    test_sample_df = pd.DataFrame({
        "neighbourhood_group": df_test["neighbourhood_group"].iloc[sample_idx].values,
        "neighbourhood": df_test["neighbourhood"].iloc[sample_idx].values,
        "room_type": df_test["room_type"].iloc[sample_idx].values,
        "actual": np.round(y_test_raw[sample_idx], 2),
        "XGBoost": np.round(preds_raw_dict["XGBoost"][sample_idx], 2),
        "CatBoost": np.round(preds_raw_dict["CatBoost"][sample_idx], 2),
        "LightGBM": np.round(preds_raw_dict["LightGBM"][sample_idx], 2),
        "Ensemble": np.round(ens_pred_raw[sample_idx], 2),
    })
    test_sample_df.to_parquet(target_dir / "test_predictions_sample.parquet", index=False)

    # Diagnostic ablation for XGBoost NaN handling on price task
    ablation = {}
    if target == "price":
        X_train_imp = X_train_cat.copy()
        X_test_imp = X_test_cat.copy()
        for col in ["reviews_per_month", "days_since_last_review", "name_len", "name_word_count"]:
            med = float(X_train_imp[col].median())
            X_train_imp[col] = X_train_imp[col].fillna(med)
            X_test_imp[col] = X_test_imp[col].fillna(med)

        xgb_imp = xgb.XGBRegressor(**configs["XGBoost"])
        t0 = time.perf_counter()
        xgb_imp.fit(X_train_imp, y_train)
        imp_time = time.perf_counter() - t0
        imp_pred_raw = np.clip(np.expm1(xgb_imp.predict(X_test_imp)), 1.0, None)
        imp_metrics = compute_metrics(y_test_raw, imp_pred_raw, target)
        ablation["xgboost_median_imputed"] = {
            "train_time_sec": round(imp_time, 3),
            **{k: round(v, 4) for k, v in imp_metrics.items()},
        }

    summary = {
        "target": target,
        "n_rows_total": int(len(clean_df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "feature_names": feature_names,
        "categories_map": categories_map,
        "results": results,
        "ensemble_metrics": {k: round(v, 4) for k, v in ens_metrics.items()},
        "feature_importances": feature_importances,
        "ablation": ablation,
    }
    with open(target_dir / "benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def build_ui_metadata(raw_df: pd.DataFrame, artifacts_dir: Path = ARTIFACTS_DIR) -> dict:
    """Save neighborhood lookup stats (borough mapping, median coords, median price/avail) for UI."""
    valid = raw_df[raw_df["price"] > 0].copy()
    borough_to_nbh = (
        valid.groupby("neighbourhood_group")["neighbourhood"]
        .unique()
        .apply(lambda arr: sorted(arr.tolist()))
        .to_dict()
    )

    nbh_stats_df = (
        valid.groupby(["neighbourhood_group", "neighbourhood"], as_index=False)
        .agg(
            lat_median=("latitude", "median"),
            lon_median=("longitude", "median"),
            price_median=("price", "median"),
            price_q25=("price", lambda s: float(s.quantile(0.25))),
            price_q75=("price", lambda s: float(s.quantile(0.75))),
            avail_median=("availability_365", "median"),
            listing_count=("id", "count"),
        )
    )
    nbh_stats = {
        row["neighbourhood"]: {
            "neighbourhood_group": row["neighbourhood_group"],
            "lat_median": round(float(row["lat_median"]), 5),
            "lon_median": round(float(row["lon_median"]), 5),
            "price_median": round(float(row["price_median"]), 1),
            "price_q25": round(float(row["price_q25"]), 1),
            "price_q75": round(float(row["price_q75"]), 1),
            "avail_median": round(float(row["avail_median"]), 1),
            "listing_count": int(row["listing_count"]),
        }
        for _, row in nbh_stats_df.iterrows()
    }

    meta = {
        "raw_rows": int(len(raw_df)),
        "raw_cols": int(raw_df.shape[1]),
        "missing_counts": {k: int(v) for k, v in raw_df.isna().sum().items() if v > 0},
        "borough_to_neighbourhoods": borough_to_nbh,
        "neighbourhood_stats": nbh_stats,
        "room_types": sorted(valid["room_type"].unique().tolist()),
    }
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    with open(artifacts_dir / "ui_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


def main() -> None:
    print("Loading raw NYC Airbnb dataset...")
    raw_df = load_raw_data(RAW_DATA_PATH)
    print(f"Loaded {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns.")

    build_ui_metadata(raw_df, ARTIFACTS_DIR)
    for target in ("price", "availability"):
        print(f"\n--- Training & Benchmarking target='{target}' ---")
        summary = train_for_target(raw_df, target=target, artifacts_dir=ARTIFACTS_DIR)
        print(pd.DataFrame(summary["results"]).to_string(index=False))
        print("Ensemble:", summary["ensemble_metrics"])
        if summary["ablation"]:
            print("Ablation:", summary["ablation"])


if __name__ == "__main__":
    main()
