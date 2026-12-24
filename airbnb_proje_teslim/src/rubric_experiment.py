"""Rubric-compliant multi-family ML benchmark, 5-fold CV, hyperparameter tuning, and error analysis.

Ensures strict zero-leakage:
- 80/20 stratified train/test split with fixed RANDOM_STATE = 42.
- All preprocessing (imputation, StandardScaler, OneHotEncoder) is fit ONLY inside
  training folds via scikit-learn Pipeline / ColumnTransformer.
- Hyperparameter selection uses 5-fold Cross-Validation on X_train ONLY.
- X_test is touched once at the very end for final unbiased evaluation & error analysis.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    ARTIFACTS_DIR,
    CATEGORICAL_COLS,
    PROJECT_ROOT,
    RAW_DATA_PATH,
    build_categories_map,
    format_for_tree_lib,
    load_raw_data,
    prepare_dataset,
)
from src.train import compute_metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
FIGURES_DIR = PROJECT_ROOT / "rapor" / "figures"


def _make_sklearn_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Zero-leakage preprocessor for linear, distance-based, and neural models."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def _cv_rmse_log(estimator, X_tr: pd.DataFrame, y_tr: pd.Series, cv: KFold) -> tuple[float, float]:
    """Return (mean_cv_rmsle, std_cv_rmsle) on log1p(price) target."""
    scores = -cross_val_score(
        estimator,
        X_tr,
        y_tr,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    return float(np.mean(scores)), float(np.std(scores))


def _manual_cv_boosting(
    model_builder,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    cv: KFold,
    is_catboost: bool = False,
) -> tuple[float, float]:
    """Run 5-fold CV for boosting models with native NaN and native categoricals."""
    fold_scores = []
    for tr_idx, val_idx in cv.split(X_tr):
        X_f_tr = X_tr.iloc[tr_idx]
        y_f_tr = y_tr.iloc[tr_idx]
        X_f_val = X_tr.iloc[val_idx]
        y_f_val = y_tr.iloc[val_idx]

        cat_map = build_categories_map(X_f_tr, CATEGORICAL_COLS)
        mode = "str" if is_catboost else "categorical"
        X_f_tr_fmt = format_for_tree_lib(X_f_tr, CATEGORICAL_COLS, cat_map, mode=mode)
        X_f_val_fmt = format_for_tree_lib(X_f_val, CATEGORICAL_COLS, cat_map, mode=mode)

        model = model_builder()
        if is_catboost:
            model.fit(X_f_tr_fmt, y_f_tr, cat_features=CATEGORICAL_COLS)
        else:
            model.fit(X_f_tr_fmt, y_f_tr)

        preds = model.predict(X_f_val_fmt)
        fold_rmse = float(np.sqrt(mean_squared_error(y_f_val, preds)))
        fold_scores.append(fold_rmse)

    return float(np.mean(fold_scores)), float(np.std(fold_scores))


def run_rubric_experiment() -> dict:
    """Execute full multi-family benchmark, CV tuning, error analysis, and save results + figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading dataset...")
    raw_df = load_raw_data(RAW_DATA_PATH)
    X, y, clean_df = prepare_dataset(raw_df, target="price", max_price=1000.0)

    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X,
        y,
        clean_df,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=clean_df["neighbourhood_group"],
    )
    y_test_raw = np.expm1(y_test.to_numpy())
    num_cols = [c for c in X_train.columns if c not in CATEGORICAL_COLS]

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # ------------------------------------------------------------------
    # 2. Hyperparameter Tuning via 5-Fold CV (Strictly on X_train!)
    # ------------------------------------------------------------------
    print("2. Running 5-fold CV hyperparameter tuning on X_train...")
    tuning_logs: dict[str, list[dict]] = {}

    # 2a. Ridge (Linear family)
    ridge_grid = [0.1, 1.0, 10.0, 50.0, 100.0]
    ridge_log = []
    for alpha in ridge_grid:
        pipe = Pipeline([
            ("prep", _make_sklearn_preprocessor(num_cols, CATEGORICAL_COLS)),
            ("model", Ridge(alpha=alpha, random_state=RANDOM_STATE)),
        ])
        mean_s, std_s = _cv_rmse_log(pipe, X_train, y_train, cv)
        ridge_log.append({"param": f"alpha={alpha}", "value": alpha, "cv_rmsle": round(mean_s, 4), "cv_std": round(std_s, 4)})
    tuning_logs["Ridge"] = ridge_log
    best_alpha = min(ridge_log, key=lambda d: d["cv_rmsle"])["value"]
    print(f"   Best Ridge alpha={best_alpha}")

    # 2b. kNN (Distance-based family) — subsample 15k for fast CV tuning, then full train
    knn_grid = [5, 15, 30, 50]
    knn_log = []
    rng = np.random.RandomState(RANDOM_STATE)
    sub_idx = rng.choice(len(X_train), size=min(15000, len(X_train)), replace=False)
    X_tr_sub, y_tr_sub = X_train.iloc[sub_idx], y_train.iloc[sub_idx]
    for k in knn_grid:
        pipe = Pipeline([
            ("prep", _make_sklearn_preprocessor(num_cols, CATEGORICAL_COLS)),
            ("model", KNeighborsRegressor(n_neighbors=k, weights="distance", n_jobs=-1)),
        ])
        mean_s, std_s = _cv_rmse_log(pipe, X_tr_sub, y_tr_sub, cv)
        knn_log.append({"param": f"k={k}", "value": k, "cv_rmsle": round(mean_s, 4), "cv_std": round(std_s, 4)})
    tuning_logs["kNN"] = knn_log
    best_k = int(min(knn_log, key=lambda d: d["cv_rmsle"])["value"])
    print(f"   Best kNN k={best_k}")

    # 2c. LightGBM num_leaves sensitivity (5-fold CV on full X_train)
    lgb_grid = [15, 31, 63, 127]
    lgb_log = []
    for nl in lgb_grid:
        mean_s, std_s = _manual_cv_boosting(
            lambda nl=nl: lgb.LGBMRegressor(
                n_estimators=250,
                learning_rate=0.07,
                num_leaves=nl,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.85,
                min_child_samples=25,
                reg_lambda=2.0,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                verbose=-1,
            ),
            X_train,
            y_train,
            cv,
            is_catboost=False,
        )
        lgb_log.append({"param": f"num_leaves={nl}", "value": nl, "cv_rmsle": round(mean_s, 4), "cv_std": round(std_s, 4)})
    tuning_logs["LightGBM"] = lgb_log
    best_num_leaves = int(min(lgb_log, key=lambda d: d["cv_rmsle"])["value"])
    print(f"   Best LightGBM num_leaves={best_num_leaves}", flush=True)

    # ------------------------------------------------------------------
    # 3. Evaluate All 8 Models (Baseline + 5 Distinct Families)
    # ------------------------------------------------------------------
    print("3. Evaluating Baseline + 5 Distinct Algorithm Families (5-fold CV + Test)...")
    results = []
    test_preds: dict[str, np.ndarray] = {}

    # 3.1 Baseline: DummyRegressor (Mean of log1p(price))
    dummy = DummyRegressor(strategy="mean")
    cv_m, cv_s = _cv_rmse_log(dummy, X_train, y_train, cv)
    t0 = time.perf_counter()
    dummy.fit(X_train, y_train)
    tr_sec = time.perf_counter() - t0
    pred_raw = np.clip(np.expm1(dummy.predict(X_test)), 1.0, None)
    test_preds["Baseline (Dummy)"] = pred_raw
    m = compute_metrics(y_test_raw, pred_raw, "price")
    results.append({
        "model": "Baseline (Dummy)",
        "family": "Referans (Baseline)",
        "cv_rmsle_mean": round(cv_m, 4),
        "cv_rmsle_std": round(cv_s, 4),
        "train_time_sec": round(tr_sec, 3),
        **{k: round(v, 4) for k, v in m.items()},
    })

    # 3.2 Ridge Regression (Linear Family)
    ridge_pipe = Pipeline([
        ("prep", _make_sklearn_preprocessor(num_cols, CATEGORICAL_COLS)),
        ("model", Ridge(alpha=best_alpha, random_state=RANDOM_STATE)),
    ])
    cv_m, cv_s = _cv_rmse_log(ridge_pipe, X_train, y_train, cv)
    t0 = time.perf_counter()
    ridge_pipe.fit(X_train, y_train)
    tr_sec = time.perf_counter() - t0
    pred_raw = np.clip(np.expm1(ridge_pipe.predict(X_test)), 1.0, None)
    test_preds["Ridge"] = pred_raw
    m = compute_metrics(y_test_raw, pred_raw, "price")
    results.append({
        "model": f"Ridge (alpha={best_alpha})",
        "family": "Doğrusal (Linear)",
        "cv_rmsle_mean": round(cv_m, 4),
        "cv_rmsle_std": round(cv_s, 4),
        "train_time_sec": round(tr_sec, 3),
        **{k: round(v, 4) for k, v in m.items()},
    })

    # 3.3 k-Nearest Neighbors (Distance-based Family)
    knn_pipe = Pipeline([
        ("prep", _make_sklearn_preprocessor(num_cols, CATEGORICAL_COLS)),
        ("model", KNeighborsRegressor(n_neighbors=best_k, weights="distance", n_jobs=-1)),
    ])
    cv_m = [d["cv_rmsle"] for d in knn_log if d["value"] == best_k][0]
    cv_s = [d["cv_std"] for d in knn_log if d["value"] == best_k][0]
    t0 = time.perf_counter()
    knn_pipe.fit(X_train, y_train)
    tr_sec = time.perf_counter() - t0
    pred_raw = np.clip(np.expm1(knn_pipe.predict(X_test)), 1.0, None)
    test_preds["kNN"] = pred_raw
    m = compute_metrics(y_test_raw, pred_raw, "price")
    results.append({
        "model": f"kNN (k={best_k})",
        "family": "Mesafe Tabanlı (Instance)",
        "cv_rmsle_mean": round(cv_m, 4),
        "cv_rmsle_std": round(cv_s, 4),
        "train_time_sec": round(tr_sec, 3),
        **{k: round(v, 4) for k, v in m.items()},
    })

    # 3.4 MLPRegressor (Neural Network Family)
    mlp_pipe = Pipeline([
        ("prep", _make_sklearn_preprocessor(num_cols, CATEGORICAL_COLS)),
        ("model", MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=0.01,
            max_iter=40,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=RANDOM_STATE,
        )),
    ])
    cv_m, cv_s = _cv_rmse_log(mlp_pipe, X_train, y_train, cv)
    t0 = time.perf_counter()
    mlp_pipe.fit(X_train, y_train)
    tr_sec = time.perf_counter() - t0
    pred_raw = np.clip(np.expm1(mlp_pipe.predict(X_test)), 1.0, None)
    test_preds["MLP"] = pred_raw
    m = compute_metrics(y_test_raw, pred_raw, "price")
    results.append({
        "model": "MLP (64,32)",
        "family": "Yapay Sinir Ağı (Neural)",
        "cv_rmsle_mean": round(cv_m, 4),
        "cv_rmsle_std": round(cv_s, 4),
        "train_time_sec": round(tr_sec, 3),
        **{k: round(v, 4) for k, v in m.items()},
    })

    # 3.5 RandomForestRegressor (Bagging Tree Ensemble Family)
    rf_pipe = Pipeline([
        ("prep", _make_sklearn_preprocessor(num_cols, CATEGORICAL_COLS)),
        ("model", RandomForestRegressor(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=5,
            max_features=0.5,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )),
    ])
    cv_m, cv_s = _cv_rmse_log(rf_pipe, X_train, y_train, cv)
    t0 = time.perf_counter()
    rf_pipe.fit(X_train, y_train)
    tr_sec = time.perf_counter() - t0
    pred_raw = np.clip(np.expm1(rf_pipe.predict(X_test)), 1.0, None)
    test_preds["Random Forest"] = pred_raw
    m = compute_metrics(y_test_raw, pred_raw, "price")
    results.append({
        "model": "Random Forest",
        "family": "Bagging (Ağaç Topluluğu)",
        "cv_rmsle_mean": round(cv_m, 4),
        "cv_rmsle_std": round(cv_s, 4),
        "train_time_sec": round(tr_sec, 3),
        **{k: round(v, 4) for k, v in m.items()},
    })

    # 3.6 Boosting Family (XGBoost, CatBoost, LightGBM) with 5-fold CV
    cat_map_full = build_categories_map(X_train, CATEGORICAL_COLS)
    X_tr_cat = format_for_tree_lib(X_train, CATEGORICAL_COLS, cat_map_full, mode="categorical")
    X_te_cat = format_for_tree_lib(X_test, CATEGORICAL_COLS, cat_map_full, mode="categorical")
    X_tr_cb = format_for_tree_lib(X_train, CATEGORICAL_COLS, cat_map_full, mode="str")
    X_te_cb = format_for_tree_lib(X_test, CATEGORICAL_COLS, cat_map_full, mode="str")

    # XGBoost
    xgb_builder = lambda: xgb.XGBRegressor(
        n_estimators=250, learning_rate=0.07, max_depth=6, subsample=0.85,
        colsample_bytree=0.85, min_child_weight=5, reg_lambda=2.0,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
        n_jobs=-1, random_state=RANDOM_STATE,
    )
    cv_m, cv_s = _manual_cv_boosting(xgb_builder, X_train, y_train, cv, is_catboost=False)
    xgb_m = xgb_builder()
    t0 = time.perf_counter()
    xgb_m.fit(X_tr_cat, y_train)
    tr_sec = time.perf_counter() - t0
    pred_raw = np.clip(np.expm1(xgb_m.predict(X_te_cat)), 1.0, None)
    test_preds["XGBoost"] = pred_raw
    m = compute_metrics(y_test_raw, pred_raw, "price")
    results.append({
        "model": "XGBoost",
        "family": "Gradient Boosting",
        "cv_rmsle_mean": round(cv_m, 4),
        "cv_rmsle_std": round(cv_s, 4),
        "train_time_sec": round(tr_sec, 3),
        **{k: round(v, 4) for k, v in m.items()},
    })

    # CatBoost
    cb_builder = lambda: CatBoostRegressor(
        iterations=350, learning_rate=0.08, depth=6, l2_leaf_reg=4.0,
        loss_function="RMSE", random_seed=RANDOM_STATE, thread_count=-1, verbose=0,
    )
    cv_m, cv_s = _manual_cv_boosting(cb_builder, X_train, y_train, cv, is_catboost=True)
    cb_m = cb_builder()
    t0 = time.perf_counter()
    cb_m.fit(X_tr_cb, y_train, cat_features=CATEGORICAL_COLS)
    tr_sec = time.perf_counter() - t0
    pred_raw = np.clip(np.expm1(cb_m.predict(X_te_cb)), 1.0, None)
    test_preds["CatBoost"] = pred_raw
    m = compute_metrics(y_test_raw, pred_raw, "price")
    results.append({
        "model": "CatBoost",
        "family": "Gradient Boosting",
        "cv_rmsle_mean": round(cv_m, 4),
        "cv_rmsle_std": round(cv_s, 4),
        "train_time_sec": round(tr_sec, 3),
        **{k: round(v, 4) for k, v in m.items()},
    })

    # LightGBM (with CV-selected num_leaves)
    lgb_builder = lambda: lgb.LGBMRegressor(
        n_estimators=250, learning_rate=0.07, num_leaves=best_num_leaves,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
        min_child_samples=25, reg_lambda=2.0, n_jobs=-1,
        random_state=RANDOM_STATE, verbose=-1,
    )
    cv_m = [d["cv_rmsle"] for d in lgb_log if d["value"] == best_num_leaves][0]
    cv_s = [d["cv_std"] for d in lgb_log if d["value"] == best_num_leaves][0]
    lgb_m = lgb_builder()
    t0 = time.perf_counter()
    lgb_m.fit(X_tr_cat, y_train)
    tr_sec = time.perf_counter() - t0
    pred_raw = np.clip(np.expm1(lgb_m.predict(X_te_cat)), 1.0, None)
    test_preds["LightGBM"] = pred_raw
    m = compute_metrics(y_test_raw, pred_raw, "price")
    results.append({
        "model": f"LightGBM (leaves={best_num_leaves})",
        "family": "Gradient Boosting",
        "cv_rmsle_mean": round(cv_m, 4),
        "cv_rmsle_std": round(cv_s, 4),
        "train_time_sec": round(tr_sec, 3),
        **{k: round(v, 4) for k, v in m.items()},
    })

    # Boosting Ensemble (XGB + CB + LGB)
    ens_raw = (test_preds["XGBoost"] + test_preds["CatBoost"] + test_preds["LightGBM"]) / 3.0
    test_preds["Boosting Ensemble"] = ens_raw
    ens_m = compute_metrics(y_test_raw, ens_raw, "price")
    results.append({
        "model": "Boosting Ensemble",
        "family": "Topluluk (Ensemble)",
        "cv_rmsle_mean": None,
        "cv_rmsle_std": None,
        "train_time_sec": None,
        **{k: round(v, 4) for k, v in ens_m.items()},
    })

    results_df = pd.DataFrame(results)
    print("\n=== MULTI-FAMILY BENCHMARK RESULTS ===")
    print(results_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 4. Detailed Error Analysis on Test Set (using Boosting Ensemble)
    # ------------------------------------------------------------------
    print("\n4. Running Error Analysis on Test Set...")
    err_df = df_test[[
        "name", "neighbourhood_group", "neighbourhood", "room_type",
        "price", "minimum_nights", "number_of_reviews", "reviews_per_month",
        "availability_365", "calculated_host_listings_count"
    ]].copy()
    err_df["predicted"] = np.round(ens_raw, 2)
    err_df["error"] = err_df["predicted"] - err_df["price"]
    err_df["abs_error"] = np.abs(err_df["error"])
    err_df["pct_error"] = (err_df["abs_error"] / err_df["price"]) * 100.0
    err_df["price_bucket"] = pd.cut(
        err_df["price"],
        bins=[0, 75, 150, 300, 1000],
        labels=["$1-$75 (Ekonomik)", "$76-$150 (Orta)", "$151-$300 (Üst)", "$301-$1000 (Lüks)"],
    )

    by_bucket = (
        err_df.groupby("price_bucket", observed=False)
        .agg(
            count=("price", "count"),
            mean_actual=("price", "mean"),
            mean_pred=("predicted", "mean"),
            mae=("abs_error", "mean"),
            bias=("error", "mean"),
        )
        .reset_index()
    )
    by_borough = (
        err_df.groupby("neighbourhood_group")
        .agg(
            count=("price", "count"),
            mean_actual=("price", "mean"),
            mae=("abs_error", "mean"),
            rmse=("error", lambda s: float(np.sqrt(np.mean(s**2)))),
        )
        .reset_index()
        .sort_values("mae", ascending=False)
    )
    by_room = (
        err_df.groupby("room_type")
        .agg(
            count=("price", "count"),
            mean_actual=("price", "mean"),
            mae=("abs_error", "mean"),
            rmse=("error", lambda s: float(np.sqrt(np.mean(s**2)))),
        )
        .reset_index()
        .sort_values("mae", ascending=False)
    )

    worst_under = err_df.sort_values("error", ascending=True).head(5)   # Predicted much lower than actual
    worst_over = err_df.sort_values("error", ascending=False).head(5)   # Predicted much higher than actual

    # ------------------------------------------------------------------
    # 5. Generate High-Resolution Figures for the PDF Report
    # ------------------------------------------------------------------
    print("5. Generating high-resolution figures in rapor/figures/ ...")
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # Figure 1: EDA (Price distribution + Log1p + Missing values)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    sns.histplot(clean_df["price"], bins=45, kde=True, ax=axes[0], color="#2563EB")
    axes[0].set_title("Ham Fiyat Dağılımı ($1–$1000)")
    axes[0].set_xlabel("Gecelik Fiyat ($)")
    axes[0].set_ylabel("İlan Sayısı")

    sns.histplot(np.log1p(clean_df["price"]), bins=40, kde=True, ax=axes[1], color="#059669")
    axes[1].set_title("Log Dönüşümlü Fiyat (log1p)")
    axes[1].set_xlabel("log1p(Fiyat)")
    axes[1].set_ylabel("")

    sns.boxplot(data=clean_df[clean_df["price"] <= 500], x="neighbourhood_group", y="price", hue="room_type", ax=axes[2])
    axes[2].set_title("Semt ve Oda Tipine Göre Fiyat")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("Fiyat ($)")
    axes[2].tick_params(axis="x", rotation=20)
    axes[2].legend(title="Oda Tipi", fontsize=8, title_fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_eda.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure 2: Multi-family Comparison (RMSE & R² vs Baseline)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    plot_df = results_df.sort_values("rmse", ascending=True)
    colors = [
        "#7C3AED" if "Ensemble" in m else ("#94A3B8" if "Baseline" in m else ("#059669" if f == "Gradient Boosting" else "#2563EB"))
        for m, f in zip(plot_df["model"], plot_df["family"])
    ]
    axes[0].barh(plot_df["model"], plot_df["rmse"], color=colors)
    axes[0].set_title("Test Seti RMSE ($) — Düşük Daha İyi")
    axes[0].set_xlabel("RMSE ($)")
    for idx, val in enumerate(plot_df["rmse"]):
        axes[0].text(val + 1.2, idx, f"${val:.2f}", va="center", fontsize=8.5)
    axes[0].set_xlim(0, plot_df["rmse"].max() * 1.18)

    plot_r2 = results_df.sort_values("r2", ascending=True)
    colors_r2 = [
        "#7C3AED" if "Ensemble" in m else ("#94A3B8" if "Baseline" in m else ("#059669" if f == "Gradient Boosting" else "#2563EB"))
        for m, f in zip(plot_r2["model"], plot_r2["family"])
    ]
    axes[1].barh(plot_r2["model"], plot_r2["r2"], color=colors_r2)
    axes[1].set_title("Test Seti R² — Yüksek Daha İyi")
    axes[1].set_xlabel("R² Skoru")
    for idx, val in enumerate(plot_r2["r2"]):
        axes[1].text(max(val, 0) + 0.01, idx, f"{val:.4f}", va="center", fontsize=8.5)
    axes[1].set_xlim(-0.08, 0.56)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_model_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure 3: Hyperparameter Sensitivity (5-Fold CV on X_train)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    r_df = pd.DataFrame(ridge_log)
    axes[0].plot(r_df["value"], r_df["cv_rmsle"], marker="o", color="#2563EB", linewidth=2)
    axes[0].set_xscale("log")
    axes[0].set_title("Ridge: alpha Duyarlılığı (5-Fold CV)")
    axes[0].set_xlabel("alpha (log ölçek)")
    axes[0].set_ylabel("CV RMSLE")

    k_df = pd.DataFrame(knn_log)
    axes[1].plot(k_df["value"], k_df["cv_rmsle"], marker="s", color="#EA580C", linewidth=2)
    axes[1].set_title("kNN: Komşu Sayısı k (5-Fold CV)")
    axes[1].set_xlabel("n_neighbors (k)")
    axes[1].set_ylabel("CV RMSLE")

    l_df = pd.DataFrame(lgb_log)
    axes[2].plot(l_df["value"], l_df["cv_rmsle"], marker="^", color="#059669", linewidth=2)
    axes[2].set_title("LightGBM: num_leaves (5-Fold CV)")
    axes[2].set_xlabel("num_leaves")
    axes[2].set_ylabel("CV RMSLE")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_hyperparameter_cv.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure 4: Error Analysis (Residuals by Price Bucket + Actual vs Predicted)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4))
    sample_err = err_df.sample(n=min(2500, len(err_df)), random_state=RANDOM_STATE)
    sns.scatterplot(
        data=sample_err, x="price", y="predicted", hue="room_type",
        alpha=0.45, s=22, ax=axes[0]
    )
    axes[0].plot([0, 1000], [0, 1000], "k--", linewidth=1.2, label="İdeal (y = x)")
    axes[0].set_title("Gerçek vs Ensemble Tahmin (Test Seti)")
    axes[0].set_xlabel("Gerçek Fiyat ($)")
    axes[0].set_ylabel("Tahmin Edilen Fiyat ($)")
    axes[0].legend(fontsize=8)

    sns.barplot(data=by_bucket, x="price_bucket", y="mae", palette="Reds", ax=axes[1])
    axes[1].set_title("Fiyat Segmentine Göre Ortalama Mutlak Hata (MAE)")
    axes[1].set_xlabel("Fiyat Segmenti")
    axes[1].set_ylabel("MAE ($)")
    axes[1].tick_params(axis="x", rotation=15)
    for idx, row in by_bucket.iterrows():
        axes[1].text(idx, row["mae"] + 4, f"${row['mae']:.1f}\n(n={int(row['count'])})", ha="center", fontsize=8.5)
    axes[1].set_ylim(0, by_bucket["mae"].max() * 1.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_error_analysis.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Save structured JSON artifact for both PDF report and Streamlit UI
    payload = {
        "random_state": RANDOM_STATE,
        "n_rows_raw": int(len(raw_df)),
        "n_rows_clean": int(len(clean_df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "cv_folds": 5,
        "results": results,
        "tuning_logs": tuning_logs,
        "error_analysis": {
            "by_bucket": by_bucket.to_dict(orient="records"),
            "by_borough": by_borough.to_dict(orient="records"),
            "by_room": by_room.to_dict(orient="records"),
            "worst_underpredicted": worst_under[
                ["name", "neighbourhood_group", "neighbourhood", "room_type", "price", "predicted", "error", "number_of_reviews", "minimum_nights"]
            ].to_dict(orient="records"),
            "worst_overpredicted": worst_over[
                ["name", "neighbourhood_group", "neighbourhood", "room_type", "price", "predicted", "error", "number_of_reviews", "minimum_nights"]
            ].to_dict(orient="records"),
        },
    }
    out_json = ARTIFACTS_DIR / "rubric_benchmark.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nSaved rubric benchmark to {out_json} and figures to {FIGURES_DIR}")
    return payload


if __name__ == "__main__":
    run_rubric_experiment()
