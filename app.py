"""Interactive Streamlit UI for NYC Airbnb Boosting Benchmark (XGBoost, CatBoost, LightGBM)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.features import ARTIFACTS_DIR, RAW_DATA_PATH, load_raw_data
from src.predict import load_target_bundle, load_ui_metadata, predict_single_listing

st.set_page_config(
    page_title="NYC Airbnb Boosting Benchmark",
    page_icon="🗽",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_COLORS = {
    "XGBoost": "#2563EB",
    "CatBoost": "#EA580C",
    "LightGBM": "#059669",
    "Ensemble": "#7C3AED",
}

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .pillar-box {
        border: 1px solid rgba(128,128,128,0.22);
        border-radius: 10px;
        padding: 0.9rem 1rem;
        background: rgba(128,128,128,0.04);
        margin-bottom: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_eda_dataframe() -> pd.DataFrame:
    df = load_raw_data(RAW_DATA_PATH)
    return df


@st.cache_data(show_spinner=False)
def get_nyc_map_sample() -> pd.DataFrame:
    df = get_eda_dataframe()
    valid = df[(df["price"] > 0) & (df["price"] <= 500)]
    return valid.sample(n=min(5000, len(valid)), random_state=42)[
        ["latitude", "longitude", "neighbourhood_group", "neighbourhood", "room_type", "price", "availability_365"]
    ]


def render_sidebar(meta: dict) -> str:
    st.sidebar.title("🗽 NYC Airbnb Boosting")
    st.sidebar.caption(
        f"Veri Seti: **AB_NYC_2019.csv**  \n"
        f"{meta['raw_rows']:,} satır × {meta['raw_cols']} sütun"
    )

    target_label = st.sidebar.radio(
        "Tahmin Görevi Seçin",
        options=[
            "Fiyat Tahmini (Gecelik $)",
            "Müsaitlik / Doluluk Tahmini (365 Gün)",
        ],
        index=0,
    )
    target = "price" if target_label.startswith("Fiyat") else "availability"

    st.sidebar.divider()
    st.sidebar.subheader("3 Boosting Farkı")
    st.sidebar.markdown(
        """
        - **XGBoost:** `reviews_per_month` ve `last_review` alanlarındaki **10.052 eksik değeri (`NaN`)** manuel doldurma olmadan otomatik dallara yönlendirir.
        - **CatBoost:** **221 mahalleyi (`neighbourhood`)** *Ordered Target Statistics* ile veri sızıntısı (leakage) olmadan kodlar.
        - **LightGBM:** Histogram tabanlı bölme ile **~48 bin satırda** saniyeler içinde eğitim hızına ulaşır.
        """
    )
    return target


def render_predictor_tab(target: str, meta: dict, bundle: dict) -> None:
    st.subheader(
        "Canlı İlan Fiyat Tahmini"
        if target == "price"
        else "Canlı Yıllık Müsaitlik & Doluluk Tahmini"
    )
    st.caption(
        "İlan özelliklerini seçin veya yorum alanlarını **NaN (eksik)** bırakarak üç boosting modelinin tepkisini canlı gözlemleyin."
    )

    boroughs = sorted(meta["borough_to_neighbourhoods"].keys())
    nbh_stats = meta["neighbourhood_stats"]

    col_left, col_right = st.columns([1.05, 1.0], gap="large")

    with col_left:
        st.markdown("#### 1. Konum ve İlan Tipi")
        c1, c2 = st.columns(2)
        borough = c1.selectbox(
            "Semt (neighbourhood_group)",
            options=boroughs,
            index=boroughs.index("Manhattan") if "Manhattan" in boroughs else 0,
        )
        nbh_options = meta["borough_to_neighbourhoods"][borough]
        default_nbh = "Midtown" if "Midtown" in nbh_options else nbh_options[0]
        neighbourhood = c2.selectbox(
            "Mahalle (neighbourhood)",
            options=nbh_options,
            index=nbh_options.index(default_nbh),
        )

        # Sync default coordinates when neighborhood changes
        if st.session_state.get("last_nbh") != neighbourhood:
            st.session_state["last_nbh"] = neighbourhood
            st.session_state["input_lat"] = nbh_stats[neighbourhood]["lat_median"]
            st.session_state["input_lon"] = nbh_stats[neighbourhood]["lon_median"]

        c3, c4 = st.columns(2)
        room_type = c3.selectbox("Oda Tipi (room_type)", options=meta["room_types"], index=0)
        minimum_nights = c4.number_input(
            "Min. Konaklama (minimum_nights)", min_value=1, max_value=365, value=3, step=1
        )

        c5, c6 = st.columns(2)
        latitude = c5.number_input(
            "Enlem (latitude)",
            min_value=40.45,
            max_value=40.95,
            value=float(st.session_state["input_lat"]),
            format="%.5f",
            step=0.001,
        )
        longitude = c6.number_input(
            "Boylam (longitude)",
            min_value=-74.30,
            max_value=-73.65,
            value=float(st.session_state["input_lon"]),
            format="%.5f",
            step=0.001,
        )

        c7, c8 = st.columns(2)
        host_listings = c7.number_input(
            "Ev Sahibi İlan Sayısı", min_value=1, max_value=350, value=1, step=1
        )
        listing_name = c8.text_input(
            "İlan Başlığı (opsiyonel)",
            value="Bright & Cozy Loft Near Subway",
        )

    with col_right:
        st.markdown("#### 2. Yorum Geçmişi ve Eksik Değer (NaN) Testi")
        leave_reviews_nan = st.checkbox(
            "Yorum geçmişini eksik (NaN) bırak — XGBoost otomatik NaN yönlendirmesini test et",
            value=False,
        )

        if leave_reviews_nan:
            number_of_reviews = 0
            reviews_per_month = np.nan
            days_since_last_review = np.nan
            st.info(
                "`reviews_per_month = NaN` ve `days_since_last_review = NaN` olarak modellere gönderiliyor (veri setindeki 10.052 eksik satır gibi)."
            )
        else:
            r1, r2, r3 = st.columns(3)
            number_of_reviews = r1.number_input(
                "Yorum Sayısı", min_value=0, max_value=700, value=24, step=1
            )
            reviews_per_month = r2.number_input(
                "Aylık Yorum", min_value=0.0, max_value=60.0, value=1.8, step=0.1
            )
            days_since_last_review = r3.number_input(
                "Son Yorumdan Geçen Gün", min_value=0, max_value=3000, value=30, step=5
            )

        st.markdown("#### 3. Ek Görev Özelliği")
        if target == "price":
            availability_365 = st.slider(
                "Yıllık Müsait Gün (availability_365)",
                min_value=0,
                max_value=365,
                value=int(nbh_stats[neighbourhood]["avail_median"]),
            )
            extra_payload = {"availability_365": availability_365}
        else:
            price_input = st.slider(
                "Gecelik Fiyat ($)",
                min_value=15,
                max_value=1000,
                value=int(min(1000, max(15, nbh_stats[neighbourhood]["price_median"]))),
            )
            extra_payload = {"price": price_input}

    payload = {
        "neighbourhood_group": borough,
        "neighbourhood": neighbourhood,
        "room_type": room_type,
        "latitude": latitude,
        "longitude": longitude,
        "minimum_nights": minimum_nights,
        "number_of_reviews": number_of_reviews,
        "reviews_per_month": reviews_per_month,
        "days_since_last_review": days_since_last_review,
        "calculated_host_listings_count": host_listings,
        "name": listing_name if listing_name.strip() else np.nan,
        **extra_payload,
    }

    preds = predict_single_listing(payload, target=target)
    selected_stats = nbh_stats[neighbourhood]

    st.divider()
    st.markdown("### Tahmin Sonuçları")
    m1, m2, m3, m4 = st.columns(4)

    if target == "price":
        nbh_med = selected_stats["price_median"]
        m1.metric(
            "Ensemble Ortalaması",
            f"${preds['Ensemble']:,.2f}",
            delta=f"{preds['Ensemble'] - nbh_med:+.1f}$ mahalle medyanına göre",
        )
        m2.metric("XGBoost", f"${preds['XGBoost']:,.2f}")
        m3.metric("CatBoost", f"${preds['CatBoost']:,.2f}")
        m4.metric("LightGBM", f"${preds['LightGBM']:,.2f}")
        st.caption(
            f"📍 **{neighbourhood} ({borough})** referansı: "
            f"{selected_stats['listing_count']} ilan · Medyan fiyat **${nbh_med:.0f}** "
            f"(IQR: ${selected_stats['price_q25']:.0f} – ${selected_stats['price_q75']:.0f})"
        )
    else:
        occ_pct = (1.0 - preds["Ensemble"] / 365.0) * 100.0
        nbh_avail = selected_stats["avail_median"]
        m1.metric(
            "Ensemble Müsaitlik",
            f"{preds['Ensemble']:.0f} gün/yıl",
            delta=f"Tahmini Doluluk: %{occ_pct:.1f}",
        )
        m2.metric("XGBoost", f"{preds['XGBoost']:.0f} gün", delta=f"%{ (1 - preds['XGBoost']/365)*100:.1f} dolu")
        m3.metric("CatBoost", f"{preds['CatBoost']:.0f} gün", delta=f"%{ (1 - preds['CatBoost']/365)*100:.1f} dolu")
        m4.metric("LightGBM", f"{preds['LightGBM']:.0f} gün", delta=f"%{ (1 - preds['LightGBM']/365)*100:.1f} dolu")
        st.caption(
            f"📍 **{neighbourhood} ({borough})** referansı: "
            f"{selected_stats['listing_count']} ilan · Medyan müsaitlik **{nbh_avail:.0f} gün/yıl**"
        )

    c_chart, c_map = st.columns([1.15, 1.0], gap="medium")
    with c_chart:
        comp_df = pd.DataFrame(
            {
                "Model": ["XGBoost", "CatBoost", "LightGBM", "Ensemble"],
                "Tahmin": [
                    preds["XGBoost"],
                    preds["CatBoost"],
                    preds["LightGBM"],
                    preds["Ensemble"],
                ],
            }
        )
        fig = px.bar(
            comp_df,
            x="Model",
            y="Tahmin",
            color="Model",
            color_discrete_map=MODEL_COLORS,
            text="Tahmin",
            title="Modeller Arası Tahmin Karşılaştırması",
        )
        ref_val = selected_stats["price_median"] if target == "price" else selected_stats["avail_median"]
        fig.add_hline(
            y=ref_val,
            line_dash="dash",
            line_color="#64748B",
            annotation_text=f"Mahalle Medyanı ({ref_val:.0f})",
        )
        fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig.update_layout(showlegend=False, height=340, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig, width="stretch")

    with c_map:
        nyc_bg = get_nyc_map_sample()
        nbh_points = get_eda_dataframe()
        nbh_points = nbh_points[nbh_points["neighbourhood"] == neighbourhood].head(400)

        map_fig = go.Figure()
        map_fig.add_trace(
            go.Scattergl(
                x=nyc_bg["longitude"],
                y=nyc_bg["latitude"],
                mode="markers",
                name="NYC İlanları",
                marker=dict(size=3.5, color="#64748B", opacity=0.35),
                text=nyc_bg["neighbourhood"] + " (" + nyc_bg["neighbourhood_group"] + ")",
                hovertemplate="%{text}<br>Enlem: %{y:.4f}, Boylam: %{x:.4f}<extra></extra>",
            )
        )
        if not nbh_points.empty:
            map_fig.add_trace(
                go.Scattergl(
                    x=nbh_points["longitude"],
                    y=nbh_points["latitude"],
                    mode="markers",
                    name=f"{neighbourhood} İlanları",
                    marker=dict(size=5.5, color="#38BDF8", opacity=0.75),
                    text=nbh_points["room_type"] + " · $" + nbh_points["price"].astype(str),
                    hovertemplate=f"{neighbourhood}<br>%{{text}}<extra></extra>",
                )
            )
        map_fig.add_trace(
            go.Scatter(
                x=[selected_stats["lon_median"]],
                y=[selected_stats["lat_median"]],
                mode="markers",
                name=f"{neighbourhood} Merkezi",
                marker=dict(size=12, color="#F59E0B", symbol="diamond", line=dict(width=1.5, color="white")),
                hovertemplate=f"{neighbourhood} Merkezi<br>Enlem: %{{y:.5f}}<br>Boylam: %{{x:.5f}}<extra></extra>",
            )
        )
        map_fig.add_trace(
            go.Scatter(
                x=[longitude],
                y=[latitude],
                mode="markers",
                name="Seçilen İlan",
                marker=dict(size=16, color="#F43F5E", symbol="star", line=dict(width=1.5, color="white")),
                hovertemplate="Seçilen İlan<br>Enlem: %{y:.5f}<br>Boylam: %{x:.5f}<extra></extra>",
            )
        )
        map_fig.update_layout(
            title=f"NYC Konum Önizlemesi — {neighbourhood} ({borough})",
            height=340,
            margin=dict(t=45, b=20, l=20, r=20),
            xaxis=dict(title="Boylam", showgrid=False, zeroline=False),
            yaxis=dict(title="Enlem", showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1.31),
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        )
        st.plotly_chart(map_fig, width="stretch")


def render_benchmark_tab(target: str, bundle: dict) -> None:
    summary = bundle["summary"]
    results_df = pd.DataFrame(summary["results"])
    sample_df = bundle["preds_sample"]

    st.subheader("XGBoost vs CatBoost vs LightGBM Performans Kıyaslaması")
    st.caption(
        f"Eğitim: **{summary['n_train']:,}** satır · Test (%20 stratified): **{summary['n_test']:,}** satır · "
        f"Özellik sayısı: **{len(summary['feature_names'])}**"
    )

    best_rmse_row = results_df.loc[results_df["rmse"].idxmin()]
    best_r2_row = results_df.loc[results_df["r2"].idxmax()]
    fastest_row = results_df.loc[results_df["train_time_sec"].idxmin()]

    k1, k2, k3, k4 = st.columns(4)
    unit = "$" if target == "price" else " gün"
    k1.metric("En Düşük RMSE", f"{best_rmse_row['rmse']:.2f}{unit}", delta=best_rmse_row["model"])
    k2.metric("En Yüksek R²", f"{best_r2_row['r2']:.4f}", delta=best_r2_row["model"])
    k3.metric("En Hızlı Eğitim", f"{fastest_row['train_time_sec']:.2f} sn", delta=fastest_row["model"])
    k4.metric(
        "Ensemble RMSE / R²",
        f"{summary['ensemble_metrics']['rmse']:.2f}{unit}",
        delta=f"R² = {summary['ensemble_metrics']['r2']:.4f}",
    )

    st.dataframe(
        results_df.rename(
            columns={
                "model": "Model",
                "train_time_sec": "Eğitim (sn)",
                "predict_time_ms": "Test Tahmin (ms)",
                "rmse": "RMSE",
                "mae": "MAE",
                "r2": "R²",
                "rmsle": "RMSLE",
                "mape": "MAPE (%)",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        fig_err = px.bar(
            results_df.melt(id_vars="model", value_vars=["rmse", "mae"], var_name="Metrik", value_name="Değer"),
            x="Metrik",
            y="Değer",
            color="model",
            barmode="group",
            color_discrete_map=MODEL_COLORS,
            text_auto=".2f",
            title="Hata Metrikleri (RMSE & MAE — Düşük Daha İyi)",
        )
        fig_err.update_layout(height=360, margin=dict(t=45, b=20))
        st.plotly_chart(fig_err, width="stretch")

    with c2:
        fig_speed = px.bar(
            results_df,
            x="model",
            y="train_time_sec",
            color="model",
            color_discrete_map=MODEL_COLORS,
            text="train_time_sec",
            title="48 Bin Satırda Eğitim Süresi (Saniye — Düşük Daha Hızlı)",
        )
        fig_speed.update_traces(texttemplate="%{text:.2f} sn", textposition="outside")
        fig_speed.update_layout(showlegend=False, height=360, margin=dict(t=45, b=20))
        st.plotly_chart(fig_speed, width="stretch")

    # Three Boosting Pillars Explanation + Ablation
    st.markdown("### Boosting Bağlantısı ve Teknik Bulgular")
    p1, p2, p3 = st.columns(3, gap="medium")

    with p1:
        ablation = summary.get("ablation", {}).get("xgboost_median_imputed")
        xgb_row = results_df[results_df["model"] == "XGBoost"].iloc[0]
        ablation_text = ""
        if ablation:
            ablation_text = (
                f"\n\n**Ablasyon (Fiyat):** Native `NaN` RMSE = **{xgb_row['rmse']:.2f}$** "
                f"(R²={xgb_row['r2']:.4f}) vs Medyan Doldurma RMSE = **{ablation['rmse']:.2f}$** "
                f"(R²={ablation['r2']:.4f})."
            )
        st.markdown(
            f"""
            <div class="pillar-box">
            <b>1. XGBoost — Otomatik NaN Yönlendirme</b><br/>
            <code>reviews_per_month</code> ve <code>days_since_last_review</code> sütunlarındaki
            <b>10.052 eksik değeri</b> silmeden/doldurmadan <i>sparsity-aware split finding</i>
            ile en düşük kaybı veren dala yönlendirir.{ablation_text}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with p2:
        cb_row = results_df[results_df["model"] == "CatBoost"].iloc[0]
        st.markdown(
            f"""
            <div class="pillar-box">
            <b>2. CatBoost — Sızıntısız Mahalle Kodlaması</b><br/>
            221 benzersiz <code>neighbourhood</code> kategorisini rastgele permütasyon tabanlı
            <i>Ordered Target Statistics</i> ile kodlayarak hedef sızıntısını (target leakage) önler.
            Test R²: <b>{cb_row['r2']:.4f}</b>, RMSE: <b>{cb_row['rmse']:.2f}{unit}</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with p3:
        lgb_row = results_df[results_df["model"] == "LightGBM"].iloc[0]
        cb_time = float(results_df[results_df["model"] == "CatBoost"]["train_time_sec"].iloc[0])
        xgb_time = float(results_df[results_df["model"] == "XGBoost"]["train_time_sec"].iloc[0])
        speedup_cb = cb_time / max(float(lgb_row["train_time_sec"]), 1e-6)
        speedup_xgb = xgb_time / max(float(lgb_row["train_time_sec"]), 1e-6)
        st.markdown(
            f"""
            <div class="pillar-box">
            <b>3. LightGBM — 48 Bin Satırda Eğitim Hızı</b><br/>
            Histogram tabanlı ağaç büyütme (leaf-wise) ve yerel kategorik bölme ile
            <b>{lgb_row['train_time_sec']:.2f} sn</b> sürede eğitilir
            (CatBoost'tan <b>{speedup_cb:.1f}x</b>, XGBoost'tan <b>{speedup_xgb:.1f}x</b> daha hızlı), Test R²: <b>{lgb_row['r2']:.4f}</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    f1, f2 = st.columns([1.05, 1.0], gap="medium")

    with f1:
        selected_model = st.selectbox(
            "Özellik Önem Dereceleri İçin Model Seçin",
            options=["XGBoost", "CatBoost", "LightGBM"],
            index=0,
        )
        imp_df = pd.DataFrame(summary["feature_importances"][selected_model]).head(12)
        fig_imp = px.bar(
            imp_df.sort_values("importance_pct"),
            x="importance_pct",
            y="feature",
            orientation="h",
            color_discrete_sequence=[MODEL_COLORS[selected_model]],
            text="importance_pct",
            title=f"{selected_model} — En Önemli 12 Özellik (%)",
        )
        fig_imp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_imp.update_layout(height=420, margin=dict(t=45, b=20))
        st.plotly_chart(fig_imp, width="stretch")

    with f2:
        scatter_model = st.selectbox(
            "Gerçek vs Tahmin Saçılımı İçin Model Seçin",
            options=["Ensemble", "XGBoost", "CatBoost", "LightGBM"],
            index=0,
        )
        fig_sc = px.scatter(
            sample_df,
            x="actual",
            y=scatter_model,
            color="room_type",
            opacity=0.45,
            hover_data=["neighbourhood_group", "neighbourhood"],
            title=f"Gerçek vs {scatter_model} Tahmini (Test Örneklemi)",
        )
        max_axis = float(max(sample_df["actual"].max(), sample_df[scatter_model].max()))
        fig_sc.add_trace(
            go.Scatter(
                x=[0, max_axis],
                y=[0, max_axis],
                mode="lines",
                name="İdeal (y = x)",
                line=dict(color="#94A3B8", dash="dash"),
            )
        )
        fig_sc.update_layout(height=420, margin=dict(t=45, b=20))
        st.plotly_chart(fig_sc, width="stretch")


def render_eda_tab(meta: dict) -> None:
    st.subheader("Veri Seti Keşfi (New York City Airbnb Open Data)")
    df = get_eda_dataframe()

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Toplam Satır", f"{len(df):,}")
    s2.metric("Sütun Sayısı", f"{df.shape[1]}")
    s3.metric("Benzersiz Mahalle", f"{df['neighbourhood'].nunique()}")
    s4.metric("Eksik Değer (reviews_per_month)", f"{df['reviews_per_month'].isna().sum():,}")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        miss_df = (
            df.isna().sum()
            .reset_index()
            .rename(columns={"index": "Sütun", 0: "Eksik Sayısı"})
        )
        miss_df = miss_df[miss_df["Eksik Sayısı"] > 0].sort_values("Eksik Sayısı", ascending=False)
        fig_miss = px.bar(
            miss_df,
            x="Sütun",
            y="Eksik Sayısı",
            color="Sütun",
            text="Eksik Sayısı",
            title="Sütunlara Göre Eksik Değer (NaN) Sayısı",
        )
        fig_miss.update_layout(showlegend=False, height=340, margin=dict(t=45, b=20))
        st.plotly_chart(fig_miss, width="stretch")

    with c2:
        filtered_price = df[(df["price"] > 0) & (df["price"] <= 600)]
        fig_box = px.box(
            filtered_price,
            x="neighbourhood_group",
            y="price",
            color="room_type",
            title="Semt ve Oda Tipine Göre Fiyat Dağılımı ($1–$600)",
        )
        fig_box.update_layout(height=340, margin=dict(t=45, b=20))
        st.plotly_chart(fig_box, width="stretch")

    st.markdown("#### NYC İlan Haritası (Örneklem: 5.000 İlan)")
    map_sample = get_nyc_map_sample()
    fig_map = px.scatter(
        map_sample,
        x="longitude",
        y="latitude",
        color="price",
        color_continuous_scale="Turbo",
        hover_name="neighbourhood",
        hover_data=["neighbourhood_group", "room_type", "price", "availability_365"],
        opacity=0.65,
        height=490,
        title="New York City Airbnb Gecelik Fiyat Haritası ($1–$500)",
    )
    fig_map.update_traces(marker=dict(size=4.5))
    fig_map.update_layout(
        margin=dict(t=45, b=20, l=20, r=20),
        xaxis=dict(title="Boylam", showgrid=False, zeroline=False),
        yaxis=dict(title="Enlem", showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1.31),
    )
    st.plotly_chart(fig_map, width="stretch")


@st.cache_data(show_spinner=False)
def get_rubric_benchmark() -> dict | None:
    path = ARTIFACTS_DIR / "rubric_benchmark.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_multifamily_tab() -> None:
    rubric = get_rubric_benchmark()
    if not rubric:
        st.warning("Çoklu algoritma kıyaslama sonuçları bulunamadı (`python -m src.rubric_experiment`).")
        return

    st.subheader("Farklı Algoritma Aileleri (5-Fold CV) ve Hata Analizi")
    st.caption(
        f"Sıfır veri sızıntısı (zero-leakage) · **{rubric['cv_folds']}-Katlı Çapraz Doğrulama** (yalnızca eğitim kümesinde) · "
        f"Eğitim: **{rubric['n_train']:,}** · Test: **{rubric['n_test']:,}** · `RANDOM_STATE = {rubric['random_state']}`"
    )

    res_df = pd.DataFrame(rubric["results"])
    base_rmse = float(res_df[res_df["model"].str.contains("Baseline")]["rmse"].iloc[0])
    best_rmse = float(res_df["rmse"].min())
    best_r2 = float(res_df["r2"].max())
    drop_pct = ((base_rmse - best_rmse) / base_rmse) * 100.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Referans (Baseline) RMSE", f"${base_rmse:.2f}")
    m2.metric("En İyi Test RMSE", f"${best_rmse:.2f}", delta=f"-{drop_pct:.1f}% Baseline'a göre")
    m3.metric("En Yüksek Test R²", f"{best_r2:.4f}")
    m4.metric("Karşılaştırılan Aile", "5 Aile + Baseline")

    st.dataframe(
        res_df.rename(
            columns={
                "model": "Model",
                "family": "Algoritma Ailesi",
                "cv_rmsle_mean": "5-Fold CV RMSLE",
                "cv_rmsle_std": "CV Std",
                "train_time_sec": "Eğitim (sn)",
                "rmse": "Test RMSE ($)",
                "mae": "Test MAE ($)",
                "r2": "Test R²",
                "rmsle": "Test RMSLE",
                "mape": "MAPE (%)",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        fig_rmse = px.bar(
            res_df.sort_values("rmse"),
            x="rmse",
            y="model",
            color="family",
            orientation="h",
            text_auto=".2f",
            title="Algoritma Ailelerine Göre Test RMSE ($) — Düşük Daha İyi",
        )
        fig_rmse.update_layout(height=380, margin=dict(t=45, b=20))
        st.plotly_chart(fig_rmse, width="stretch")

    with c2:
        fig_r2 = px.bar(
            res_df.sort_values("r2"),
            x="r2",
            y="model",
            color="family",
            orientation="h",
            text_auto=".4f",
            title="Algoritma Ailelerine Göre Test R² — Yüksek Daha İyi",
        )
        fig_r2.update_layout(height=380, margin=dict(t=45, b=20))
        st.plotly_chart(fig_r2, width="stretch")

    st.divider()
    st.markdown("### Hata Analizi (Test Seti — Boosting Ensemble)")
    bucket_df = pd.DataFrame(rubric["error_analysis"]["by_bucket"])
    e1, e2 = st.columns([1.0, 1.1], gap="medium")
    with e1:
        fig_b = px.bar(
            bucket_df,
            x="price_bucket",
            y="mae",
            text_auto=".1f",
            color="mae",
            color_continuous_scale="Reds",
            title="Fiyat Segmentine Göre Ortalama Mutlak Hata (MAE $)",
        )
        fig_b.update_layout(height=340, margin=dict(t=45, b=20), showlegend=False)
        st.plotly_chart(fig_b, width="stretch")

    with e2:
        st.markdown("**En Yüksek Hatalı Örnek İlanlar (Eksik & Fazla Tahmin)**")
        worst_u = pd.DataFrame(rubric["error_analysis"]["worst_underpredicted"][:3])
        worst_u.insert(0, "Tür", "Eksik Tahmin")
        worst_o = pd.DataFrame(rubric["error_analysis"]["worst_overpredicted"][:3])
        worst_o.insert(0, "Tür", "Fazla Tahmin")
        worst_all = pd.concat([worst_u, worst_o], ignore_index=True)[
            ["Tür", "name", "neighbourhood", "room_type", "price", "predicted", "error"]
        ].rename(
            columns={
                "name": "İlan Başlığı",
                "neighbourhood": "Mahalle",
                "room_type": "Oda Tipi",
                "price": "Gerçek ($)",
                "predicted": "Tahmin ($)",
                "error": "Fark ($)",
            }
        )
        st.dataframe(worst_all, width="stretch", hide_index=True)


def main() -> None:
    meta = load_ui_metadata()
    target = render_sidebar(meta)
    bundle = load_target_bundle(target)

    st.title("NYC Airbnb Fiyat & Müsaitlik Tahmini — Model Kıyaslama")
    tab_pred, tab_bench, tab_multi, tab_eda = st.tabs(
        [
            "🔮 Canlı Tahmin",
            "📊 Boosting Kıyaslama",
            "🔬 Çoklu Aile (5-Fold CV) & Hata Analizi",
            "🗺️ Veri Seti & Keşif (EDA)",
        ]
    )

    with tab_pred:
        render_predictor_tab(target, meta, bundle)
    with tab_bench:
        render_benchmark_tab(target, bundle)
    with tab_multi:
        render_multifamily_tab()
    with tab_eda:
        render_eda_tab(meta)


if __name__ == "__main__":
    main()
