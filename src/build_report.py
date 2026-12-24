"""Generate a classic academic Turkish PDF report (rapor/proje_raporu.pdf)."""

from __future__ import annotations

import json
from pathlib import Path

from weasyprint import HTML

from src.features import ARTIFACTS_DIR, PROJECT_ROOT

RAPOR_DIR = PROJECT_ROOT / "rapor"
FIGURES_DIR = RAPOR_DIR / "figures"


def build_pdf_report() -> Path:
    with open(ARTIFACTS_DIR / "rubric_benchmark.json", "r", encoding="utf-8") as f:
        rubric = json.load(f)
    with open(ARTIFACTS_DIR / "price" / "benchmark_summary.json", "r", encoding="utf-8") as f:
        price_sum = json.load(f)
    with open(ARTIFACTS_DIR / "availability" / "benchmark_summary.json", "r", encoding="utf-8") as f:
        avail_sum = json.load(f)

    # Multi-family Results Table Rows
    res_rows = ""
    for r in rubric["results"]:
        is_best = "Ensemble" in r["model"]
        is_base = "Baseline" in r["model"]
        tr_cls = ' class="best-row"' if is_best else (' class="base-row"' if is_base else "")
        cv_str = f"{r['cv_rmsle_mean']:.4f} ± {r['cv_rmsle_std']:.4f}" if r["cv_rmsle_mean"] is not None else "—"
        t_str = f"{r['train_time_sec']:.2f} sn" if r["train_time_sec"] is not None else "—"
        res_rows += f"""
        <tr{tr_cls}>
            <td>{r['model']}</td>
            <td>{r['family']}</td>
            <td class="num">{cv_str}</td>
            <td class="num">${r['rmse']:.2f}</td>
            <td class="num">${r['mae']:.2f}</td>
            <td class="num">{r['r2']:.4f}</td>
            <td class="num">{r['rmsle']:.4f}</td>
            <td class="num">%{r['mape']:.1f}</td>
            <td class="num">{t_str}</td>
        </tr>
        """

    # Error Analysis by Price Bucket Rows
    bucket_rows = ""
    for b in rubric["error_analysis"]["by_bucket"]:
        bucket_rows += f"""
        <tr>
            <td>{b['price_bucket']}</td>
            <td class="num">{int(b['count']):,}</td>
            <td class="num">${b['mean_actual']:.1f}</td>
            <td class="num">${b['mean_pred']:.1f}</td>
            <td class="num">${b['mae']:.1f}</td>
            <td class="num">{b['bias']:+.1f}$</td>
        </tr>
        """

    # Worst Error Examples Table (3 under-predicted + 3 over-predicted)
    worst_rows = ""
    for item in rubric["error_analysis"]["worst_underpredicted"][:3]:
        title = str(item["name"])[:40] + ("..." if len(str(item["name"])) > 40 else "")
        worst_rows += f"""
        <tr>
            <td>Eksik Tahmin</td>
            <td>{title}</td>
            <td>{item['neighbourhood']} ({item['neighbourhood_group']})</td>
            <td>{item['room_type']}</td>
            <td class="num">${item['price']:.0f}</td>
            <td class="num">${item['predicted']:.0f}</td>
            <td class="num">{item['error']:+.0f}$</td>
        </tr>
        """
    for item in rubric["error_analysis"]["worst_overpredicted"][:3]:
        title = str(item["name"])[:40] + ("..." if len(str(item["name"])) > 40 else "")
        worst_rows += f"""
        <tr>
            <td>Fazla Tahmin</td>
            <td>{title}</td>
            <td>{item['neighbourhood']} ({item['neighbourhood_group']})</td>
            <td>{item['room_type']}</td>
            <td class="num">${item['price']:.0f}</td>
            <td class="num">${item['predicted']:.0f}</td>
            <td class="num">{item['error']:+.0f}$</td>
        </tr>
        """

    base_row = next(r for r in rubric["results"] if "Baseline" in r["model"])
    ridge_row = next(r for r in rubric["results"] if "Ridge" in r["model"])
    knn_row = next(r for r in rubric["results"] if "kNN" in r["model"])
    mlp_row = next(r for r in rubric["results"] if "MLP" in r["model"])
    rf_row = next(r for r in rubric["results"] if "Random Forest" in r["model"])
    ens_row = next(r for r in rubric["results"] if "Ensemble" in r["model"])

    rmse_drop_pct = ((base_row["rmse"] - ens_row["rmse"]) / base_row["rmse"]) * 100.0
    ablation = price_sum.get("ablation", {}).get("xgboost_median_imputed", {})
    xgb_price = next(r for r in price_sum["results"] if r["model"] == "XGBoost")
    cb_price = next(r for r in price_sum["results"] if r["model"] == "CatBoost")
    avail_ens = avail_sum["ensemble_metrics"]

    fig1 = (FIGURES_DIR / "fig1_eda.png").resolve().as_uri()
    fig2 = (FIGURES_DIR / "fig2_model_comparison.png").resolve().as_uri()
    fig3 = (FIGURES_DIR / "fig3_hyperparameter_cv.png").resolve().as_uri()
    fig4 = (FIGURES_DIR / "fig4_error_analysis.png").resolve().as_uri()

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<title>Veri Madenciliğine Giriş — Proje Raporu</title>
<style>
  @page {{
    size: A4;
    margin: 22mm 20mm 22mm 20mm;
    @top-right {{
      content: "NYC Airbnb Fiyat ve Doluluk Tahmini";
      font-family: "DejaVu Serif", Georgia, serif;
      font-size: 8pt;
      color: #6B655E;
    }}
    @bottom-center {{
      content: "— " counter(page) " —";
      font-family: "DejaVu Serif", Georgia, serif;
      font-size: 9pt;
      color: #4A4540;
    }}
  }}
  @page :first {{
    @top-right {{ content: none; }}
  }}
  body {{
    font-family: "DejaVu Serif", Georgia, "Times New Roman", serif;
    font-size: 9.8pt;
    line-height: 1.56;
    color: #22201E;
  }}
  .title-block {{
    text-align: center;
    padding-bottom: 14px;
    margin-bottom: 18px;
    border-bottom: 1.5px solid #22201E;
  }}
  .course-name {{
    font-size: 9.5pt;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    color: #6B1D2F;
    margin-bottom: 8px;
  }}
  h1 {{
    font-size: 16.5pt;
    font-weight: 700;
    color: #161412;
    margin: 4px 0 10px 0;
    line-height: 1.3;
  }}
  .author-info {{
    font-size: 9.3pt;
    color: #4A4540;
    margin-top: 6px;
  }}
  .abstract-box {{
    margin: 12px 14px 16px 14px;
    padding: 10px 14px;
    background-color: #FAF8F5;
    border-top: 1px solid #C8C0B4;
    border-bottom: 1px solid #C8C0B4;
    font-size: 9pt;
    color: #33302C;
  }}
  .abstract-title {{
    font-weight: 700;
    color: #6B1D2F;
    margin-bottom: 4px;
    text-transform: uppercase;
    font-size: 8.5pt;
    letter-spacing: 0.6px;
  }}
  h2 {{
    font-size: 12pt;
    color: #6B1D2F;
    margin-top: 18px;
    margin-bottom: 7px;
    padding-bottom: 2px;
    border-bottom: 0.8px solid #D6CFC4;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.2pt;
    color: #22201E;
    margin-top: 11px;
    margin-bottom: 4px;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 8px 0;
    text-align: justify;
  }}
  ul {{
    margin: 4px 0 10px 0;
    padding-left: 18px;
  }}
  li {{
    margin-bottom: 4px;
    text-align: justify;
  }}
  /* Classic academic booktabs table style */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 12px 0 14px 0;
    font-size: 8.4pt;
    font-family: "DejaVu Sans", Arial, sans-serif;
  }}
  thead tr {{
    border-top: 1.5px solid #22201E;
    border-bottom: 1px solid #22201E;
  }}
  tbody {{
    border-bottom: 1.5px solid #22201E;
  }}
  th, td {{
    padding: 5px 6px;
    text-align: left;
  }}
  th {{
    font-weight: 700;
    color: #161412;
  }}
  td.num, th.num {{
    text-align: right;
  }}
  .best-row {{
    background-color: #F6EFEA;
    font-weight: 700;
  }}
  .base-row {{
    color: #5C564E;
    font-style: italic;
  }}
  .figure-box {{
    text-align: center;
    margin: 12px 0 14px 0;
    page-break-inside: avoid;
  }}
  .figure-box img {{
    max-width: 100%;
    height: auto;
  }}
  .caption {{
    font-size: 8.5pt;
    color: #4A4540;
    margin-top: 5px;
    font-style: italic;
  }}
  .note-block {{
    margin: 10px 0 12px 0;
    padding: 8px 12px;
    border-left: 2.5px solid #6B1D2F;
    background: #FAF8F5;
    font-size: 9pt;
  }}
  .page-break {{
    page-break-before: always;
  }}
  code {{
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 8.3pt;
    color: #4A1C26;
  }}
</style>
</head>
<body>

<div class="title-block">
  <div class="course-name">Veri Madenciliğine Giriş — Dönem Projesi Raporu</div>
  <h1>New York City Airbnb İlanlarında Çoklu Algoritma Aileleriyle Fiyat ve Doluluk Tahmini</h1>
  <div class="author-info">
    <strong>Ayşenur Candan</strong> &nbsp;&middot;&nbsp; Aralık 2026<br/>
    Veri Seti: Kaggle — New York City Airbnb Open Data (48.895 satır, 16 öznitelik)<br/>
    Canlı Arayüz: <a href="https://aysenur-airbnb-boosting-benchmark.streamlit.app/" style="color:#6B1D2F;">https://aysenur-airbnb-boosting-benchmark.streamlit.app/</a>
  </div>
</div>

<div class="abstract-box">
  <div class="abstract-title">Özet</div>
  Bu çalışmada New York City bölgesindeki 48.895 Airbnb ilanına ait gerçek dünya verileri kullanılarak gecelik kiralama fiyatı ve yıllık müsaitlik süresi tahmin edilmiştir. Veri sızıntısı önlenerek kurulan deney düzeneğinde bir referans model (DummyRegressor) ile beş farklı algoritma ailesi (Ridge, kNN, MLP, Random Forest ve Gradient Boosting) 5-katlı çapraz doğrulama altında karşılaştırılmıştır. Sonuçlar, doğrusal olmayan mekânsal ve kategorik etkileşimleri yakalayabilen Gradient Boosting ailesinin ve bu ailelerin ortalamasından oluşan topluluk modelinin referans modele göre RMSE hatasını %{rmse_drop_pct:.1f} oranında düşürdüğünü göstermektedir.
</div>

<h2>1. Problem ve Veri Seti</h2>
<p>
  Kısa dönemli konaklama platformlarında gecelik fiyatın doğru belirlenmesi hem ev sahiplerinin doluluk oranını hem de gelir dengesini doğrudan etkiler. Bu çalışmada New York City (NYC) Airbnb ilanları üzerinden iki sürekli hedef değişken için <strong>denetimli regresyon</strong> görevi tanımlanmıştır: (i) gecelik kiralama fiyatı (<code>price</code>) ve (ii) yıllık müsait gün sayısı (<code>availability_365</code>, buna bağlı tahmini doluluk oranı <code>1 - availability_365/365</code>).
</p>
<p>
  Çalışmada Kaggle'dan alınan <strong>New York City Airbnb Open Data (<code>AB_NYC_2019.csv</code>)</strong> veri seti kullanılmıştır (Dgomonov, 2019). Bu veri setinin seçilme gerekçesi; küçük ve yapay öğretici veri setlerinden farklı olarak gerçek veri madenciliği zorluklarını bir arada içermesidir: <strong>48.895 gözlem</strong>, <strong>16 öznitelik</strong>, hiç yorum almamış <strong>10.052 ilanda (%20,56) eksik (NaN) değerler</strong> ve <strong>221 benzersiz mahalle</strong> içeren yüksek kardinaliteli kategorik yapı.
</p>

<h2>2. Veri Keşfi ve Ön İşleme</h2>
<p>
  İlk incelemede fiyatı <code>$0</code> olan 11 hatalı kayıt ve <code>$1.000</code> üzerinde (<code>$10.000</code>'a kadar uzanan) 239 ekstrem lüks uç değer tespit edilmiştir. Fiyat tahmini deneyinde bu kayıtlar çıkarılarak <strong>48.645 ilan</strong> ile devam edilmiştir. Fiyat dağılımı belirgin biçimde sağa çarpık olduğundan (medyan $106, ortalama $141, 99. yüzdelik $799) uç değerlerin kayıp fonksiyonunu domine etmesini engellemek için hedef değişkene <code>y = log1p(price)</code> dönüşümü uygulanmış, değerlendirme aşamasında tahminler <code>expm1(ŷ)</code> ile tekrar dolar ölçeğine döndürülmüştür.
</p>

<div class="figure-box">
  <img src="{fig1}" alt="EDA Grafikleri" />
  <div class="caption">Şekil 1. Ham fiyat dağılımı (sol), log1p dönüşümü sonrası dağılım (orta) ve semt/oda tipine göre fiyatlar (sağ).</div>
</div>

<h3>2.1 Özellik Mühendisliği ve Sızıntı Kontrolü</h3>
<ul>
  <li><strong>Eğitim/Test Ayrımı:</strong> Tüm ön işleme adımlarından önce veri seti semt (<code>neighbourhood_group</code>) dağılımını koruyacak şekilde <strong>%80 eğitim (38.916)</strong> ve <strong>%20 test (9.729)</strong> olarak sabit <code>RANDOM_STATE = 42</code> ile bölünmüştür.</li>
  <li><strong>Üretilen Özellikler:</strong> Enlem ve boylamdan Midtown Manhattan (Times Square), Downtown (Financial District) ve JFK Havalimanı'na <strong>Haversine</strong> uzaklıkları (km), son yorumdan referans tarihe (2019-07-08) kadar geçen gün sayısı (<code>days_since_last_review</code>) ve ilan başlığı uzunluk ölçüleri (<code>name_len</code>, <code>name_word_count</code>) eklenmiştir.</li>
  <li><strong>Ölçekleme ve Kodlama:</strong> Ridge, kNN ve MLP gibi ölçeğe duyarlı modeller için medyan doldurma, <code>StandardScaler</code> ve <code>OneHotEncoder</code> işlemleri <code>scikit-learn</code> <code>Pipeline</code> yapısı içinde yalnızca eğitim katmanlarına uydurulmuştur. Gradient Boosting modellerinde ise eksik değerlerin doğal yönlendirmesini test etmek amacıyla <code>NaN</code> değerleri korunmuştur.</li>
</ul>

<div class="page-break"></div>

<h2>3. Yöntemler ve Kullanılan Algoritma Aileleri</h2>
<p>
  Farklı model ailelerinin aynı veri setindeki davranışını kıyaslamak için <strong>1 referans (baseline)</strong> ve <strong>5 farklı algoritma ailesinden 7 model</strong> eğitilmiştir:
</p>
<ul>
  <li><strong>Referans Model (DummyRegressor):</strong> Tüm test ilanları için eğitim setinin ortalama <code>log1p(price)</code> değerini döndürür; diğer modellerin gerçek öğrenme katkısını ölçmek için taban çizgisi olarak kullanılmıştır.</li>
  <li><strong>Doğrusal Aile (Ridge Regression):</strong> L2 düzenlileştirmeli doğrusal regresyondur. 221 mahallenin one-hot kodlamasından doğan çoklu doğrusallığı kontrol etmek için <code>alpha ∈ [0.1, 1, 10, 50, 100]</code> aralığı 5-katlı CV ile taranmıştır.</li>
  <li><strong>Mesafe Tabanlı Aile (kNN):</strong> Özellik uzayında en yakın <code>k</code> komşunun uzaklık ağırlıklı ortalamasını hesaplar; <code>k ∈ [5, 15, 30, 50]</code> aralığında 5-katlı CV ile seçilmiştir.</li>
  <li><strong>Yapay Sinir Ağı (MLPRegressor):</strong> İki gizli katmanlı (<code>64, 32</code>), ReLU aktivasyonlu ve erken durdurmalı (<code>early_stopping=True</code>) çok katmanlı algılayıcıdır.</li>
  <li><strong>Bagging Ailesi (Random Forest):</strong> 100 karar ağacının (<code>max_depth=16</code>, <code>min_samples_leaf=5</code>) paralel ortalamasını alarak varyansı azaltır.</li>
  <li><strong>Gradient Boosting Ailesi (XGBoost, CatBoost, LightGBM):</strong> Hataları ardışık ağaçlarla düzelten üç modern kütüphanedir. XGBoost eksik değerleri otomatik yönlendirir; CatBoost 221 mahalleyi <em>Ordered Target Statistics</em> ile sızıntısız kodlar; LightGBM histogram tabanlı bölme ile yüksek eğitim hızı sağlar. LightGBM için <code>num_leaves ∈ [15, 31, 63, 127]</code> duyarlılığı 5-katlı CV ile incelenmiştir.</li>
</ul>

<h2>4. Değerlendirme Kurulumu ve Ölçütler</h2>
<p>
  Tüm modeller eğitim kümesi üzerinde <strong>5-katlı çapraz doğrulama (5-Fold CV)</strong> ile değerlendirilmiş, hiperparametre seçimi test verisine bakılmadan yalnızca CV ortalama <code>RMSLE</code> değerine göre yapılmıştır. Nihai test sonuçları <code>RMSE ($)</code>, <code>MAE ($)</code>, <code>R²</code>, <code>RMSLE</code> ve <code>MAPE (%)</code> ölçütleriyle raporlanmıştır. Çarpık fiyat dağılımı nedeniyle hem dolar cinsinden mutlak hata (RMSE/MAE) hem de oransal hata (RMSLE/MAPE) birlikte izlenmiştir.
</p>

<div class="figure-box">
  <img src="{fig3}" alt="Hiperparametre CV Duyarlılığı" />
  <div class="caption">Şekil 2. Eğitim kümesi üzerinde 5-katlı çapraz doğrulama ile hiperparametre duyarlılığı (Ridge, kNN, LightGBM).</div>
</div>

<h2>5. Sonuçlar ve Karşılaştırma</h2>
<p>
  Tablo 1 ve Şekil 3, tüm modellerin 5-katlı CV ve test kümesi sonuçlarını özetlemektedir. Öğrenen tüm modeller <code>DummyRegressor</code> referans modelini (RMSE: ${base_row['rmse']:.2f}, R²: {base_row['r2']:.4f}) belirgin biçimde aşmıştır. Boosting Ensemble modeli, referans modele göre RMSE hatasını <strong>%{rmse_drop_pct:.1f}</strong> oranında düşürmüştür.
</p>

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Algoritma Ailesi</th>
      <th class="num">5-Fold CV RMSLE</th>
      <th class="num">Test RMSE</th>
      <th class="num">Test MAE</th>
      <th class="num">Test R²</th>
      <th class="num">RMSLE</th>
      <th class="num">MAPE</th>
      <th class="num">Süre</th>
    </tr>
  </thead>
  <tbody>
    {res_rows}
  </tbody>
</table>

<div class="figure-box">
  <img src="{fig2}" alt="Model Karşılaştırması" />
  <div class="caption">Şekil 3. Farklı algoritma ailelerinin test seti RMSE (sol) ve R² (sağ) performanslarının karşılaştırması.</div>
</div>

<div class="page-break"></div>

<div class="note-block">
  <strong>İkinci Görev — Yıllık Müsaitlik / Doluluk Tahmini (<code>availability_365</code>):</strong>
  Aynı özellik hattıyla 48.884 ilan üzerinde eğitilen modellerde LightGBM (12.11 sn, R²: 0.4270), CatBoost (18.85 sn, R²: 0.4250), XGBoost (62.61 sn, R²: 0.4223) ve <strong>Ensemble (RMSE: {avail_ens['rmse']:.2f} gün, MAE: {avail_ens['mae']:.2f} gün, R²: {avail_ens['r2']:.4f})</strong> sonuçları elde edilmiştir.
</div>

<h2>6. Tartışma, Hata Analizi ve Sınırlılıklar</h2>

<h3>6.1 Algoritmaların Performans Farklarının Nedenleri</h3>
<ul>
  <li><strong>Ağaç Topluluklarının Üstünlüğü:</strong> Gradient Boosting modelleri ve Random Forest (R²={rf_row['r2']:.4f}), doğrusal (Ridge: R²={ridge_row['r2']:.4f}), mesafe tabanlı (kNN: R²={knn_row['r2']:.4f}) ve yapay sinir ağı (MLP: R²={mlp_row['r2']:.4f}) ailelerinden daha başarılı olmuştur. Bunun nedeni, koordinatlar ile oda tipi ve mahalle arasındaki doğrusal olmayan mekânsal ilişkileri ağaç bölmelerinin doğrudan yakalayabilmesidir.</li>
  <li><strong>Boyut ve Ölçek Etkisi:</strong> 221 mahallenin one-hot kodlamasıyla oluşan yüksek boyutlu seyrek uzayda kNN uzaklık ölçümü zayıflamıştır. Ridge modeli ise özellikler arası etkileşimleri (örneğin Manhattan ile Staten Island'daki tüm ev farkını) tek bir doğrusal katsayıyla ifade edemediği için geride kalmıştır.</li>
  <li><strong>Parametre ve Eksik Değer Etkisi:</strong> Şekil 2'de görüldüğü gibi LightGBM'de <code>num_leaves=63</code> optimum dengeyi vermiş, 127'de aşırı öğrenme başlamıştır. XGBoost ablasyon testinde doğal <code>NaN</code> yönlendirmesi (RMSLE: {xgb_price['rmsle']:.4f}) medyan doldurmadan (RMSLE: {ablation.get('rmsle', 0.4):.4f}) daha tutarlı sonuç üretmiş; CatBoost ise sızıntısız mahalle kodlamasıyla tekil modeller arasında en düşük oransal hatayı ({cb_price['rmsle']:.4f}) ve en hızlı tahmin süresini ({cb_price['predict_time_ms']:.1f} ms) sağlamıştır.</li>
</ul>

<h3>6.2 Hata Analizi</h3>
<p>
  Boosting Ensemble modelinin test kümesindeki hataları fiyat segmentlerine göre ayrıldığında (Tablo 2 ve Şekil 4), modelin ekonomik ve orta segmentte ($1–$150, test setinin %68'i) oldukça düşük hata ($17–$31 MAE) ile çalıştığı; ancak <strong>$301–$1000 lüks segmentinde</strong> hatanın belirgin şekilde arttığı ve sistematik düşük tahmin (negatif yanlılık) oluştuğu görülmektedir.
</p>

<table>
  <thead>
    <tr>
      <th>Fiyat Segmenti</th>
      <th class="num">İlan Sayısı</th>
      <th class="num">Ort. Gerçek</th>
      <th class="num">Ort. Tahmin</th>
      <th class="num">MAE ($)</th>
      <th class="num">Ort. Sapma (Bias)</th>
    </tr>
  </thead>
  <tbody>
    {bucket_rows}
  </tbody>
</table>

<div class="figure-box">
  <img src="{fig4}" alt="Hata Analizi" />
  <div class="caption">Şekil 4. Gerçek vs Ensemble tahmin saçılımı (sol) ve fiyat segmentine göre MAE dağılımı (sağ).</div>
</div>

<p>
  En büyük hataların yapıldığı örnek ilanlar (Tablo 3) incelendiğinde, sapmaların ağırlıklı olarak tablosal veride bulunmayan niteliksel özelliklerden (film çekimi için kiralama, Super Bowl haftasonu özel fiyatı, çok odalı lüks yapı vb.) kaynaklandığı görülmektedir.
</p>

<table>
  <thead>
    <tr>
      <th>Hata Türü</th>
      <th>İlan Başlığı</th>
      <th>Konum</th>
      <th>Oda Tipi</th>
      <th class="num">Gerçek</th>
      <th class="num">Tahmin</th>
      <th class="num">Fark</th>
    </tr>
  </thead>
  <tbody>
    {worst_rows}
  </tbody>
</table>

<h3>6.3 Sınırlılıklar</h3>
<ul>
  <li><strong>Eksik Yapısal Bilgiler:</strong> Veri setinde evin metrekaresi, yatak/banyo sayısı, misafir kapasitesi ve fotoğraflar yer almadığı için açıklanan varyans (R² ≈ 0.44–0.45) doğal bir üst sınıra ulaşmaktadır.</li>
  <li><strong>Zamansal Kesit:</strong> Veriler 2019 yılına ait tek bir kesiti yansıttığından mevsimsellik ve güncel enflasyon etkileri modellenememektedir.</li>
  <li><strong>Metin Temsili:</strong> İlan başlıkları yalnızca uzunluk ve kelime sayısıyla temsil edilmiştir; doğal dil işleme (TF-IDF veya metin gömüleri) eklenmesi özellikle lüks segmentteki hataları azaltabilir.</li>
</ul>

<h2>7. Sonuç ve Kaynakça</h2>
<p>
  Bu çalışmada 48.895 satırlık NYC Airbnb veri seti üzerinde sıfır veri sızıntısı prensibiyle bir referans model ve beş farklı algoritma ailesi 5-katlı çapraz doğrulama ile karşılaştırılmıştır. Bulgular, mekânsal ve yüksek kardinaliteli kategorik tablosal verilerde Gradient Boosting ailesinin diğer ailelerden belirgin biçimde üstün olduğunu ve üç boosting modelinin ortalamasıyla elde edilen topluluk modelinin en dengeli genelleme başarısını (RMSE: ${ens_row['rmse']:.2f}, MAE: ${ens_row['mae']:.2f}, RMSLE: {ens_row['rmsle']:.4f}) sunduğunu göstermektedir. Geliştirilen modeller ve tüm analizler canlı olarak yayına alınan Streamlit web arayüzüne (<a href="https://aysenur-airbnb-boosting-benchmark.streamlit.app/" style="color:#6B1D2F;">https://aysenur-airbnb-boosting-benchmark.streamlit.app/</a>) entegre edilmiştir.
</p>

<h3>Kaynakça</h3>
<ul>
  <li>Dgomonov. (2019). <em>New York City Airbnb Open Data</em> [Veri Seti]. Kaggle. https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data</li>
  <li>Chen, T., &amp; Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. <em>Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining</em>, 785–794.</li>
  <li>Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., &amp; Liu, T. Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, 30.</li>
  <li>Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., &amp; Gulin, A. (2018). CatBoost: Unbiased Boosting with Categorical Features. <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, 31.</li>
  <li>Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. <em>Journal of Machine Learning Research</em>, 12, 2825–2830.</li>
</ul>

</body>
</html>
"""

    RAPOR_DIR.mkdir(parents=True, exist_ok=True)
    html_path = RAPOR_DIR / "proje_raporu.html"
    pdf_path = RAPOR_DIR / "proje_raporu.pdf"
    html_path.write_text(html, encoding="utf-8")
    HTML(str(html_path)).write_pdf(str(pdf_path))
    print(f"PDF report generated at: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")
    return pdf_path


if __name__ == "__main__":
    build_pdf_report()
