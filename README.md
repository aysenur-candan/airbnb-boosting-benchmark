# New York City Airbnb Fiyat ve Doluluk Tahmini

**Veri Madenciliğine Giriş — Dönem Projesi**

- **Canlı Web Arayüzü (Deploy):** https://aysenur-airbnb-boosting-benchmark.streamlit.app/
- **GitHub Deposu:** https://github.com/aysenur-candan/airbnb-boosting-benchmark

Bu projede **New York City Airbnb Open Data** (`AB_NYC_2019.csv`, 48.895 satır, 16 sütun) veri seti kullanılarak ilanların gecelik fiyatı (`price`) ve yıllık müsaitlik süresi (`availability_365`) tahmin edilmektedir. Çalışmada bir referans (baseline) model ile birlikte 5 farklı algoritma ailesi (Doğrusal, Mesafe Tabanlı, Yapay Sinir Ağı, Bagging ve Gradient Boosting) 5-katlı çapraz doğrulama ile karşılaştırılmış, hata analizi yapılmış ve sonuçlar Streamlit arayüzüne aktarılmıştır.

## Veri Seti
- **Kaynak:** Kaggle — New York City Airbnb Open Data
- **Link:** https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data
- **Dosya:** `data/AB_NYC_2019.csv` (teslim arşivine dahildir)

## Dosya Yapısı
- `data/AB_NYC_2019.csv`: Ham veri seti
- `src/features.py`: Veri temizleme ve özellik üretimi
- `src/rubric_experiment.py`: 5-katlı çapraz doğrulama, çoklu algoritma ailesi deneyi ve hata analizi
- `src/train.py`: Fiyat ve müsaitlik modellerinin eğitimi
- `src/predict.py`: Kayıtlı modellerle tekil ilan tahmini
- `src/build_report.py`: PDF rapor derleme scripti
- `notebooks/airbnb_boosting_benchmark.ipynb`: Deney ve keşif notebook dosyası
- `rapor/proje_raporu.pdf`: Proje raporu
- `app.py`: Streamlit web arayüzü
- `requirements.txt`: Gerekli kütüphaneler

## Çalıştırma Talimatı
Tüm deneylerde tekrarlanabilirlik için sabit `RANDOM_STATE = 42` kullanılmıştır.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Çoklu algoritma kıyaslaması ve hata analizi
python -m src.rubric_experiment

# Fiyat ve müsaitlik modellerinin eğitimi
python -m src.train

# Raporun yeniden derlenmesi
python -m src.build_report

# Arayüzün başlatılması
streamlit run app.py
```

## Kullanılan Kütüphaneler
`pandas`, `numpy`, `scikit-learn`, `xgboost`, `lightgbm`, `catboost`, `matplotlib`, `seaborn`, `plotly`, `streamlit`, `jupyter`, `weasyprint`.
