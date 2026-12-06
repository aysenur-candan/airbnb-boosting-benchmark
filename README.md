# NYC Airbnb Fiyat & Doluluk Tahmini — Boosting Benchmark

**Kaggle — New York City Airbnb Open Data** (`AB_NYC_2019.csv`, 48.895 satır, 16 sütun) üzerinde **XGBoost**, **CatBoost** ve **LightGBM** modellerini hem Jupyter Notebook hem de etkileşimli **Streamlit** web arayüzü ile kıyaslayan proje.

## Boosting Bağlantısı

| Algoritma | Öne Çıkan Özellik | Bu Veri Setindeki Rolü |
|---|---|---|
| **XGBoost** | Otomatik `NaN` Yönlendirme | `reviews_per_month` ve `last_review` alanlarındaki **10.052 eksik değeri** doldurmadan en iyi dala yönlendirir. |
| **CatBoost** | Sızıntısız Kategorik Kodlama | **221 mahalle** (`neighbourhood`) bilgisini *Ordered Target Statistics* ile hedef sızıntısı olmadan kodlar. |
| **LightGBM** | Histogram Tabanlı Eğitim Hızı | ~48 bin satırda çok düşük eğitim süresiyle yüksek doğruluk sunar. |

## Proje Yapısı

- `data/AB_NYC_2019.csv` — Kaggle NYC Airbnb Open Data veri seti
- `src/features.py` — Veri temizleme, Haversine uzaklıkları ve `NaN` koruyan özellik mühendisliği
- `src/train.py` — `price` ve `availability` görevleri için model eğitimi ve kıyaslama
- `src/predict.py` — Kaydedilmiş modellerle tekil ilan tahmini
- `notebooks/airbnb_boosting_benchmark.ipynb` — 3 algoritmayı tek akışta kıyaslayan çalıştırılmış Jupyter Notebook
- `app.py` — Canlı tahmin, model kıyaslama ve NYC haritalı EDA sunan Streamlit arayüzü

## Kurulum ve Çalıştırma

```bash
source .venv/bin/activate
python -m src.train
streamlit run app.py
```
