# 22. Proje: Meme Kanseri Teşhisi (Breast Cancer Wisconsin)

**Öğrenci:** Ravza Acar  
**Öğrenci No:** 363425005  
**Ders:** Veri Bilimi ve Uygulamalı Makine Öğrenmesi  

## 1. Proje Amacı ve Veri Seti
Bu projede, Breast Cancer Wisconsin veri setindeki **569 gözlem** ve **30 sayısal hücre çekirdeği ölçümü** kullanılarak tümörlerin **Kötü Huylu (0 - Malignant)** veya **İyi Huylu (1 - Benign)** olarak sınıflandırılması amaçlanmıştır.

* **Sınıf Dağılımı:** 357 İyi Huylu (%62.7), 212 Kötü Huylu (%37.3)
* **Veri Kalitesi:** 0 eksik (`NaN`) değer, 0 tekrar eden kayıt; tıbbi uç değerler korunmuştur.

## 2. Proje Klasör Yapısı
* `01_hafta_.../` — Veri yükleme, temizlik ve ön işleme
* `02_hafta_meme_kanseri_eda/` — İstatistiksel özetler ve 4 EDA grafiği (Histogram, Boxplot, Heatmap, Scatter)
* `03_hafta_meme_kanseri_temel_model/` — Karar Ağacı, KNN ve Naive Bayes modelleri
* `04_hafta_meme_kanseri_degerlendirme_cv/` — 5-Katlı Cross-Validation, Recall/F1 analizi, GridSearchCV optimizasyonu ve `model/en_iyi_model.joblib`
* `05_hafta_meme_kanseri_api/` — FastAPI tahmin servisi (`api.py`), kaydedilmiş model (`en_iyi_model.joblib`) ve açıklamalı Jupyter Notebook (`Meme_Kanseri_Teshisi_Proje.ipynb`)

## 3. Model Karşılaştırma ve 5-Katlı Cross-Validation Sonuçları

| Model | 5-Katlı CV Accuracy (Ort ± Std) | 5-Katlı CV F1-Macro | Test Recall (Kötü Huylu) | Test F1 (Kötü Huylu) |
| :--- | :---: | :---: | :---: | :---: |
| **KNN (k=5)** | **0.9626 ± 0.0112** | **0.9598** | **0.9286** | **0.9398** |
| Naive Bayes (GaussianNB) | 0.9341 ± 0.0287 | 0.9292 | 0.9048 | 0.9048 |
| Karar Ağacı (Decision Tree) | 0.9165 ± 0.0179 | 0.9119 | 0.9286 | 0.8864 |

## 4. Hiperparametre Optimizasyonu (GridSearchCV) ve Overfitting Kontrolü
* **En İyi Parametreler:** `metric='manhattan'`, `n_neighbors=3`, `weights='uniform'`
* **5-Katlı CV F1-Macro:** `0.9693`
* **Eğitim (Train) Accuracy:** `0.9846` | **Test Accuracy:** `0.9649` (Overfitting yok)
* **Kötü Huylu (0) Performansı:** Precision `0.97`, Recall `0.93`, F1-Score `0.95`
* **Confusion Matrix (114 Test Gözlemi):** 39 Doğru Kötü Huylu, 71 Doğru İyi Huylu, 3 Yanlış Negatif, 1 Yanlış Pozitif

## 5. FastAPI Tahmin Servisinin Çalıştırılması
```bash
cd 05_hafta_meme_kanseri_api
pip install fastapi uvicorn
python -m uvicorn api:app --reload
```
Tarayıcıda http://127.0.0.1:8000/docs adresinden GET /ornek-veri ve POST /tahmin uç noktaları test edilebilir.
