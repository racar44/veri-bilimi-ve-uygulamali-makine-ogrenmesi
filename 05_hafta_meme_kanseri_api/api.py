import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

app = FastAPI(
    title="Meme Kanseri Teshis API",
    description="Ravza Acar (363425005) - 22. Proje: Hucre cekirdegi olcumlerinden iyi/kotu huylu teshis olasiligi donduren API",
    version="1.0.0"
)

raw = load_breast_cancer()
OZELLIK_ADLARI = list(raw.feature_names)
MODEL_YOLU = "en_iyi_model.joblib"

# Model dosyasi yoksa otomatik egitip kaydeder (hata almamak icin)
if os.path.exists(MODEL_YOLU):
    model = joblib.load(MODEL_YOLU)
else:
    X = pd.DataFrame(raw.data, columns=OZELLIK_ADLARI)
    y = raw.target
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=3, metric="manhattan", weights="uniform"))
    ])
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_YOLU)


class HucreOlcumu(BaseModel):
    ozellikler: list[float]


@app.get("/")
def ana_sayfa():
    return {
        "proje": "22. Meme Kanseri Teshisi",
        "ogrenci": "Ravza Acar - 363425005",
        "durum": "API calisiyor",
        "kullanim": "Test etmek icin /docs adresine gidin."
    }


@app.get("/ornek-veri")
def ornek_veri():
    """Test icin veri setinden gercek bir ornegin 30 ozelligini dondurur."""
    return {
        "aciklama": "Bu ozellikler listesini /tahmin uc noktasina gonderebilirsiniz.",
        "ozellik_sayisi": len(OZELLIK_ADLARI),
        "ozellikler": [round(float(x), 4) for x in raw.data[0]]
    }


@app.post("/tahmin")
def tahmin_yap(veri: HucreOlcumu):
    if len(veri.ozellikler) != 30:
        return {"hata": f"Tam olarak 30 adet sayisal ozellik gonderilmelidir (gelen: {len(veri.ozellikler)})."}

    girdi_df = pd.DataFrame([veri.ozellikler], columns=OZELLIK_ADLARI)
    sinif = int(model.predict(girdi_df)[0])
    olasiliklar = model.predict_proba(girdi_df)[0]

    return {
        "sinif_kodu": sinif,
        "teshis": "Kotu Huylu (Malignant)" if sinif == 0 else "Iyi Huylu (Benign)",
        "kotu_huylu_olasiligi": round(float(olasiliklar[0]), 4),
        "iyi_huylu_olasiligi": round(float(olasiliklar[1]), 4)
    }