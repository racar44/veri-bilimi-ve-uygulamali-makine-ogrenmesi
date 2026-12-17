import os
import random
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

app = FastAPI(
    title="Meme Kanseri Teshis Destek API",
    description="Ravza Acar (363425005) - 22. Proje: Hucre cekirdegi olcumlerinden iyi/kotu huylu teshis olasiligi donduren API",
    version="1.1.0"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_YOLU = os.path.join(BASE_DIR, "en_iyi_model.joblib")
HTML_YOLU = os.path.join(BASE_DIR, "index.html")

raw = load_breast_cancer()
OZELLIK_ADLARI = list(raw.feature_names)
X_df = pd.DataFrame(raw.data, columns=OZELLIK_ADLARI)
y_ser = pd.Series(raw.target)

# 4. haftadaki ayni bolunme (modelin egitimde gormedigi test vakalari)
X_train, X_test, y_train, y_test = train_test_split(
    X_df, y_ser, test_size=0.2, random_state=42, stratify=y_ser
)

if os.path.exists(MODEL_YOLU):
    model = joblib.load(MODEL_YOLU)
else:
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
    if os.path.exists(HTML_YOLU):
        return FileResponse(HTML_YOLU)
    return {
        "proje": "22. Meme Kanseri Teshisi",
        "ogrenci": "Ravza Acar - 363425005",
        "durum": "API calisiyor",
        "kullanim": "Test etmek icin /docs adresine gidin."
    }


@app.get("/ornek-veri")
def ornek_veri(tip: str = "kotu"):
    """Test veri setinden gercek bir vakanin 30 ozelligini dondurur (tip: kotu, iyi, rastgele)."""
    if tip == "iyi":
        idx = int(X_test.index[y_test == 1][0])
    elif tip == "rastgele":
        idx = int(random.choice(list(X_test.index)))
    else:
        idx = int(X_test.index[y_test == 0][0])

    gercek_sinif = int(y_ser.loc[idx])
    return {
        "vaka_no": idx,
        "gercek_sinif": gercek_sinif,
        "gercek_teshis": "Kötü Huylu (Malignant)" if gercek_sinif == 0 else "İyi Huylu (Benign)",
        "ozellik_sayisi": len(OZELLIK_ADLARI),
        "ozellikler": [round(float(x), 4) for x in X_df.loc[idx].values]
    }


@app.post("/tahmin")
def tahmin_yap(veri: HucreOlcumu):
    if len(veri.ozellikler) != 30:
        return {"hata": f"Tam olarak 30 adet sayısal özellik gönderilmelidir (gelen: {len(veri.ozellikler)})."}

    girdi_df = pd.DataFrame([veri.ozellikler], columns=OZELLIK_ADLARI)
    sinif = int(model.predict(girdi_df)[0])
    olasiliklar = model.predict_proba(girdi_df)[0]

    return {
        "sinif_kodu": sinif,
        "teshis": "Kötü Huylu (Malignant)" if sinif == 0 else "İyi Huylu (Benign)",
        "kotu_huylu_olasiligi": round(float(olasiliklar[0]), 4),
        "iyi_huylu_olasiligi": round(float(olasiliklar[1]), 4)
    }