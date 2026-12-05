import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Veri klasörü yoksa oluştur ve veri setini CSV olarak kaydet
os.makedirs("data", exist_ok=True)
raw = load_breast_cancer()
df = pd.DataFrame(raw.data, columns=raw.feature_names)
df["target"] = raw.target  # 0: kötü huylu, 1: iyi huylu
df.to_csv("data/breast_cancer.csv", index=False)

# 2. Gereksiz sütun, mükerrer ve eksik (NaN) değer kontrolü
gereksiz_sutunlar = [c for c in ["id", "Unnamed: 32"] if c in df.columns]
df = df.drop(columns=gereksiz_sutunlar).drop_duplicates()

for col in df.select_dtypes(include=[np.number]).columns:
    if df[col].isnull().sum() > 0:
        # Uç değerlerden etkilenmemesi için sayısal eksikleri medyan ile dolduruyoruz
        df[col] = df[col].fillna(df[col].median())

# 3. Aykırı değer (IQR) incelemesi
ozellik_sutunlari = [c for c in df.columns if c != "target"]
aykiri_sayilari = {}
for col in ozellik_sutunlari:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    alt, ust = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    aykiri_sayilari[col] = int(((df[col] < alt) | (df[col] > ust)).sum())

print("Örnek aykırı değer sayıları (ilk 5):", dict(list(aykiri_sayilari.items())[:5]))
# Not: Tıbbi ölçüm verilerinde uç değerler gerçek klinik vakaları temsil edebileceği için
# dağılımı bozmamak adına doğrudan satır silmeden ölçeklendirme adımına geçiyoruz.

# 4. Train/Test ayırma ve sızıntısız ölçeklendirme
X = df[ozellik_sutunlari]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
# Veri sızıntısını önlemek için ölçekleyiciyi yalnızca eğitim setine fit ediyoruz
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test), columns=X_test.columns, index=X_test.index
)

print("Eğitim şekli:", X_train_scaled.shape, "| Test şekli:", X_test_scaled.shape)