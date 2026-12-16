import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer

# Grafiklerin kaydedileceği klasörü oluştur
os.makedirs("grafikler", exist_ok=True)

# 1. Veriyi yükle (yerel CSV varsa oradan, yoksa sklearn'den)
if os.path.exists("data/breast_cancer.csv"):
    df = pd.read_csv("data/breast_cancer.csv")
elif os.path.exists("breast_cancer.csv"):
    df = pd.read_csv("breast_cancer.csv")
else:
    raw = load_breast_cancer()
    df = pd.DataFrame(raw.data, columns=raw.feature_names)
    df["target"] = raw.target

# Okunabilir sınıf etiketi ekle (0: Kötü Huylu, 1: İyi Huylu)
df["teshis"] = df["target"].map({0: "Kotu Huylu (Malignant)", 1: "Iyi Huylu (Benign)"})

# 2. Temel İstatistiksel Özetler
print("=== SINIF DAGILIMI ===")
print(df["teshis"].value_counts())

secili_ozellikler = ["mean radius", "mean texture", "mean perimeter", "mean area", "mean concavity"]
print("\n=== SINIFLARA GORE ORTALAMA DEGERLER ===")
print(df.groupby("teshis")[secili_ozellikler].mean().round(3))

print("\n=== GENEL ISTATISTIKSEL OZET (ILK 5 OZELLIK) ===")
print(df[secili_ozellikler].describe().round(3))

sns.set_theme(style="whitegrid")

# 3. Grafik 1: Histogram (Mean Radius Dağılımı)
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="mean radius", hue="teshis", kde=True, bins=25, palette="Set1")
plt.title("Ortalama Yaricap (Mean Radius) Dagilimi")
plt.xlabel("Mean Radius")
plt.ylabel("Frekans")
plt.tight_layout()
plt.savefig("grafikler/01_histogram_mean_radius.png", dpi=150)
plt.close()

# 4. Grafik 2: Boxplot (Sınıflara Göre Mean Area)
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="teshis", y="mean area", palette="Set2")
plt.title("Teshise Gore Ortalama Alan (Mean Area) Karsilastirmasi")
plt.xlabel("Teshis")
plt.ylabel("Mean Area")
plt.tight_layout()
plt.savefig("grafikler/02_boxplot_mean_area.png", dpi=150)
plt.close()

# 5. Grafik 3: Heatmap (İlk 10 Özelliğin Korelasyon Isı Haritası)
plt.figure(figsize=(10, 8))
ilk_10 = list(df.columns[:10]) + ["target"]
corr = df[ilk_10].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Ilk 10 Ozellik ve Hedef Degisken Korelasyon Haritasi")
plt.tight_layout()
plt.savefig("grafikler/03_heatmap_korelasyon.png", dpi=150)
plt.close()

# 6. Grafik 4: Scatter Plot (Mean Radius vs Mean Concavity)
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="mean radius", y="mean concavity", hue="teshis", alpha=0.75, palette="Set1")
plt.title("Mean Radius vs Mean Concavity Iliskisi")
plt.xlabel("Mean Radius")
plt.ylabel("Mean Concavity")
plt.tight_layout()
plt.savefig("grafikler/04_scatter_radius_concavity.png", dpi=150)
plt.close()

print("\nTum grafikler 'grafikler/' klasorune basariyla kaydedildi!")