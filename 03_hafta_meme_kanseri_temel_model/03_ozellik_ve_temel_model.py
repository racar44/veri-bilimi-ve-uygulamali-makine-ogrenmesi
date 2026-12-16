import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

os.makedirs("grafikler", exist_ok=True)

# 1. Veriyi yükle ve %80 eğitim / %20 test olarak böl
raw = load_breast_cancer()
X = pd.DataFrame(raw.data, columns=raw.feature_names)
y = raw.target  # 0: Kötü Huylu (Malignant), 1: İyi Huylu (Benign)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Veri sızıntısını önlemek için ölçekleyiciyi yalnızca eğitim setine fit ediyoruz
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. Planda istenen 3 algoritma: Karar Ağaçları, KNN ve Naive Bayes
modeller = {
    "Karar Agaci (Decision Tree)": DecisionTreeClassifier(random_state=42),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes (GaussianNB)": GaussianNB()
}

sonuclar = []

for ad, model in modeller.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    print(f"\n=== {ad} ===")
    print(classification_report(y_test, y_pred, target_names=["Kotu Huylu (0)", "Iyi Huylu (1)"]))
    
    sonuclar.append({
        "Model": ad,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision (Kotu Huylu)": precision_score(y_test, y_pred, pos_label=0),
        "Recall (Kotu Huylu)": recall_score(y_test, y_pred, pos_label=0),
        "F1-Score (Kotu Huylu)": f1_score(y_test, y_pred, pos_label=0)
    })

# 3. Özet karşılaştırma tablosu
sonuc_df = pd.DataFrame(sonuclar).sort_values(by="Accuracy", ascending=False)
print("\n=== 3. HAFTA MODEL KARSILASTIRMA OZETI ===")
print(sonuc_df.round(4).to_string(index=False))
sonuc_df.round(4).to_csv("03_model_sonuclari.csv", index=False)

# 4. Karşılaştırma grafiği
sns.set_theme(style="whitegrid")
plt.figure(figsize=(8, 5))
ax = sns.barplot(data=sonuc_df, x="Accuracy", y="Model", hue="Model", palette="viridis", legend=False)
plt.xlim(0.85, 1.00)
plt.title("3. Hafta: Karar Agaci, KNN ve Naive Bayes Dogruluk Karsilastirmasi")
plt.xlabel("Accuracy Skoru")
plt.ylabel("Model")

for p in ax.patches:
    w = p.get_width()
    ax.annotate(f"{w:.4f}", (w + 0.002, p.get_y() + p.get_height() / 2), va="center")

plt.tight_layout()
plt.savefig("grafikler/01_model_karsilastirma.png", dpi=150)
plt.close()

print("\n3. Hafta model sonuclari ve grafigi basariyla kaydedildi!")
