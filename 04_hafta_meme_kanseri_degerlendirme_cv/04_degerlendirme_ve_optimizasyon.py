import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

os.makedirs("grafikler", exist_ok=True)
os.makedirs("model", exist_ok=True)

# 1. Veriyi yükle ve %80 eğitim / %20 test olarak böl
raw = load_breast_cancer()
X = pd.DataFrame(raw.data, columns=raw.feature_names)
y = raw.target  # 0: Kötü Huylu (Malignant), 1: İyi Huylu (Benign)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. 5-Katlı Çapraz Doğrulama (Cross-Validation) - Sızıntısız Pipeline ile
modeller = {
    "KNN": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))]),
    "Naive Bayes": Pipeline([("scaler", StandardScaler()), ("clf", GaussianNB())]),
    "Karar Agaci": Pipeline([("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(random_state=42))])
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_sonuclari = []

for ad, pipe in modeller.items():
    cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
    
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    
    cv_sonuclari.append({
        "Model": ad,
        "CV_Accuracy_Ort": cv_acc.mean(),
        "CV_Accuracy_Std": cv_acc.std(),
        "CV_F1_Macro": cv_f1.mean(),
        "Test_Recall (Kotu Huylu)": recall_score(y_test, y_pred, pos_label=0),
        "Test_F1 (Kotu Huylu)": f1_score(y_test, y_pred, pos_label=0)
    })

cv_df = pd.DataFrame(cv_sonuclari).sort_values(by="CV_Accuracy_Ort", ascending=False)
print("=== 5-KATLI CROSS-VALIDATION VE RECALL/F1 SONUCLARI ===")
print(cv_df.round(4).to_string(index=False))
cv_df.round(4).to_csv("04_cv_karsilastirma.csv", index=False)

# 3. Hiperparametre Optimizasyonu (GridSearchCV - En başarılı model olan KNN için)
knn_pipe = Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())])
param_grid = {
    "clf__n_neighbors": [3, 5, 7, 9, 11],
    "clf__weights": ["uniform", "distance"],
    "clf__metric": ["euclidean", "manhattan"]
}

grid = GridSearchCV(knn_pipe, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
grid.fit(X_train, y_train)

en_iyi_model = grid.best_estimator_
y_pred_best = en_iyi_model.predict(X_test)

print("\n=== HIPERPARAMETRE OPTIMIZASYONU (GRIDSEARCHCV) ===")
print("En Iyi Parametreler:", grid.best_params_)
print(f"En Iyi 5-Katli CV F1-Macro Skoru: {grid.best_score_:.4f}")
print(f"Optimize Model Test Accuracy: {accuracy_score(y_test, y_pred_best):.4f}")
print(f"Optimize Model Kotu Huylu Recall: {recall_score(y_test, y_pred_best, pos_label=0):.4f}")
print("\nDetayli Siniflandirma Raporu:")
print(classification_report(y_test, y_pred_best, target_names=["Kotu Huylu (0)", "Iyi Huylu (1)"]))

# 4. Optimize Model Confusion Matrix Grafiği
cm = confusion_matrix(y_test, y_pred_best)
sns.set_theme(style="whitegrid")
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
            xticklabels=["Kotu Huylu (0)", "Iyi Huylu (1)"],
            yticklabels=["Kotu Huylu (0)", "Iyi Huylu (1)"])
plt.title("Optimize Edilmis KNN - Confusion Matrix")
plt.xlabel("Tahmin Edilen Sinif")
plt.ylabel("Gercek Sinif")
plt.tight_layout()
plt.savefig("grafikler/01_optimize_knn_confusion_matrix.png", dpi=150)
plt.close()

# 5. En iyi modeli 5. hafta API'si için kaydet
joblib.dump(en_iyi_model, "model/en_iyi_model.joblib")
print("\n4. Hafta tamamlandi! En iyi model 'model/en_iyi_model.joblib' olarak kaydedildi.")