"""
Script untuk generate semua model .sav dari pipeline notebook.
Jalankan: python generate_models.py
"""

import os
import numpy as np
import pandas as pd
import joblib
from pandas import read_csv
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE

os.makedirs('models', exist_ok=True)

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("Loading dataset...")
url = 'https://raw.githubusercontent.com/npradaschnor/Pima-Indians-Diabetes-Dataset/master/diabetes.csv'
df = read_csv(url)

X = df.drop('Outcome', axis=1)
y = df['Outcome']

# ── 2. Split ──────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

# ── 3. Scaling ────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
X_test_scaled  = pd.DataFrame(scaler.transform(X_test),      columns=X.columns)

# Simpan scaler — WAJIB untuk preprocessing input dari website
joblib.dump(scaler, 'models/scaler.sav')
print("✓ scaler.sav tersimpan")

# ── 4. SMOTE ──────────────────────────────────────────────────────────────────
print("\nApplying SMOTE...")
smote = SMOTE(random_state=0)
X_smote_resampled, y_smote_resampled = smote.fit_resample(X_train_scaled, y_train)
X_smote = pd.DataFrame(X_smote_resampled, columns=X.columns)
y_smote = np.array(y_smote_resampled).ravel()

# ── 5. Train KNN ──────────────────────────────────────────────────────────────
print("\nTraining KNN...")
param_grid_knn = {
    'weights': ['uniform', 'distance'],
    'n_neighbors': [3, 5, 7, 9, 11, 13, 15],
    'metric': ['euclidean', 'manhattan', 'chebyshev', 'minkowski']
}
classifier_knn = GridSearchCV(KNeighborsClassifier(), param_grid_knn,
                               scoring='recall_macro', cv=5, refit=True, verbose=1)
classifier_knn.fit(X_smote, y_smote)
joblib.dump(classifier_knn.best_estimator_, 'models/model_knn.sav')
print(f"✓ model_knn.sav tersimpan | Best params: {classifier_knn.best_params_}")

# ── 6. Train SVM ──────────────────────────────────────────────────────────────
print("\nTraining SVM...")
param_grid_svm = {'C': [1, 10], 'gamma': [0.01, 0.001], 'kernel': ['rbf']}
classifier_svm = GridSearchCV(SVC(), param_grid_svm,
                               scoring='accuracy', cv=5, refit=True, verbose=1)
classifier_svm.fit(X_smote, y_smote)
joblib.dump(classifier_svm.best_estimator_, 'models/model_svm.sav')
print(f"✓ model_svm.sav tersimpan | Best params: {classifier_svm.best_params_}")

# ── 7. Train Decision Tree ────────────────────────────────────────────────────
print("\nTraining Decision Tree...")
param_grid_dt = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [None, 3, 5, 7, 10],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}
classifier_dt = GridSearchCV(DecisionTreeClassifier(random_state=0), param_grid_dt,
                              scoring='recall_macro', cv=5, refit=True, verbose=1)
classifier_dt.fit(X_smote, y_smote)
joblib.dump(classifier_dt.best_estimator_, 'models/model_dt.sav')
print(f"✓ model_dt.sav tersimpan  | Best params: {classifier_dt.best_params_}")

# ── 8. Train MLP ──────────────────────────────────────────────────────────────
print("\nTraining MLP...")
param_grid_mlp = {
    'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
    'activation': ['relu', 'tanh'],
    'solver': ['adam', 'sgd'],
    'max_iter': [500]
}
classifier_mlp = GridSearchCV(MLPClassifier(random_state=0), param_grid_mlp,
                               scoring='recall_macro', cv=5, refit=True, verbose=1)
classifier_mlp.fit(X_smote, y_smote)
joblib.dump(classifier_mlp.best_estimator_, 'models/model_mlp.sav')
print(f"✓ model_mlp.sav tersimpan | Best params: {classifier_mlp.best_params_}")

# ── 9. Perbandingan akurasi ───────────────────────────────────────────────────
print("\n=== Perbandingan Performa Model ===")

def get_metrics(name, model):
    pred = model.predict(X_test_scaled)
    return {
        'Model'    : name,
        'Accuracy' : round(accuracy_score(y_test, pred), 4),
        'Precision': round(precision_score(y_test, pred, average='macro'), 4),
        'Recall'   : round(recall_score(y_test, pred, average='macro'), 4),
        'F1-Score' : round(f1_score(y_test, pred, average='macro'), 4),
    }

results = [
    get_metrics('KNN',           classifier_knn.best_estimator_),
    get_metrics('SVM',           classifier_svm.best_estimator_),
    get_metrics('Decision Tree', classifier_dt.best_estimator_),
    get_metrics('MLP',           classifier_mlp.best_estimator_),
]

df_results = (pd.DataFrame(results)
                .sort_values('Accuracy', ascending=False)
                .reset_index(drop=True))
df_results.index += 1
df_results.index.name = 'Ranking'
print(df_results.to_string())

best = df_results.iloc[0]
print(f"\nModel terbaik: {best['Model']} dengan akurasi {best['Accuracy']}")

# Simpan info model terbaik agar bisa dibaca backend
best_model_name = best['Model'].lower().replace(' ', '_')
with open('models/best_model.txt', 'w') as f:
    f.write(best_model_name)
print(f"✓ best_model.txt tersimpan → {best_model_name}")

print("\n✅ Semua model berhasil di-generate di folder models/")
