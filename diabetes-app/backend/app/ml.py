import joblib
import numpy as np
from pathlib import Path

MODELS_DIR = Path(__file__).parent.parent.parent.parent / "models"

MODEL_FILES = {
    "svm":           "model_svm.sav",
    "knn":           "model_knn.sav",
    "decision_tree": "model_dt.sav",
    "mlp":           "model_mlp.sav",
}

MODEL_LABELS = {
    "svm":           "SVM",
    "knn":           "KNN",
    "decision_tree": "Decision Tree",
    "mlp":           "MLP",
}

# Load best model name from file
def get_best_model_key() -> str:
    best_file = MODELS_DIR / "best_model.txt"
    if best_file.exists():
        return best_file.read_text().strip()
    return "svm"  # fallback

# Cache loaded models
_cache: dict = {}

def load_model(key: str):
    if key not in _cache:
        path = MODELS_DIR / MODEL_FILES[key]
        _cache[key] = joblib.load(path)
    return _cache[key]

def load_scaler():
    if "scaler" not in _cache:
        _cache["scaler"] = joblib.load(MODELS_DIR / "scaler.sav")
    return _cache["scaler"]

def predict(input_data: list, model_key: str) -> dict:
    scaler = load_scaler()
    model  = load_model(model_key)

    X = np.array(input_data).reshape(1, -1)
    X_scaled = scaler.transform(X)

    prediction = int(model.predict(X_scaled)[0])
    label = "Positif Diabetes" if prediction == 1 else "Negatif Diabetes"

    # Confidence score (probability) jika model support predict_proba
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_scaled)[0]
        confidence = round(float(max(proba)), 4)

    return {
        "prediction":       prediction,
        "prediction_label": label,
        "model_used":       MODEL_LABELS[model_key],
        "confidence":       confidence,
    }
