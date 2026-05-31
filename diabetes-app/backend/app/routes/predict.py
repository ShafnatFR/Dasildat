from fastapi import APIRouter, HTTPException
from app.models import PredictionInput, PredictionResult
from app import ml, database

router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictionResult)
async def predict(body: PredictionInput):
    # Tentukan model yang dipakai
    if body.mode == "basic":
        model_key = ml.get_best_model_key()
    else:
        if not body.model_choice:
            raise HTTPException(status_code=400, detail="model_choice wajib diisi pada mode advance")
        model_key = body.model_choice

    # Susun input sesuai urutan kolom dataset
    input_data = [
        body.pregnancies,
        body.glucose,
        body.blood_pressure,
        body.skin_thickness,
        body.insulin,
        body.bmi,
        body.diabetes_pedigree_function,
        body.age,
    ]

    result = ml.predict(input_data, model_key)

    # Simpan ke Supabase
    try:
        database.save_prediction({
            "pregnancies":                body.pregnancies,
            "glucose":                    body.glucose,
            "blood_pressure":             body.blood_pressure,
            "skin_thickness":             body.skin_thickness,
            "insulin":                    body.insulin,
            "bmi":                        body.bmi,
            "diabetes_pedigree_function": body.diabetes_pedigree_function,
            "age":                        body.age,
            "mode":                       body.mode,
            "model_used":                 result["model_used"],
            "prediction":                 result["prediction"],
            "prediction_label":           result["prediction_label"],
            "confidence":                 result["confidence"],
        })
    except Exception:
        # Jangan gagalkan prediksi hanya karena DB error
        pass

    return PredictionResult(mode=body.mode, **result)
