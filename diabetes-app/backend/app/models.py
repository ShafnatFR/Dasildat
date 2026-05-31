from pydantic import BaseModel, Field
from typing import Literal, Optional
from datetime import datetime


class PredictionInput(BaseModel):
    pregnancies: int = Field(..., ge=0, le=20, description="Jumlah kehamilan")
    glucose: float = Field(..., gt=0, description="Kadar glukosa (mg/dL)")
    blood_pressure: float = Field(..., gt=0, description="Tekanan darah (mmHg)")
    skin_thickness: float = Field(..., ge=0, description="Ketebalan kulit (mm)")
    insulin: float = Field(..., ge=0, description="Kadar insulin (µU/mL)")
    bmi: float = Field(..., gt=0, description="Body Mass Index")
    diabetes_pedigree_function: float = Field(..., gt=0, description="Fungsi silsilah diabetes")
    age: int = Field(..., gt=0, description="Usia")
    mode: Literal["basic", "advance"] = Field(default="basic")
    model_choice: Optional[Literal["svm", "knn", "decision_tree", "mlp"]] = None


class PredictionResult(BaseModel):
    prediction: int
    prediction_label: str
    model_used: str
    confidence: Optional[float] = None
    mode: str


class HistoryRecord(BaseModel):
    id: str
    created_at: datetime
    pregnancies: int
    glucose: float
    blood_pressure: float
    skin_thickness: float
    insulin: float
    bmi: float
    diabetes_pedigree_function: float
    age: int
    mode: str
    model_used: str
    prediction: int
    prediction_label: str
    confidence: Optional[float] = None
