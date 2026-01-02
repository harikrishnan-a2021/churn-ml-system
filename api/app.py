import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# ---------------------------
# Load artifacts at startup
# ---------------------------
preprocessor = joblib.load("data/processed/preprocessor.pkl")
model = joblib.load("models/churn_model.pkl")

app = FastAPI(title="Churn Prediction API")


# ---------------------------
# Input Schema
# ---------------------------
class ChurnInput(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    InternetService: str
    Contract: str
    MonthlyCharges: float
    TotalCharges: float


# ---------------------------
# Prediction Endpoint
# ---------------------------
@app.post("/predict")
def predict_churn(data: ChurnInput):
    input_df = pd.DataFrame([data.dict()])

    processed_input = preprocessor.transform(input_df)
    churn_prob = model.predict_proba(processed_input)[0][1]

    prediction = "Yes" if churn_prob >= 0.5 else "No"

    return {
        "churn_prediction": prediction,
        "churn_probability": round(float(churn_prob), 4)
    }


@app.get("/")
def health_check():
    return {"status": "API is running"}

