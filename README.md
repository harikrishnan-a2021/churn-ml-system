# Churn Prediction – End-to-End Machine Learning System

## Overview
This project is a **production-grade end-to-end Machine Learning system** that predicts whether a customer is likely to churn (leave a service) in the near future. T

The project covers the complete ML lifecycle:
- Data ingestion and validation
- Feature engineering with reproducible preprocessing
- Model training and experiment tracking
- Model evaluation and selection
- REST API serving with FastAPI
- Dockerized deployment for cloud readiness

---

## Business Problem
Customer churn directly impacts revenue. Acquiring new customers is significantly more expensive than retaining existing ones.

**Goal:**
> Predict whether a customer is likely to churn so that proactive retention strategies can be applied.

**ML Framing:**
- Binary classification problem
- Output: churn probability + churn decision

---

## System Architecture

```
Client
  │
  │ JSON Request
  ▼
FastAPI Service
  │
  │ Preprocessing (saved pipeline)
  ▼
Trained ML Model (XGBoost)
  │
  ▼
Churn Prediction + Probability
```

Key design principle: **training–inference consistency** using a persisted preprocessing pipeline.

---

## Tech Stack

- **Language:** Python 3.9
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Experiment Tracking:** MLflow
- **API Framework:** FastAPI
- **Model Serving:** Uvicorn
- **Containerization:** Docker

---

##  Project Structure

```
churn-ml-system/
│
├── api/
│   └── app.py                 # FastAPI inference service
│
├── data/
│   ├── raw/                   # Raw train/test data
│   └── processed/             # Processed features & preprocessor
│
├── models/
│   └── churn_model.pkl        # Trained model artifact
│
├── src/
│   ├── data_ingestion.py
│   ├── data_validation.py
│   ├── feature_engineering.py
│   ├── train.py
│   └── evaluate.py
│
├── docker/
│   └── Dockerfile
│
├── requirements.txt
└── README.md
```

---

##  Dataset
- **Dataset:** Telco Customer Churn (IBM)
- Contains customer demographics, subscription details, billing, and churn labels
- Includes both numerical and categorical features

---

##  Model Training & Evaluation

### Models Trained
- Logistic Regression (baseline)
- XGBoost (final selected model)

### Metrics Used
- ROC-AUC
- Accuracy

### Model Selection Rationale
XGBoost was selected due to:
- Better robustness to non-linear feature interactions
- Competitive ROC-AUC with higher accuracy
- Stability in production inference

All experiments are tracked using **MLflow**.

---

##  API Usage

### Health Check
```
GET /
```
Response:
```json
{
  "status": "API is running"
}
```

### Churn Prediction
```
POST /predict
```

Sample Request:
```json
{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "Yes",
  "tenure": 60,
  "PhoneService": "Yes",
  "InternetService": "DSL",
  "Contract": "Two year",
  "MonthlyCharges": 45.0,
  "TotalCharges": 2700.0
}
```

Sample Response:
```json
{
  "churn_prediction": "No",
  "churn_probability": 0.0163
}
```

---

##  Run with Docker

### Build Image
```bash
docker build -t churn-api -f docker/Dockerfile .
```

### Run Container (Detached Mode)
```bash
docker run -d -p 8000:8000 churn-api
```

### Access API Docs
```
http://127.0.0.1:8000/docs
```

---

##  Key Engineering Highlights

- End-to-end ML pipeline (not notebook-only)
- Data validation before training
- Persisted preprocessing for inference consistency
- Experiment tracking with MLflow
- REST API with schema validation
- Dockerized, cloud-ready deployment

---

##  Future Improvements

- Add data drift detection
- Introduce threshold tuning based on business cost
- Deploy on AWS/GCP
- Add authentication and request logging

---

##  Author

HariKrishnan A 
AI / Machine Learning Engineer