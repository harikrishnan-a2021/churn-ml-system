# Churn Prediction ML System (End-to-End, Cloud-Deployed)

An end-to-end Machine Learning system for predicting customer churn, covering the complete ML lifecycle — from data ingestion and model training to API serving, containerization, and cloud deployment on **Google Cloud Run**.

This project demonstrates how a real-world ML model is **built, tracked, deployed, and served at scale**.

---

##  Problem Statement

Customer churn occurs when users stop using a company’s product or service. Predicting churn in advance enables businesses to take proactive retention actions and reduce revenue loss.

The goal of this system is to **predict whether a customer is likely to churn** based on demographic, service usage, and billing information.

---

##  Solution Overview

This project implements a **production-grade ML architecture**:

- Modular data pipeline
- Feature engineering and preprocessing
- Model training with evaluation
- Experiment tracking using MLflow
- REST API for real-time predictions
- Dockerized application
- Deployed to Google Cloud Run

---

**ML Framing:**
- Binary classification problem
- Output: churn probability + churn decision

---

## System Architecture

```
CSV Data
  │
  ▼
Data Ingestion
  │
  ▼
Data Validation
  │
  ▼
Feature Engineering
  │
  ▼
Model Training (XGBoost)
  │
  ▼
MLflow Experiment Tracking
  │
  ▼
Saved Model Artifacts
  │
  ▼
FastAPI Inference Service
  │
  ▼
Docker Container
  │
  ▼
Google Cloud Run (Auto-scaling API)
```

---

## Tech Stack

- **Programming Language:** Python 3.9  
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost  
- **Experiment Tracking:** MLflow  
- **API Framework:** FastAPI  
- **Model Serving:** Uvicorn
- **Containerization:** Docker  
- **Cloud Platform:** Google Cloud Platform (Cloud Run)  
- **Version Control:** Git & GitHub  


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
├── mlruns/          # gitignored
│
├── tests/
├── requirements.txt
└── README.md
└── .gitignore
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
XGBoost was selected as the final model due to its strong performance on tabular data,
robust handling of non-linear feature interactions, and stable inference behavior in production.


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

## Cloud Deployment (Google Cloud Run)
- Docker image pushed to Google Artifact Registry
- Deployed on Google Cloud Run
- Stateless, auto-scaling service
- Public HTTPS endpoint enabled

### Live API (Swagger UI):
```
https://churn-api-502591094016.us-central1.run.app/docs
```


##  Key Engineering Highlights

- Designed an end-to-end, modular ML pipeline covering data ingestion, validation, feature engineering, training, and inference.
- Ensured training–inference consistency by persisting and reusing the same preprocessing pipeline during model serving.
- Tracked experiments, metrics, and model versions using MLflow to enable reproducibility and model comparison.
- Built a production-ready REST API using FastAPI with schema validation and automatic API documentation.
- Containerized the inference service using Docker for environment-agnostic deployment.
- Handled cross-architecture container builds (ARM → amd64) to support deployment from Apple Silicon to cloud infrastructure.
- Deployed the ML service to Google Cloud Run with auto-scaling, public HTTPS access, and zero idle cost.
- Implemented cost controls and security best practices using GCP budgets and stateless service design.


---

##  Future Improvements

- CI/CD pipeline using GitHub Actions
- Automated model retraining
- Feature store integration
- API authentication and authorization
- Kubernetes (GKE) deployment
- Monitoring and logging

---

##  Author

**HariKrishnan A** 
AI / Machine Learning Engineer
