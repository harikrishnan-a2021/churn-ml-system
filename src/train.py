import os
import joblib
import mlflow
import mlflow.sklearn
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from xgboost import XGBClassifier


class ModelTrainer:
    def __init__(self, data_dir: str, model_dir: str):
        self.data_dir = data_dir
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)

    def load_data(self):
        X_train = np.load(os.path.join(self.data_dir, "X_train.npy"))
        y_train = np.load(os.path.join(self.data_dir, "y_train.npy"))
        X_test = np.load(os.path.join(self.data_dir, "X_test.npy"))
        y_test = np.load(os.path.join(self.data_dir, "y_test.npy"))
        return X_train, y_train, X_test, y_test

    def train_logistic_regression(self, X_train, y_train):
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)
        return model

    def train_xgboost(self, X_train, y_train):
        model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42
        )
        model.fit(X_train, y_train)
        return model

    def evaluate(self, model, X_test, y_test):
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)

        auc = roc_auc_score(y_test, y_prob)
        acc = accuracy_score(y_test, y_pred)

        return auc, acc

    def run(self):
        X_train, y_train, X_test, y_test = self.load_data()

        mlflow.set_experiment("Churn_Prediction")

        # -------- Logistic Regression --------
        with mlflow.start_run(run_name="Logistic_Regression"):
            lr_model = self.train_logistic_regression(X_train, y_train)
            auc, acc = self.evaluate(lr_model, X_test, y_test)

            mlflow.log_metric("roc_auc", auc)
            mlflow.log_metric("accuracy", acc)
            mlflow.sklearn.log_model(lr_model, "model")

            print(f"Logistic Regression | AUC: {auc:.4f} | Acc: {acc:.4f}")

        # -------- XGBoost --------
        with mlflow.start_run(run_name="XGBoost"):
            xgb_model = self.train_xgboost(X_train, y_train)
            auc, acc = self.evaluate(xgb_model, X_test, y_test)

            mlflow.log_metric("roc_auc", auc)
            mlflow.log_metric("accuracy", acc)
            mlflow.sklearn.log_model(xgb_model, "model")

            print(f"XGBoost | AUC: {auc:.4f} | Acc: {acc:.4f}")

            # Save best model (XGBoost)
            joblib.dump(xgb_model, os.path.join(self.model_dir, "churn_model.pkl"))

        print("\n✅ Model training completed and best model saved")


if __name__ == "__main__":
    trainer = ModelTrainer(
        data_dir="data/processed",
        model_dir="models"
    )
    trainer.run()

