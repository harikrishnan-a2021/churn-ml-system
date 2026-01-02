import pandas as pd
import numpy as np
import os
import joblib

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class FeatureEngineering:
    def __init__(self, train_path: str, test_path: str, output_dir: str):
        self.train_path = train_path
        self.test_path = test_path
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.target_col = "Churn"

        self.numeric_features = [
            "tenure",
            "MonthlyCharges",
            "TotalCharges"
        ]

        self.categorical_features = [
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "PhoneService",
            "InternetService",
            "Contract"
        ]

    def load_data(self):
        train_df = pd.read_csv(self.train_path)
        test_df = pd.read_csv(self.test_path)
        return train_df, test_df

    def clean_data(self, df: pd.DataFrame):
        df = df.copy()

        # Convert TotalCharges to numeric (some values may be strings)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

        # Fill any newly created NaNs with median
        df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

        # Encode target
        df[self.target_col] = df[self.target_col].map({"Yes": 1, "No": 0})

        return df

    def build_preprocessor(self):
        numeric_pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler())
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, self.numeric_features),
                ("cat", categorical_pipeline, self.categorical_features)
            ]
        )

        return preprocessor

    def run(self):
        train_df, test_df = self.load_data()

        train_df = self.clean_data(train_df)
        test_df = self.clean_data(test_df)

        X_train = train_df.drop(columns=[self.target_col])
        y_train = train_df[self.target_col]

        X_test = test_df.drop(columns=[self.target_col])
        y_test = test_df[self.target_col]

        preprocessor = self.build_preprocessor()

        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        joblib.dump(preprocessor, os.path.join(self.output_dir, "preprocessor.pkl"))

        np.save(os.path.join(self.output_dir, "X_train.npy"), X_train_processed)
        np.save(os.path.join(self.output_dir, "y_train.npy"), y_train.values)

        np.save(os.path.join(self.output_dir, "X_test.npy"), X_test_processed)
        np.save(os.path.join(self.output_dir, "y_test.npy"), y_test.values)

        print("✅ Feature engineering completed and artifacts saved")


if __name__ == "__main__":
    fe = FeatureEngineering(
        train_path="data/raw/train.csv",
        test_path="data/raw/test.csv",
        output_dir="data/processed"
    )
    fe.run()

