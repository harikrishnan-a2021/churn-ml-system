import pandas as pd


class DataValidation:
    def __init__(self, train_path: str, test_path: str):
        self.train_path = train_path
        self.test_path = test_path

        # Expected schema (minimal but critical)
        self.required_columns = {
            "customerID",
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "tenure",
            "PhoneService",
            "InternetService",
            "Contract",
            "MonthlyCharges",
            "TotalCharges",
            "Churn"
        }

    def load_data(self):
        train_df = pd.read_csv(self.train_path)
        test_df = pd.read_csv(self.test_path)
        return train_df, test_df

    def validate_schema(self, df: pd.DataFrame):
        missing_cols = self.required_columns - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")

    def validate_target(self, df: pd.DataFrame):
        valid_labels = {"Yes", "No"}
        actual_labels = set(df["Churn"].unique())

        if not actual_labels.issubset(valid_labels):
            raise ValueError(f"Invalid churn labels found: {actual_labels}")

    def missing_value_report(self, df: pd.DataFrame, name: str):
        missing = df.isnull().sum()
        missing = missing[missing > 0]

        if not missing.empty:
            print(f"\n⚠️ Missing values in {name}:")
            print(missing)
        else:
            print(f"\n✅ No missing values in {name}")

    def run_validation(self):
        train_df, test_df = self.load_data()

        if train_df.empty or test_df.empty:
            raise ValueError("Train or test dataset is empty")

        for df, name in [(train_df, "TRAIN"), (test_df, "TEST")]:
            print(f"\n🔍 Validating {name} dataset...")
            self.validate_schema(df)
            self.validate_target(df)
            self.missing_value_report(df, name)

        print("\n✅ Data validation completed successfully")


if __name__ == "__main__":
    validator = DataValidation(
        train_path="data/raw/train.csv",
        test_path="data/raw/test.csv"
    )
    validator.run_validation()

