import os
import pandas as pd
from sklearn.model_selection import train_test_split


class DataIngestion:
    def __init__(self, data_url: str, output_dir: str):
        self.data_url = data_url
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def load_data(self) -> pd.DataFrame:
        df = pd.read_csv(self.data_url)
        return df

    def split_and_save(self, df: pd.DataFrame, test_size=0.2, random_state=42):
        train_df, test_df = train_test_split(
            df, test_size=test_size, random_state=random_state, stratify=df["Churn"]
        )

        train_path = os.path.join(self.output_dir, "train.csv")
        test_path = os.path.join(self.output_dir, "test.csv")

        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)

        print(f"Train data saved to {train_path}")
        print(f"Test data saved to {test_path}")


if __name__ == "__main__":
    DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

    OUTPUT_DIR = "data/raw"

    ingestion = DataIngestion(DATA_URL, OUTPUT_DIR)
    df = ingestion.load_data()
    ingestion.split_and_save(df)

