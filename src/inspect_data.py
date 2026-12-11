
import pandas as pd

from src.config import RAW_DATA_PATH, TARGET_COLUMN


def inspect_data():
    df = pd.read_csv(RAW_DATA_PATH)

    print("\n--- Dataset dimensions ---")
    print(df.shape)

    print("\n--- First five records ---")
    print(df.head())

    print("\n--- Column names ---")
    for i, column in enumerate(df.columns, start=1):
        print(f"{i}. {column}")

    print("\n--- Data types ---")
    print(df.dtypes)

    print("\n--- Missing values ---")
    print(df.isnull().sum())

    print("\n--- Duplicate records ---")
    print(df.duplicated().sum())

    print("\n--- Target distribution ---")
    print(df[TARGET_COLUMN].value_counts())

    print("\n--- Target percentages ---")
    print(df[TARGET_COLUMN].value_counts(normalize=True) * 100)


if __name__ == "__main__":
    inspect_data()
