
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    RAW_DATA_PATH,
    PROCESSED_DATA_DIR,
    TARGET_COLUMN,
    RANDOM_STATE,
    TEST_SIZE,
)


def split_data():
    df = pd.read_csv(RAW_DATA_PATH)

    # Validate original target labels
    expected_labels = {"Dropout", "Graduate", "Enrolled"}

    if set(df[TARGET_COLUMN].unique()) != expected_labels:
        raise ValueError("Unexpected target labels")

    # Convert to binary classification
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({
        "Dropout": 1,
        "Graduate": 0,
        "Enrolled": 0,
    })

    # Create a reproducible stratified split
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COLUMN],
    )

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_df.to_csv(
        PROCESSED_DATA_DIR / "train.csv",
        index=False,
    )

    test_df.to_csv(
        PROCESSED_DATA_DIR / "test.csv",
        index=False,
    )

    print("Training set:", train_df.shape)
    print("Testing set:", test_df.shape)

    print("\nTraining class proportions:")
    print(train_df[TARGET_COLUMN].value_counts(normalize=True))

    print("\nTesting class proportions:")
    print(test_df[TARGET_COLUMN].value_counts(normalize=True))


if __name__ == "__main__":
    split_data()
