
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "raw" / "students.csv"


def download_dataset():
    dataset = fetch_ucirepo(id=697)

    features = dataset.data.features
    target = dataset.data.targets

    df = pd.concat([features, target], axis=1)

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)

    print(f"Dataset saved to: {DATA_PATH}")
    print(f"Dataset shape: {df.shape}")
    print("\nTarget distribution:")
    print(target.value_counts())

    return df


if __name__ == "__main__":
    download_dataset()
