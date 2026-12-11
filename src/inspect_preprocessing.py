
import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DATA_DIR,
    TARGET_COLUMN,
)

from src.features import (
    MODEL_FEATURES,
    MODEL_NUMERICAL_FEATURES,
    MODEL_NOMINAL_FEATURES,
    MODEL_BINARY_FEATURES,
)

from src.preprocessing import build_preprocessor


def main():
    df = pd.read_csv(
        PROCESSED_DATA_DIR / "train.csv"
    )

    X = df[MODEL_FEATURES]
    y = df[TARGET_COLUMN]

    print("\n--- Original features ---")
    print("Input shape:", X.shape)
    print("Target shape:", y.shape)

    print("\n--- Feature groups ---")
    print("Numerical:", len(MODEL_NUMERICAL_FEATURES))
    print("Nominal:", len(MODEL_NOMINAL_FEATURES))
    print("Binary:", len(MODEL_BINARY_FEATURES))

    preprocessor = build_preprocessor(scale=True)

    X_transformed = preprocessor.fit_transform(X)

    print("\n--- Transformed features ---")
    print("Output shape:", X_transformed.shape)
    print("Data type:", X_transformed.dtype)
    print("Missing values:", np.isnan(X_transformed).sum())
    print("All finite:", np.isfinite(X_transformed).all())

    print("\n--- First transformed row ---")
    print(X_transformed[0])

    print("\n--- Transformed feature names ---")

    for name in preprocessor.get_feature_names_out():
        print(name)

    n_numeric = len(MODEL_NUMERICAL_FEATURES)

    numerical = X_transformed[:, :n_numeric]

    print("\n--- Scaled numerical means ---")
    print(np.round(numerical.mean(axis=0), 6))

    print("\n--- Scaled numerical standard deviations ---")
    print(np.round(numerical.std(axis=0), 6))


if __name__ == "__main__":
    main()
