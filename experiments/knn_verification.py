
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
)

from src.config import (
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    TARGET_COLUMN,
    RANDOM_STATE,
    CV_FOLDS,
)

from src.features import MODEL_FEATURES
from src.preprocessing import build_preprocessor
from src.models.knn_scratch import KNNFromScratch


def main():
    df = pd.read_csv(
        PROCESSED_DATA_DIR / "train.csv"
    )

    X = df[MODEL_FEATURES]
    y = df[TARGET_COLUMN].to_numpy()

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = []

    total_matches = 0
    total_predictions = 0

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y),
        start=1,
    ):
        print(f"\n--- Fold {fold} ---")

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y[train_idx]
        y_val = y[val_idx]

        # Fit preprocessing only on the training fold.
        preprocessor = build_preprocessor(scale=True)

        X_train = preprocessor.fit_transform(X_train)
        X_val = preprocessor.transform(X_val)

        scratch_model = KNNFromScratch(
            n_neighbors=5,
        )

        sklearn_model = KNeighborsClassifier(
            n_neighbors=5,
            metric="euclidean",
            weights="uniform",
            algorithm="brute",
            n_jobs=1,
        )

        start = perf_counter()
        scratch_model.fit(X_train, y_train)
        scratch_fit_time = perf_counter() - start

        start = perf_counter()
        sklearn_model.fit(X_train, y_train)
        sklearn_fit_time = perf_counter() - start

        start = perf_counter()
        scratch_pred = scratch_model.predict(X_val)
        scratch_predict_time = perf_counter() - start

        start = perf_counter()
        sklearn_pred = sklearn_model.predict(X_val)
        sklearn_predict_time = perf_counter() - start

        scratch_proba = scratch_model.predict_proba(
            X_val
        )

        sklearn_proba = sklearn_model.predict_proba(
            X_val
        )

        matches = np.sum(
            scratch_pred == sklearn_pred
        )

        agreement = matches / len(y_val)

        probability_agreement = np.mean(
            np.all(
                np.isclose(
                    scratch_proba,
                    sklearn_proba,
                ),
                axis=1,
            )
        )

        total_matches += matches
        total_predictions += len(y_val)

        result = {
            "fold": fold,

            "scratch_accuracy": accuracy_score(
                y_val, scratch_pred
            ),

            "sklearn_accuracy": accuracy_score(
                y_val, sklearn_pred
            ),

            "scratch_f1": f1_score(
                y_val, scratch_pred,
                zero_division=0,
            ),

            "sklearn_f1": f1_score(
                y_val, sklearn_pred,
                zero_division=0,
            ),

            "scratch_recall": recall_score(
                y_val, scratch_pred,
                zero_division=0,
            ),

            "sklearn_recall": recall_score(
                y_val, sklearn_pred,
                zero_division=0,
            ),

            "prediction_agreement": agreement,

            "probability_agreement":
                probability_agreement,

            "mismatched_predictions":
                len(y_val) - matches,

            "scratch_fit_time": scratch_fit_time,

            "sklearn_fit_time": sklearn_fit_time,

            "scratch_predict_time":
                scratch_predict_time,

            "sklearn_predict_time":
                sklearn_predict_time,
        }

        results.append(result)

        print(f"Validation samples: {len(y_val)}")

        print(
            f"Scratch accuracy: "
            f"{result['scratch_accuracy']:.4f}"
        )

        print(
            f"Sklearn accuracy: "
            f"{result['sklearn_accuracy']:.4f}"
        )

        print(
            f"Prediction agreement: "
            f"{agreement:.2%}"
        )

        print(
            f"Probability agreement: "
            f"{probability_agreement:.2%}"
        )

        print(
            f"Mismatched predictions: "
            f"{len(y_val) - matches}"
        )

        print(
            f"Scratch prediction time: "
            f"{scratch_predict_time:.4f}s"
        )

        print(
            f"Sklearn prediction time: "
            f"{sklearn_predict_time:.4f}s"
        )

    results_df = pd.DataFrame(results)

    tables_dir = RESULTS_DIR / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        tables_dir / "knn_verification.csv",
        index=False,
    )

    print("\n--- Average results ---")

    print(
        results_df.drop(columns="fold")
        .mean()
        .round(6)
        .to_string()
    )

    print("\n--- Overall agreement ---")

    print(
        f"Matching predictions: "
        f"{total_matches}/{total_predictions}"
    )

    print(
        f"Overall prediction agreement: "
        f"{total_matches / total_predictions:.2%}"
    )


if __name__ == "__main__":
    main()
