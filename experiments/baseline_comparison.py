
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
)

from src.config import (
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    TARGET_COLUMN,
    RANDOM_STATE,
    CV_FOLDS,
)

from src.features import MODEL_FEATURES

from src.models.baselines import get_baselines
from src.models.classifiers import get_classifiers

from src.evaluation import get_scoring


def main():
    # Load training data only.
    df = pd.read_csv(
        PROCESSED_DATA_DIR / "train.csv"
    )

    X = df[MODEL_FEATURES]
    y = df[TARGET_COLUMN]

    print("Training shape:", X.shape)
    print("Target shape:", y.shape)

    # Identical folds for all models.
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    splits = list(cv.split(X, y))

    models = {
        **get_baselines(),
        **get_classifiers(),
    }

    results = []
    fold_results = []

    for name, model in models.items():

        print(f"\nEvaluating: {name}")

        # The manually defined rule does not
        # provide continuous prediction scores.
        include_auc = (
            name != "Zero Approved Units"
        )

        scores = cross_validate(
            estimator=model,
            X=X,
            y=y,
            cv=splits,
            scoring=get_scoring(include_auc),
            return_train_score=True,
            n_jobs=1,
            error_score="raise",
        )

        result = {"model": name}

        metrics = [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "cost",
        ]

        for metric in metrics:
            key = f"test_{metric}"

            if key not in scores:
                result[f"{metric}_mean"] = np.nan
                result[f"{metric}_std"] = np.nan
                continue

            values = scores[key]

            if metric == "cost":
                values = -values

            result[f"{metric}_mean"] = (
                values.mean()
            )

            result[f"{metric}_std"] = (
                values.std()
            )

        result["train_f1"] = (
            scores["train_f1"].mean()
        )

        result["f1_gap"] = (
            result["train_f1"]
            - result["f1_mean"]
        )

        result["fit_time_mean"] = (
            scores["fit_time"].mean()
        )

        result["total_validation_cost"] = (
            -scores["test_cost"].sum()
        )

        results.append(result)

        for fold in range(CV_FOLDS):
            row = {
                "model": name,
                "fold": fold + 1,
            }

            for metric in metrics:
                key = f"test_{metric}"

                if key in scores:
                    value = scores[key][fold]

                    if metric == "cost":
                        value = -value

                    row[metric] = value

            row["train_f1"] = (
                scores["train_f1"][fold]
            )

            fold_results.append(row)

        print(
            f"Accuracy: "
            f"{result['accuracy_mean']:.4f}"
        )

        print(
            f"Precision: "
            f"{result['precision_mean']:.4f}"
        )

        print(
            f"Recall: "
            f"{result['recall_mean']:.4f}"
        )

        print(
            f"F1: "
            f"{result['f1_mean']:.4f}"
        )

        print(
            f"ROC-AUC: "
            f"{result['roc_auc_mean']:.4f}"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "f1_mean",
        ascending=False,
    )

    tables_dir = RESULTS_DIR / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        tables_dir / "baseline_comparison.csv",
        index=False,
    )

    pd.DataFrame(fold_results).to_csv(
        tables_dir / "baseline_fold_results.csv",
        index=False,
    )

    columns = [
        "model",
        "accuracy_mean",
        "precision_mean",
        "recall_mean",
        "f1_mean",
        "roc_auc_mean",
        "train_f1",
        "f1_gap",
        "total_validation_cost",
    ]

    print("\n--- Final model comparison ---")

    print(
        results_df[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
