"""Shared training-only evaluation for the preprocessing experiments."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import CV_FOLDS, PROCESSED_DATA_DIR, RANDOM_STATE, RESULTS_DIR, TARGET_COLUMN
from src.evaluation import get_scoring
from src.features import MODEL_FEATURES


def training_data_and_splits():
    data = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    features = data[MODEL_FEATURES]
    target = data[TARGET_COLUMN]
    splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    return features, target, list(splitter.split(features, target))


def evaluate(pipeline, features, target, splits, *, return_estimators=False):
    scoring = get_scoring()
    scores = cross_validate(
        pipeline,
        features,
        target,
        cv=splits,
        scoring=scoring,
        return_train_score=True,
        return_estimator=return_estimators,
        n_jobs=1,
        error_score="raise",
    )

    folds = pd.DataFrame({metric: scores[f"test_{metric}"] for metric in scoring})
    folds["cost"] = -folds["cost"]
    folds["train_f1"] = scores["train_f1"]
    folds["f1_gap"] = folds["train_f1"] - folds["f1"]
    folds["fit_time"] = scores["fit_time"]
    folds.insert(0, "fold", range(1, len(splits) + 1))

    summary = {}
    for metric in scoring:
        summary[f"{metric}_mean"] = folds[metric].mean()
        summary[f"{metric}_std"] = folds[metric].std(ddof=0)
    summary["train_f1"] = folds["train_f1"].mean()
    summary["train_f1_std"] = folds["train_f1"].std(ddof=0)
    summary["f1_gap"] = folds["f1_gap"].mean()
    summary["f1_gap_std"] = folds["f1_gap"].std(ddof=0)
    summary["fit_time_mean"] = folds["fit_time"].mean()
    summary["total_validation_cost"] = int(folds["cost"].sum())

    return summary, folds, scores.get("estimator", ())


def save_tables(stem, summary, folds):
    directory = RESULTS_DIR / "tables"
    directory.mkdir(parents=True, exist_ok=True)
    summary.to_csv(directory / f"{stem}_comparison.csv", index=False)
    folds.to_csv(directory / f"{stem}_fold_results.csv", index=False)


def save_plot(stem, summary, configuration, title):
    directory = RESULTS_DIR / "figures"
    directory.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    figure.suptitle(title)
    for axis, (metric, label) in zip(axes, [("f1", "F1-score"), ("roc_auc", "ROC-AUC")]):
        for model, rows in summary.groupby("model", sort=False):
            axis.errorbar(
                rows[configuration],
                rows[f"{metric}_mean"],
                yerr=rows[f"{metric}_std"],
                marker="o",
                capsize=4,
                label=model,
            )
        axis.set_ylabel(f"Validation {label}")
        axis.grid(axis="y", alpha=0.25)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    figure.savefig(directory / f"{stem}.png", dpi=180)
    plt.close(figure)
