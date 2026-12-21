from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments._comparison import training_data_and_splits
from experiments.model_selection import classification_metrics
from src.config import FALSE_NEGATIVE_COST, FALSE_POSITIVE_COST, RESULTS_DIR
from src.selected_model import (
    build_selected_model, configuration_id, dropout_probabilities, load_selected_config,
    required_inputs, threshold_predictions,
)


SEMESTER = "Curricular units 1st sem"
APPROVED = f"{SEMESTER} (approved)"
ENROLLED = f"{SEMESTER} (enrolled)"
EVALUATIONS = f"{SEMESTER} (evaluations)"
GRADE = f"{SEMESTER} (grade)"
MISSING_RATES = (0.05, 0.10, 0.20, 0.30)
NOISE_RATES = (0.05, 0.10, 0.20)
SHIFT_RATES = (0.10, 0.20, 0.30)
UNSEEN_RATE = 0.10


def numerical_noise(validation, training, columns, standard_deviations, noise, rate):
    bounds = {
        "Previous qualification (grade)": (0, 200),
        "Admission grade": (0, 200),
        "Age at enrollment": (1, None),
        "Application order": (0, 9),
        GRADE: (0, 20),
    }
    corrupted = validation.copy()
    for index, column in enumerate(columns):
        values = validation[column] + noise[:, index] * standard_deviations[column] * rate
        if column in bounds:
            lower, upper = bounds[column]
        elif column.startswith(SEMESTER):
            lower, upper = 0, None
        else:
            lower, upper = training[column].min(), training[column].max()
        values = values.clip(lower=lower, upper=upper)
        if pd.api.types.is_integer_dtype(training[column]):
            values = values.round()
        corrupted[column] = values.astype(validation[column].dtype)

    for units in ("credited", "without evaluations"):
        column = f"{SEMESTER} ({units})"
        corrupted[column] = np.minimum(corrupted[column], corrupted[ENROLLED])
    corrupted[APPROVED] = corrupted[[APPROVED, ENROLLED, EVALUATIONS]].min(axis=1)
    minimum_grade = training.loc[training[GRADE] > 0, GRADE].min()
    corrupted[GRADE] = corrupted[GRADE].clip(lower=minimum_grade).where(corrupted[APPROVED] > 0, 0)
    return corrupted


def scenarios(validation, training, config, rng):
    yield "Clean", "clean", 0.0, validation.copy()

    cell_order = rng.permutation(validation.size)
    numeric_validation = validation.astype(float)
    for rate in MISSING_RATES:
        mask = np.zeros(validation.size, dtype=bool)
        mask[cell_order[:round(rate * validation.size)]] = True
        corrupted = numeric_validation.mask(mask.reshape(validation.shape))
        yield f"Missing {rate:.0%}", "missing", rate, corrupted

    numerical = config["preprocessing"]["numerical"]["features"]
    standard_deviations = training[numerical].std(ddof=0)
    noise = rng.standard_normal((len(validation), len(numerical)))
    for rate in NOISE_RATES:
        corrupted = numerical_noise(validation, training, numerical, standard_deviations, noise, rate)
        yield f"Noise {rate:.0%}", "noise", rate, corrupted

    for rate in SHIFT_RATES:
        corrupted = validation.copy()
        corrupted[APPROVED] = (validation[APPROVED] * (1 - rate)).round().astype(validation[APPROVED].dtype)
        corrupted[GRADE] = (validation[GRADE] * (1 - rate)).where(corrupted[APPROVED] > 0, 0)
        yield f"Academic shift {rate:.0%}", "shift", rate, corrupted

    categories = config["preprocessing"]["categorical"]["features"]
    categorical = validation.loc[:, categories]
    mask = np.zeros(categorical.size, dtype=bool)
    mask[rng.permutation(categorical.size)[:round(UNSEEN_RATE * categorical.size)]] = True
    unknown = training[categories].min().clip(upper=0) - 1
    corrupted = validation.copy()
    corrupted[categories] = categorical.mask(mask.reshape(categorical.shape), unknown, axis=1)
    yield f"Unseen categories {UNSEEN_RATE:.0%}", "unseen", UNSEEN_RATE, corrupted


def summarize(folds, threshold, config_id):
    metrics = ("accuracy", "precision", "recall", "f1", "roc_auc", "fp", "fn", "cost", "flagged_percent")
    rows = []
    clean = folds.loc[folds["scenario"] == "Clean"]
    for scenario, group in folds.groupby("scenario", sort=False):
        row = {
            "scenario": scenario, "family": group["family"].iat[0], "severity": group["severity"].iat[0],
            "threshold": threshold, "configuration_id": config_id, "records": int(group["records"].sum()),
        }
        for metric in metrics:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std(ddof=0)
            row[f"{metric}_change_vs_clean"] = group[metric].mean() - clean[metric].mean()
        for count in ("tp", "tn", "fp", "fn"):
            row[f"total_{count}"] = int(group[count].sum())
        row["total_cost"] = FALSE_NEGATIVE_COST * row["total_fn"] + FALSE_POSITIVE_COST * row["total_fp"]
        row["cost_change_vs_clean"] = row["total_cost"] - int(clean["cost"].sum())
        row["pooled_flagged_percent"] = 100 * (row["total_tp"] + row["total_fp"]) / row["records"]
        rows.append(row)
    return pd.DataFrame(rows)


def save_figures(summary):
    directory = RESULTS_DIR / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(12, 5.6), sharey=True, layout="constrained")
    for axis, (metric, label) in zip(axes, (("f1", "F1"), ("recall", "Recall"), ("roc_auc", "ROC-AUC"))):
        axis.errorbar(summary[f"{metric}_mean"], summary["scenario"], xerr=summary[f"{metric}_std"], fmt="o", capsize=3)
        axis.axvline(summary[f"{metric}_mean"].iat[0], color="0.55", linestyle=":")
        axis.set_xlabel(label)
        axis.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    figure.suptitle("Robustness on validation folds · mean ± one fold standard deviation")
    figure.savefig(directory / "robustness_comparison.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5.6), layout="constrained")
    weighted_fn = FALSE_NEGATIVE_COST * summary["total_fn"]
    axis.barh(summary["scenario"], weighted_fn, label="Weighted false negatives", color="tab:blue")
    axis.barh(summary["scenario"], FALSE_POSITIVE_COST * summary["total_fp"], left=weighted_fn,
              label="Weighted false positives", color="tab:orange")
    axis.axvline(summary["total_cost"].iat[0], color="0.35", linestyle=":", label="Clean cost")
    axis.invert_yaxis()
    axis.set(xlabel="Total error cost (5 × FN + FP)", title="Pooled validation error cost under corruption")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    figure.savefig(directory / "robustness_cost.png", dpi=180)
    plt.close(figure)


def main():
    start = perf_counter()
    config = load_selected_config()
    config_id = configuration_id(config)
    threshold = config["selected_threshold"]
    X, y, splits = training_data_and_splits()
    X = required_inputs(X, config["feature_list"])
    rows = []
    for fold, (training, validation) in enumerate(splits, 1):
        print(f"Evaluating robustness fold {fold}", flush=True)
        X_train, X_val = X.iloc[training], X.iloc[validation]
        y_val = y.iloc[validation]
        model = build_selected_model(config).fit(X_train, y.iloc[training])
        rng = np.random.default_rng(np.random.SeedSequence([config["random_seed"], fold]))
        for scenario, family, severity, corrupted in scenarios(X_val, X_train, config, rng):
            probabilities = dropout_probabilities(model, corrupted)
            predictions = threshold_predictions(probabilities, threshold)
            changed = ~(X_val.eq(corrupted) | (X_val.isna() & corrupted.isna()))
            rows.append({
                "scenario": scenario, "family": family, "severity": severity, "fold": fold,
                "threshold": threshold, "configuration_id": config_id, "records": len(y_val),
                "changed_cells": int(changed.to_numpy().sum()),
                "flagged_percent": 100 * predictions.mean(),
                **classification_metrics(y_val, predictions, probabilities),
            })

    folds = pd.DataFrame(rows)
    summary = summarize(folds, threshold, config_id)
    tables = RESULTS_DIR / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    folds.to_csv(tables / "robustness_fold_results.csv", index=False)
    summary.to_csv(tables / "robustness_results.csv", index=False)
    save_figures(summary)
    columns = ["scenario", "f1_mean", "roc_auc_mean", "total_fp", "total_fn", "total_cost", "cost_change_vs_clean"]
    print(summary[columns].round(4).to_string(index=False))
    print(f"Robustness testing completed in {perf_counter() - start:.2f}s.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
