import json
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from threadpoolctl import threadpool_limits

from experiments._comparison import training_data_and_splits
from experiments.feature_selection import ValidatedSelectKBest
from src.config import RESULTS_DIR
from src.evaluation import error_cost
from src.models.baselines import get_baselines
from src.models.classifiers import get_classifiers


def candidate_models():
    path = RESULTS_DIR / "tables" / "best_hyperparameters.json"
    best = json.loads(path.read_text(encoding="utf-8"))
    models = get_classifiers()
    candidates = {}
    for name in ("Logistic Regression", "KNN", "Decision Tree", "Random Forest", "SVM", "Gaussian Naive Bayes"):
        model = clone(models[name])
        model.set_params(**{f"classifier__{key}": value for key, value in best[name].items()})
        candidates[f"Tuned {name}"] = model

    candidates["Tuned KNN"].steps.insert(1, ("selector", ValidatedSelectKBest(k=20)))
    candidates["Decision Tree (depth 1)"] = models["Decision Tree"].set_params(classifier__max_depth=1)
    candidates["Untuned Gaussian Naive Bayes"] = models["Gaussian Naive Bayes"]
    return candidates


def out_of_fold_predictions(estimator, X, y, splits):
    results = []
    for fold, (train, validation) in enumerate(splits, 1):
        if np.intersect1d(train, validation).size:
            raise ValueError(f"Training and validation rows overlap in fold {fold}.")
        fitted = clone(estimator).fit(X.iloc[train], y.iloc[train])
        X_val = X.iloc[validation]
        if hasattr(fitted, "predict_proba"):
            positive = np.flatnonzero(fitted.classes_ == 1).item()
            scores = fitted.predict_proba(X_val)[:, positive]
            score_type = "probability"
        elif hasattr(fitted, "decision_function"):
            scores = fitted.decision_function(X_val)
            score_type = "decision_function"
        else:
            scores = np.nan
            score_type = "unavailable"

        results.append(pd.DataFrame({
            "row_index": validation,
            "fold": fold,
            "y_true": y.iloc[validation].to_numpy(),
            "y_pred": fitted.predict(X_val),
            "score": scores,
            "score_type": score_type,
        }))

    predictions = pd.concat(results, ignore_index=True).sort_values("row_index", ignore_index=True)
    if not np.array_equal(predictions["row_index"], np.arange(len(y))):
        raise ValueError("Out-of-fold predictions must cover every row exactly once.")
    return predictions


def classification_metrics(y_true, y_pred, scores=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "cost": int(error_cost(y_true, y_pred)),
    }
    if scores is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, scores)
    return metrics


def summarize_predictions(predictions):
    def metrics_for(rows):
        scores = None if rows["score_type"].iat[0] == "unavailable" else rows["score"]
        return {"roc_auc": np.nan, **classification_metrics(rows["y_true"], rows["y_pred"], scores)}

    folds = pd.DataFrame([
        {"fold": fold, **metrics_for(rows)} for fold, rows in predictions.groupby("fold")
    ])
    pooled = metrics_for(predictions)
    summary = {f"pooled_{metric}": value for metric, value in pooled.items()}
    for metric in pooled:
        summary[f"{metric}_mean"] = folds[metric].mean()
        summary[f"{metric}_std"] = folds[metric].std(ddof=0)
    return summary, folds


def save_comparison_plot(summary):
    rows = summary.sort_values("pooled_cost", ascending=False)
    colors = rows["kind"].map({"candidate": "tab:blue", "baseline": "#89949e"})
    figure, axes = plt.subplots(1, 4, figsize=(14, 5.8), sharey=True, layout="constrained")

    for axis, (metric, label) in zip(axes, (
        ("f1", "F1"), ("recall", "Recall"), ("roc_auc", "ROC-AUC"), ("cost", "Error cost"),
    )):
        bars = axis.barh(rows["model"], rows[f"pooled_{metric}"], color=colors)
        if metric == "roc_auc":
            axis.text(0.025, "Zero Approved Units", "Unavailable", va="center", fontsize=9)
        if metric == "cost":
            axis.bar_label(bars, labels=[f"{value:,}" for value in rows["pooled_cost"]], padding=3)
            axis.set_xlim(0, 1.26 * rows["pooled_cost"].max())
        else:
            axis.set_xlim(0, 1)
        axis.set_xlabel(label)
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=0.2)

    figure.suptitle("Pooled out-of-fold performance at the estimator decision rule")
    directory = RESULTS_DIR / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / "model_selection_comparison.png", dpi=180)
    plt.close(figure)


def main():
    start = perf_counter()
    X, y, splits = training_data_and_splits()
    candidates = candidate_models()
    baselines = get_baselines()
    baselines["Majority Class"] = baselines.pop("Dummy")
    summary_rows = []
    fold_rows = []
    prediction_rows = []

    for name, model in {**candidates, **baselines}.items():
        print(f"Evaluating {name}", flush=True)
        model_start = perf_counter()
        predictions = out_of_fold_predictions(model, X, y, splits)
        summary, folds = summarize_predictions(predictions)
        kind = "candidate" if name in candidates else "baseline"
        summary_rows.append({
            "model": name, "kind": kind, "score_type": predictions["score_type"].iat[0],
            "elapsed_seconds": perf_counter() - model_start, **summary,
        })
        fold_rows.append(folds.assign(model=name, kind=kind))
        prediction_rows.append(predictions.assign(model=name, kind=kind))

    summary = pd.DataFrame(summary_rows).sort_values("pooled_cost")
    tables = RESULTS_DIR / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables / "model_selection.csv", index=False)
    pd.concat(fold_rows, ignore_index=True).to_csv(tables / "model_selection_fold_results.csv", index=False)
    pd.concat(prediction_rows, ignore_index=True).to_csv(tables / "model_oof_predictions.csv", index=False)
    save_comparison_plot(summary)
    print(summary[["model", "f1_mean", "pooled_f1", "pooled_recall", "pooled_roc_auc", "pooled_cost"]]
          .round(4).to_string(index=False))
    print(f"Model selection experiment completed in {perf_counter() - start:.2f}s.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
