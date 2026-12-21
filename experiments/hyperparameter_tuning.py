import json
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits

from experiments._comparison import evaluate, training_data_and_splits
from experiments.feature_selection import ValidatedSelectKBest
from src.config import RESULTS_DIR
from src.evaluation import get_scoring
from src.models.classifiers import get_classifiers


PARAMETER_GRIDS = {
    "KNN": {
        "n_neighbors": [3, 5, 7, 11, 15, 21],
        "weights": ["uniform", "distance"],
    },
    "Logistic Regression": {"C": [0.01, 0.1, 1, 10, 100]},
    "Decision Tree": {
        "max_depth": [3, 5, 10, 15, None],
        "min_samples_leaf": [1, 5, 10, 20],
    },
    "Random Forest": {
        "n_estimators": [100, 200],
        "max_depth": [5, 10, None],
        "min_samples_leaf": [1, 5, 10],
    },
    "SVM": {"C": [0.1, 1, 10], "gamma": ["scale", 0.01, 0.1]},
    "Gaussian Naive Bayes": {"var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5]},
}


def summarize_search(search, name, scoring):
    scores = pd.DataFrame(search.cv_results_)
    splits = range(search.n_splits_)
    for column in scores.filter(regex=r"^(split\d+|mean)_(test|train)_cost$"):
        scores[column] = -scores[column]

    train_f1 = scores[[f"split{i}_train_f1" for i in splits]].to_numpy()
    validation_f1 = scores[[f"split{i}_test_f1" for i in splits]].to_numpy()
    fold_costs = scores[[f"split{i}_test_cost" for i in splits]]
    scores["train_validation_f1_gap"] = scores["mean_train_f1"] - scores["mean_test_f1"]
    scores["std_train_validation_f1_gap"] = (train_f1 - validation_f1).std(axis=1)
    scores["total_validation_cost"] = fold_costs.sum(axis=1, min_count=search.n_splits_).astype("Int64")

    required_scores = [f"mean_test_{metric}" for metric in scoring] + ["mean_train_f1"]
    complete = np.isfinite(scores[required_scores]).all(axis=1)
    if not complete.any():
        raise RuntimeError(f"No complete cross-validation results for {name}.")
    best_index = scores.loc[complete, "mean_test_f1"].idxmax()
    scores["status"] = np.where(complete, "complete", "incomplete")
    scores["selected"] = scores.index == best_index
    scores.insert(0, "model", name)
    scores["params"] = scores["params"].map(lambda params: json.dumps({
        key.removeprefix("classifier__"): value for key, value in params.items()
    }, sort_keys=True))

    best = scores.loc[best_index]
    summary = {
        f"{metric}_{stat}": best[f"{stat}_test_{metric}"]
        for metric in scoring
        for stat in ("mean", "std")
    }
    summary.update(
        train_f1=best["mean_train_f1"],
        train_f1_std=best["std_train_f1"],
        f1_gap=best["train_validation_f1_gap"],
        f1_gap_std=best["std_train_validation_f1_gap"],
        fit_time_mean=best["mean_fit_time"],
        total_validation_cost=int(best["total_validation_cost"]),
    )
    return scores, summary, json.loads(best["params"])


def save_plot(results):
    models = list(PARAMETER_GRIDS)
    positions = np.arange(len(models))
    figure, axis = plt.subplots(figsize=(9, 5), layout="constrained")

    for configuration, label, offset, marker in (
        ("Untuned", "Untuned (same features)", -0.13, "o"),
        ("Tuned", "Tuned", 0.13, "s"),
        ("Original KNN", "Original KNN (all features)", -0.36, "D"),
    ):
        rows = results[results["configuration"] == configuration].set_index("model")
        axis.errorbar(
            rows["f1_mean"],
            [positions[models.index(model)] + offset for model in rows.index],
            xerr=rows["f1_std"],
            fmt=marker,
            capsize=3,
            label=label,
        )

    axis.set_yticks(positions, models)
    axis.set_ylim(len(models) - 0.5, -0.6)
    axis.set_xlabel("Mean validation F1 (±1 fold standard deviation)")
    axis.set_title("Untuned vs. tuned F1 on model-selection folds")
    axis.grid(axis="x", alpha=0.25)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    directory = RESULTS_DIR / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / "tuning_comparison.png", dpi=180)
    plt.close(figure)


def main():
    start = perf_counter()
    X, y, splits = training_data_and_splits()
    models = get_classifiers()
    scoring = get_scoring()
    results = []
    search_results = []
    best_parameters = {}

    for name, grid in PARAMETER_GRIDS.items():
        pipeline = models[name]
        classifier_params = pipeline.named_steps["classifier"].get_params()
        baseline_parameters = json.dumps({parameter: classifier_params[parameter] for parameter in grid})
        if name == "KNN":
            print("Evaluating original KNN with all transformed features", flush=True)
            baseline_start = perf_counter()
            summary, _, _ = evaluate(pipeline, X, y, splits)
            results.append({
                "model": name, "configuration": "Original KNN", "features": "All",
                "parameters": baseline_parameters,
                "elapsed_seconds": perf_counter() - baseline_start, **summary,
            })
            pipeline.steps.insert(1, ("selector", ValidatedSelectKBest(k=20)))

        features = "Top 20" if name == "KNN" else "All"
        print(f"Evaluating untuned {name}", flush=True)
        baseline_start = perf_counter()
        summary, _, _ = evaluate(pipeline, X, y, splits)
        results.append({
            "model": name, "configuration": "Untuned", "features": features,
            "parameters": baseline_parameters,
            "elapsed_seconds": perf_counter() - baseline_start, **summary,
        })

        print(f"Searching {name}", flush=True)
        search = GridSearchCV(
            pipeline,
            {f"classifier__{parameter}": values for parameter, values in grid.items()},
            cv=splits,
            scoring=scoring,
            refit=False,
            return_train_score=True,
            n_jobs=4,
        )
        search_start = perf_counter()
        search.fit(X, y)
        elapsed = perf_counter() - search_start
        scores, summary, parameters = summarize_search(search, name, scoring)
        best_parameters[name] = parameters
        search_results.append(scores)
        results.append({
            "model": name, "configuration": "Tuned", "features": features,
            "parameters": json.dumps(parameters), "elapsed_seconds": elapsed, **summary,
        })
        print(f"{name}: best F1 {summary['f1_mean']:.4f} in {elapsed:.2f}s, {parameters}", flush=True)

    comparison = pd.DataFrame(results)
    tables = RESULTS_DIR / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(tables / "tuning_comparison.csv", index=False)
    pd.concat(search_results, ignore_index=True).to_csv(tables / "tuning_search_results.csv", index=False)
    (tables / "best_hyperparameters.json").write_text(
        json.dumps(best_parameters, indent=2) + "\n", encoding="utf-8"
    )
    save_plot(comparison)
    print(f"Tuning experiment completed in {perf_counter() - start:.2f}s.")


if __name__ == "__main__":
    with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
        main()
