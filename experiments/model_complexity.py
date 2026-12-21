from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments._comparison import evaluate, training_data_and_splits
from experiments.feature_selection import ValidatedSelectKBest
from src.config import RESULTS_DIR
from src.models.classifiers import get_classifiers


def save_curve(results, filename, title, x_label):
    figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    x = range(len(results))

    for mean, std, label, color in (
        ("train_f1", "train_f1_std", "Training F1", "tab:blue"),
        ("f1_mean", "f1_std", "Validation F1", "tab:orange"),
    ):
        axis.plot(x, results[mean], marker="o", color=color, label=label)
        axis.fill_between(x, results[mean] - results[std], results[mean] + results[std],
                          color=color, alpha=0.18)

    axis.set_xticks(x, results["value"].astype(str))
    axis.set_xlabel(x_label)
    axis.set_ylabel("Mean F1 (bands: ±1 fold standard deviation)")
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    directory = RESULTS_DIR / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / filename, dpi=180)
    plt.close(figure)


def main():
    start = perf_counter()
    X, y, splits = training_data_and_splits()
    models = get_classifiers()
    models["KNN"].steps.insert(1, ("selector", ValidatedSelectKBest(k=20)))
    results = []

    for model, parameter, values in (
        ("Decision Tree", "max_depth", [1, 2, 3, 5, 10, 15, 20, None]),
        ("KNN", "n_neighbors", [1, 3, 5, 7, 11, 15, 21, 31, 51]),
    ):
        pipeline = models[model]
        for value in values:
            print(f"Evaluating {model} with {parameter}={value}", flush=True)
            configuration_start = perf_counter()
            pipeline.set_params(**{f"classifier__{parameter}": value})
            summary, _, _ = evaluate(pipeline, X, y, splits)
            results.append({
                "model": model,
                "parameter": parameter,
                "value": "Unlimited" if value is None else value,
                "elapsed_seconds": perf_counter() - configuration_start,
                **summary,
            })

    results = pd.DataFrame(results)
    tables = RESULTS_DIR / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    results.to_csv(tables / "model_complexity.csv", index=False)
    save_curve(results[results["model"] == "Decision Tree"], "decision_tree_complexity.png",
               "Decision tree validation curve", "Maximum tree depth")
    save_curve(results[results["model"] == "KNN"], "knn_complexity.png",
               "KNN validation curve", "Number of neighbors")
    print(f"Model complexity experiment completed in {perf_counter() - start:.2f}s.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
