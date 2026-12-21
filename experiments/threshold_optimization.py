import json
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from experiments._comparison import training_data_and_splits
from experiments.model_selection import candidate_models, classification_metrics, out_of_fold_predictions
from src.config import ARTIFACTS_DIR, CV_FOLDS, FALSE_NEGATIVE_COST, FALSE_POSITIVE_COST, RANDOM_STATE, RESULTS_DIR
from src.features import MODEL_FEATURES


DEFAULT_THRESHOLD = 0.50
COST_RATIOS = (1, 2, 5, 10)
THRESHOLDS = np.arange(101) / 100


def threshold_table(name, y, probabilities):
    results = []
    for threshold in THRESHOLDS:
        prediction = probabilities >= threshold
        metrics = classification_metrics(y, prediction)
        flagged = metrics["tp"] + metrics["fp"]
        results.append({
            "model": name, "threshold": threshold, **metrics,
            "flagged": flagged, "flagged_percent": 100 * flagged / len(y),
        })
    return pd.DataFrame(results)


def best_cost(rows, column="cost"):
    return rows.sort_values([column, "recall", "precision", "threshold"],
                            ascending=[True, False, False, True]).iloc[0]


def compare_thresholds(rows, always_cost):
    default = rows.loc[rows["threshold"] == DEFAULT_THRESHOLD].iloc[0]
    maximum_f1 = rows.sort_values(["f1", "cost", "recall", "precision", "threshold"],
                                  ascending=[False, True, False, False, True]).iloc[0]
    results = []
    for setting, row in (("default", default), ("max_f1", maximum_f1), ("min_cost", best_cost(rows))):
        results.append({
            **row.to_dict(), "setting": setting,
            "cost_reduction_vs_default": int(default["cost"] - row["cost"]),
            "recall_change_vs_default": row["recall"] - default["recall"],
            "additional_fp_vs_default": int(row["fp"] - default["fp"]),
            "fewer_fn_vs_default": int(default["fn"] - row["fn"]),
            "always_dropout_cost": always_cost,
            "cost_reduction_vs_always_dropout": int(always_cost - row["cost"]),
        })
    return results


def cost_sensitivity(rows, always_fp):
    results = []
    for ratio in COST_RATIOS:
        scenarios = rows.assign(scenario_cost=ratio * rows["fn"] + rows["fp"])
        best = best_cost(scenarios, "scenario_cost")
        default = scenarios.loc[scenarios["threshold"] == DEFAULT_THRESHOLD].iloc[0]
        results.append({
            **best.drop(labels=["cost"]).to_dict(), "fn_to_fp_ratio": ratio,
            "default_scenario_cost": int(default["scenario_cost"]),
            "cost_reduction_vs_default": int(default["scenario_cost"] - best["scenario_cost"]),
            "always_dropout_cost": always_fp,
            "cost_reduction_vs_always_dropout": int(always_fp - best["scenario_cost"]),
        })
    return results


def save_figures(search, comparison, calibration, reliability, selected):
    directory = RESULTS_DIR / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    models = list(reliability)
    short_names = {name: name.removeprefix("Tuned ") for name in models}
    short_names["Tuned Gaussian Naive Bayes"] = "Tuned Gaussian NB"
    short_names["Untuned Gaussian Naive Bayes"] = "Untuned Gaussian NB"

    figure, axis = plt.subplots(figsize=(10, 5.5), layout="constrained")
    for name, rows in search.groupby("model", sort=False):
        axis.plot(rows["threshold"], rows["cost"], label=short_names[name])
    axis.axhline(selected["always_dropout_cost"], color="black", linestyle="--", label="Always Dropout")
    axis.axvline(DEFAULT_THRESHOLD, color="0.5", linestyle=":")
    axis.scatter(selected["threshold"], selected["cost"], color="black", marker="*", s=150, zorder=5)
    axis.set(xlabel="Probability threshold", ylabel="Total error cost (5 × FN + FP)",
             title="Out-of-fold error cost across decision thresholds")
    axis.grid(alpha=0.2)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    figure.savefig(directory / "threshold_cost_curve.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(2, 4, figsize=(13, 6), sharex=True, sharey=True, layout="constrained")
    for index, (axis, name) in enumerate(zip(axes.flat, models)):
        rows = search[search["model"] == name]
        operating_points = comparison[comparison["model"] == name].set_index("setting")
        axis.plot(rows["recall"], rows["precision"], color="tab:blue")
        for setting, marker, color, label in (
            ("default", "o", "0.35", "Default 0.50"),
            ("min_cost", "D", "tab:orange", "Minimum cost"),
        ):
            row = operating_points.loc[setting]
            axis.scatter(row["recall"], row["precision"], marker=marker, color=color, label=label, zorder=3)
        axis.set_title(short_names[name], fontsize=10)
        axis.set(xlim=(-0.04, 1.04), ylim=(-0.04, 1.04))
        axis.grid(alpha=0.2)
        if index == 0:
            axis.legend(loc="lower left", fontsize=8)
    figure.suptitle("Precision and recall across the threshold grid")
    figure.supxlabel("Recall")
    figure.supylabel("Precision")
    figure.savefig(directory / "threshold_precision_recall.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(4, 4, figsize=(12, 11), layout="constrained")
    max_count = comparison.loc[comparison["setting"] != "always_dropout", ["tn", "fp", "fn", "tp"]].max().max()
    for index, name in enumerate(models):
        operating_points = comparison[comparison["model"] == name].set_index("setting")
        for axis, setting, label in zip(axes.flat[2 * index:2 * index + 2],
                                        ("default", "min_cost"), ("Default", "Minimum cost")):
            row = operating_points.loc[setting]
            matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=int)
            axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max_count)
            for (i, j), count in np.ndenumerate(matrix):
                axis.text(j, i, f"{count:,}", ha="center", va="center",
                          color="white" if count > 0.55 * max_count else "black")
            axis.set_xticks([0, 1], ["0", "1"])
            axis.set_yticks([0, 1], ["0", "1"])
            axis.set_title(f"{short_names[name]} · {label} {row['threshold']:.2f}", fontsize=9)
    figure.suptitle("Out-of-fold confusion matrices")
    figure.supxlabel("Predicted class")
    figure.supylabel("Actual class")
    figure.savefig(directory / "threshold_confusion_matrices.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(2, 4, figsize=(13, 6), sharex=True, sharey=True, layout="constrained")
    brier_scores = calibration.set_index("model")["brier_score"]
    for axis, name in zip(axes.flat, models):
        fraction_positive, mean_probability = reliability[name]
        axis.plot([0, 1], [0, 1], color="0.5", linestyle="--")
        axis.plot(mean_probability, fraction_positive, marker="o", color="tab:blue")
        axis.set_title(f"{short_names[name]}\nBrier {brier_scores[name]:.4f}", fontsize=10)
        axis.set(xlim=(-0.04, 1.04), ylim=(-0.04, 1.04))
        axis.grid(alpha=0.2)
    figure.suptitle("Out-of-fold reliability by probability bin")
    figure.supxlabel("Mean predicted probability of dropout")
    figure.supylabel("Observed dropout fraction")
    figure.savefig(directory / "calibration_curves.png", dpi=180)
    plt.close(figure)


def save_selected_config(selected, default, pipeline, samples):
    classifier = pipeline.named_steps["classifier"]
    preprocessor = pipeline.named_steps["preprocessor"]
    preprocessing = {}
    for name, steps, columns in preprocessor.transformers:
        preprocessing[name] = {"features": columns, "imputation": steps["imputer"].strategy}
        if "scaler" in steps.named_steps:
            preprocessing[name]["scaling"] = type(steps["scaler"]).__name__
        if "encoder" in steps.named_steps:
            encoder = steps["encoder"]
            preprocessing[name]["encoding"] = type(encoder).__name__
            preprocessing[name]["handle_unknown"] = encoder.handle_unknown

    selector = pipeline.named_steps.get("selector")
    calibration = None if hasattr(pipeline, "predict_proba") else {
        "method": "sigmoid", "internal_cv_folds": CV_FOLDS, "shuffle": True, "ensemble": False,
    }
    metrics = ["accuracy", "precision", "recall", "f1", "tp", "tn", "fp", "fn", "cost", "flagged", "flagged_percent"]
    config = {
        "model_name": selected["model"],
        "estimator": type(classifier).__name__,
        "hyperparameters": classifier.get_params(deep=False),
        "preprocessing": preprocessing,
        "feature_selection": None if selector is None else {"method": "SelectKBest", "score_func": "f_classif", "k": selector.k},
        "calibration": calibration,
        "selected_threshold": float(selected["threshold"]),
        "prediction_rule": "Dropout=1 when probability is greater than or equal to the threshold",
        "cost_assumptions": {
            "false_negative": FALSE_NEGATIVE_COST, "false_positive": FALSE_POSITIVE_COST,
            "sensitivity_fn_to_fp_ratios": list(COST_RATIOS), "units": "assumed decision-support cost",
        },
        "random_seed": RANDOM_STATE,
        "feature_list": MODEL_FEATURES,
        "training_only_validation_results": {
            "samples": samples, "folds": CV_FOLDS, "strategy": "stratified shuffled out-of-fold",
            "roc_auc": float(selected["roc_auc"]), "brier_score": float(selected["brier_score"]),
            "default_threshold": DEFAULT_THRESHOLD, "default_metrics": default[metrics].to_dict(),
            "selected_metrics": selected[metrics].to_dict(),
            "always_dropout_cost": int(selected["always_dropout_cost"]),
            "cost_reduction_vs_default": int(selected["cost_reduction_vs_default"]),
            "cost_reduction_vs_always_dropout": int(selected["cost_reduction_vs_always_dropout"]),
            "selection_bias": "Hyperparameters and the threshold were selected using the same training CV data.",
        },
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "selected_model_config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main():
    start = perf_counter()
    X, y, splits = training_data_and_splits()
    candidates = candidate_models()
    always = classification_metrics(y, np.ones(len(y), dtype=int))
    search_rows = []
    comparison_rows = []
    sensitivity_rows = []
    calibration_rows = []
    reliability = {}

    for name, pipeline in candidates.items():
        print(f"Evaluating thresholds for {name}", flush=True)
        model_start = perf_counter()
        if hasattr(pipeline, "predict_proba"):
            estimator = pipeline
            method = "native predict_proba"
        else:
            inner_cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
            estimator = CalibratedClassifierCV(pipeline, method="sigmoid", cv=inner_cv, ensemble=False)
            method = "sigmoid calibration"
        out_of_fold = out_of_fold_predictions(estimator, X, y, splits)
        probabilities = out_of_fold["score"].to_numpy()
        if not out_of_fold["score_type"].eq("probability").all() or not ((0 <= probabilities) & (probabilities <= 1)).all():
            raise ValueError(f"Invalid out-of-fold probabilities for {name}.")

        rows = threshold_table(name, y, probabilities)
        search_rows.append(rows)
        comparison_rows.extend(compare_thresholds(rows, always["cost"]))
        sensitivity_rows.extend(cost_sensitivity(rows, always["fp"]))
        reliability[name] = calibration_curve(y, probabilities, n_bins=10, strategy="uniform")
        calibration_rows.append({
            "model": name, "method": method, "brier_score": brier_score_loss(y, probabilities),
            "roc_auc": roc_auc_score(y, probabilities), "mean_probability": probabilities.mean(),
            "observed_dropout_rate": y.mean(), "nonempty_bins": len(reliability[name][0]),
            "elapsed_seconds": perf_counter() - model_start,
        })

    comparison_rows.append({
        "model": "Always Dropout", "setting": "always_dropout", "threshold": 0.0, **always,
        "flagged": len(y), "flagged_percent": 100.0, "always_dropout_cost": always["cost"],
        "cost_reduction_vs_always_dropout": 0,
    })
    search = pd.concat(search_rows, ignore_index=True)
    comparison = pd.DataFrame(comparison_rows)
    calibration = pd.DataFrame(calibration_rows).sort_values("brier_score")
    minimum_cost = comparison[comparison["setting"] == "min_cost"].merge(calibration, on="model")
    selected = minimum_cost.sort_values(["cost", "flagged", "brier_score", "roc_auc"],
                                        ascending=[True, True, True, False]).iloc[0]
    default = comparison[(comparison["model"] == selected["model"]) & (comparison["setting"] == "default")].iloc[0]
    comparison["selected"] = (comparison["model"] == selected["model"]) & (comparison["setting"] == "min_cost")

    tables = RESULTS_DIR / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    search.to_csv(tables / "threshold_search_results.csv", index=False)
    comparison.to_csv(tables / "threshold_comparison.csv", index=False)
    pd.DataFrame(sensitivity_rows).to_csv(tables / "cost_sensitivity.csv", index=False)
    calibration.to_csv(tables / "calibration_comparison.csv", index=False)
    save_figures(search, comparison, calibration, reliability, selected)
    save_selected_config(selected, default, candidates[selected["model"]], len(y))
    print(comparison[["model", "setting", "threshold", "f1", "recall", "fn", "fp", "cost", "flagged_percent"]]
          .round(4).to_string(index=False))
    print(f"Selected {selected['model']} at {selected['threshold']:.2f} with cost {selected['cost']}.")
    print(f"Threshold optimization completed in {perf_counter() - start:.2f}s.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
