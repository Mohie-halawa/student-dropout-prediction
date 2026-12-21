import json
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_curve
from threadpoolctl import threadpool_limits

from experiments.model_selection import classification_metrics
from experiments.robustness_testing import APPROVED, ENROLLED, GRADE, MISSING_RATES, NOISE_RATES, SHIFT_RATES
from src.config import ARTIFACTS_DIR, CV_FOLDS, PROCESSED_DATA_DIR, RESULTS_DIR, TARGET_COLUMN
from src.models.baselines import get_baselines
from src.selected_model import (
    build_selected_model, configuration_id, dropout_probabilities, load_selected_config,
    required_inputs, threshold_predictions,
)


def require_robustness(config, tables):
    summary_path = tables / "robustness_results.csv"
    fold_path = tables / "robustness_fold_results.csv"
    if not summary_path.is_file() or not fold_path.is_file():
        raise ValueError("Complete training-only robustness testing before evaluating the holdout.")
    summary = pd.read_csv(summary_path)
    folds = pd.read_csv(fold_path)
    config_id = configuration_id(config)
    count = 2 + len(MISSING_RATES) + len(NOISE_RATES) + len(SHIFT_RATES)
    expected_folds = set(range(1, CV_FOLDS + 1))
    if (
        len(summary) != count or not summary["scenario"].is_unique or "Clean" not in set(summary["scenario"])
        or len(folds) != count * CV_FOLDS or set(folds["scenario"]) != set(summary["scenario"])
        or not all(set(group["fold"]) == expected_folds for _, group in folds.groupby("scenario"))
        or not summary["configuration_id"].eq(config_id).all()
        or not folds["configuration_id"].eq(config_id).all()
        or not summary["threshold"].eq(config["selected_threshold"]).all()
        or not folds["threshold"].eq(config["selected_threshold"]).all()
    ):
        raise ValueError("The robustness results do not cover the frozen configuration and all validation folds.")


def operating_point_metrics(metrics):
    tn, fp, tp, fn = (metrics[key] for key in ("tn", "fp", "tp", "fn"))
    samples = tn + fp + tp + fn
    return {
        **metrics, "specificity": tn / (tn + fp), "samples": samples,
        "flagged": tp + fp, "flagged_percent": 100 * (tp + fp) / samples,
        "cost_per_student": metrics["cost"] / samples,
    }


def test_metrics(y, predictions, probabilities=None):
    metrics = classification_metrics(y, predictions, probabilities)
    metrics["brier_score"] = np.nan if probabilities is None else brier_score_loss(y, probabilities)
    return operating_point_metrics(metrics)


def error_analysis(X, y, probabilities, predictions):
    profiles = pd.DataFrame({
        "Approved units": pd.cut(X[APPROVED], [-1, 0, 3, 5, np.inf], labels=["0", "1–3", "4–5", "6+"]),
        "First-semester grade": pd.cut(X[GRADE], [0, 0.01, 10, 12, 14, np.inf], right=False,
                                        labels=["0", "Above 0 to <10", "10 to <12", "12 to <14", "14+"]),
        "Enrolled units": pd.cut(X[ENROLLED], [-1, 3, 5, np.inf], labels=["0–3", "4–5", "6+"]),
        "Scholarship": X["Scholarship holder"].map({0: "No", 1: "Yes"}),
        "Academic profile": np.select([
            X[APPROVED].eq(0) & X[GRADE].eq(0),
            X[APPROVED].between(1, 3) & X[GRADE].lt(12),
            X[APPROVED].ge(4) & X[GRADE].ge(12),
        ], ["Zero approved units and grade", "1–3 approved and grade <12", "4+ approved and grade ≥12"],
            default="Other academic combinations"),
    })
    rows = []
    for error, actual in (("False negative", 1), ("False positive", 0)):
        actual_group = y == actual
        incorrect = actual_group & (predictions != actual)
        for feature in profiles:
            for group in profiles[feature].dropna().unique():
                matches = profiles[feature].eq(group).to_numpy()
                selected = matches & incorrect
                errors = int(selected.sum())
                if errors < 5:
                    continue
                support = int((matches & actual_group).sum())
                rows.append({
                    "error_type": error, "profile_feature": feature, "profile": group,
                    "error_count": errors, "actual_class_count": support,
                    "error_rate_within_actual_class": errors / support,
                    "share_of_error_type": errors / int(incorrect.sum()),
                    "median_predicted_probability": round(float(np.median(probabilities[selected])), 3),
                })
    columns = ["error_type", "profile_feature", "profile", "error_count", "actual_class_count",
               "error_rate_within_actual_class", "share_of_error_type", "median_predicted_probability"]
    return pd.DataFrame(rows, columns=columns).sort_values(["error_type", "profile_feature", "error_count"],
                                                          ascending=[True, True, False])


def save_figures(y, probabilities, model_rows):
    directory = RESULTS_DIR / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    model_name = model_rows[0]["model"]
    colors = ("tab:blue", "tab:orange")

    figure, axes = plt.subplots(1, 2, figsize=(8, 4.3), layout="constrained")
    maximum = max(max(row[k] for k in ("tn", "fp", "fn", "tp")) for row in model_rows)
    for axis, row in zip(axes, model_rows):
        matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        for (i, j), count in np.ndenumerate(matrix):
            axis.text(j, i, str(count), ha="center", va="center",
                      color="white" if count > 0.55 * maximum else "black")
        axis.set_xticks([0, 1], ["Non-dropout", "Dropout"])
        axis.set_yticks([0, 1], ["Non-dropout", "Dropout"])
        axis.set_title(f"{row['setting'].capitalize()} threshold {row['threshold']:.2f}", fontsize=11)
    figure.suptitle(f"{model_name} on the holdout")
    figure.supxlabel("Predicted class")
    figure.supylabel("Actual class")
    figure.savefig(directory / "final_confusion_matrices.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.8, 4.8), layout="constrained")
    fpr, tpr, _ = roc_curve(y, probabilities)
    axis.plot(fpr, tpr, color="0.15", label=f"ROC-AUC {model_rows[0]['roc_auc']:.3f}")
    axis.plot([0, 1], [0, 1], color="0.55", linestyle="--")
    for row, color in zip(model_rows, colors):
        axis.scatter(1 - row["specificity"], row["recall"], color=color,
                     label=f"Threshold {row['threshold']:.2f}", zorder=3)
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="Holdout ROC curve")
    axis.legend(loc="lower right")
    axis.grid(alpha=0.2)
    figure.savefig(directory / "final_roc_curve.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.8, 4.8), layout="constrained")
    precision, recall, _ = precision_recall_curve(y, probabilities)
    axis.step(recall, precision, where="post", color="0.15",
              label=f"Average precision {average_precision_score(y, probabilities):.3f}")
    axis.axhline(y.mean(), color="0.55", linestyle="--", label="Dropout prevalence")
    for row, color in zip(model_rows, colors):
        axis.scatter(row["recall"], row["precision"], color=color, label=f"Threshold {row['threshold']:.2f}", zorder=3)
    axis.set(xlabel="Recall", ylabel="Precision", title="Holdout precision–recall curve")
    axis.legend(loc="lower left")
    axis.grid(alpha=0.2)
    figure.savefig(directory / "final_precision_recall.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.8, 4.8), layout="constrained")
    observed, predicted = calibration_curve(y, probabilities, n_bins=10, strategy="uniform")
    axis.plot([0, 1], [0, 1], color="0.55", linestyle="--", label="Perfect calibration")
    axis.plot(predicted, observed, marker="o", color="tab:blue", label=f"Brier {model_rows[0]['brier_score']:.3f}")
    axis.set(xlabel="Mean predicted dropout probability", ylabel="Observed dropout fraction",
             title="Holdout reliability diagram", xlim=(0, 1), ylim=(0, 1))
    axis.legend()
    axis.grid(alpha=0.2)
    figure.savefig(directory / "final_calibration_curve.png", dpi=180)
    plt.close(figure)


def save_model(model, config, X_train, X_test, probabilities, holdout_rows, thresholds):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ARTIFACTS_DIR) as directory:
        staged_model = Path(directory) / "final_model.joblib"
        joblib.dump(model, staged_model, compress=3)
        reloaded = joblib.load(staged_model)
        restored = dropout_probabilities(reloaded, X_test)
        np.testing.assert_array_equal(probabilities, restored)
        np.testing.assert_array_equal(model.predict(X_test), reloaded.predict(X_test))
        for threshold in thresholds.values():
            np.testing.assert_array_equal(threshold_predictions(probabilities, threshold),
                                          threshold_predictions(restored, threshold))

        preprocessing = config["preprocessing"]
        metadata = {
            "model_name": config["model_name"], "estimator": config["estimator"],
            "hyperparameters": config["hyperparameters"], "configuration_id": configuration_id(config),
            "feature_list": config["feature_list"], "preprocessing": preprocessing,
            "numerical_features": preprocessing["numerical"]["features"],
            "categorical_features": preprocessing["categorical"]["features"],
            "binary_features": preprocessing["binary"]["features"],
            "expected_dtypes": {feature: str(dtype) for feature, dtype in X_train.dtypes.items()},
            "valid_categorical_values": {
                feature: sorted(X_train[feature].dropna().unique().tolist())
                for feature in preprocessing["categorical"]["features"]
            },
            "valid_binary_values": {
                feature: sorted(X_train[feature].dropna().unique().tolist())
                for feature in preprocessing["binary"]["features"]
            },
            "feature_selection": config["feature_selection"], "calibration": config["calibration"],
            "decision_threshold": config["selected_threshold"], "prediction_rule": config["prediction_rule"],
            "positive_class": {"label": 1, "definition": "Dropout"},
            "negative_class": {"label": 0, "definition": "Graduate or Enrolled"},
            "cost_assumptions": config["cost_assumptions"],
            "training_dataset_size": len(X_train), "random_seed": config["random_seed"],
            "versions": {
                "python": platform.python_version(),
                **{package: version(package) for package in ("scikit-learn", "numpy", "scipy", "pandas", "joblib", "matplotlib")},
            },
            "holdout_metrics": pd.DataFrame(holdout_rows).to_dict(orient="records"),
            "probability_interpretation": (
                "Native logistic regression estimate for the dataset's recorded dropout label, given the eligible "
                "first-semester and enrollment inputs. The score has no separate recalibration or external validation. "
                "Actual dropout timing and intervention effects are unavailable, and reliability can change in other cohorts."
            ),
            "serialization_verification": {"records": len(X_test), "identical_probabilities_and_predictions": True},
        }
        metadata["holdout_metrics"] = [
            {key: (None if pd.isna(value) else value) for key, value in row.items()}
            for row in metadata["holdout_metrics"]
        ]
        staged_metadata = Path(directory) / "model_metadata.json"
        staged_metadata.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged_model.replace(ARTIFACTS_DIR / "final_model.joblib")
        staged_metadata.replace(ARTIFACTS_DIR / "model_metadata.json")


def main():
    start = perf_counter()
    config = load_selected_config()
    tables = RESULTS_DIR / "tables"
    require_robustness(config, tables)
    validation = config["training_only_validation_results"]
    thresholds = {"default": validation["default_threshold"], "selected": config["selected_threshold"]}
    features = config["feature_list"]
    model = build_selected_model(config)

    training = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    X_train, y_train = required_inputs(training, features), training[TARGET_COLUMN]
    if len(training) != validation["samples"] or set(y_train) != {0, 1}:
        raise ValueError("Training data does not match the frozen configuration.")
    model.fit(X_train, y_train)
    baselines = get_baselines()
    baselines["Majority Class"] = baselines.pop("Dummy")
    for baseline in baselines.values():
        baseline.fit(X_train, y_train)

    print("Frozen pipeline fitted on training data. Evaluating the holdout.", flush=True)
    holdout = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")
    X_test, y_test = required_inputs(holdout, features), holdout[TARGET_COLUMN].to_numpy()
    probabilities = dropout_probabilities(model, X_test)
    predictions = pd.DataFrame({"evaluation_row": np.arange(len(y_test)), "y_true": y_test,
                                "dropout_probability": probabilities})
    model_rows = []
    for setting, threshold in thresholds.items():
        labels = threshold_predictions(probabilities, threshold)
        predictions[f"pred_{setting}"] = labels
        model_rows.append({
            "dataset": "holdout", "model": config["model_name"], "setting": setting, "threshold": threshold,
            **test_metrics(y_test, labels, probabilities),
        })

    baseline_rows = []
    for name, baseline in baselines.items():
        labels = baseline.predict(X_test)
        scores = dropout_probabilities(baseline, X_test) if hasattr(baseline, "predict_proba") else None
        predictions[name.lower().replace(" ", "_")] = labels
        baseline_rows.append({
            "dataset": "holdout", "model": name, "setting": "baseline", "threshold": np.nan,
            **test_metrics(y_test, labels, scores),
        })

    validation_rows = []
    for setting, threshold in thresholds.items():
        validation_rows.append({
            "dataset": "training_oof", "model": config["model_name"], "setting": setting, "threshold": threshold,
            **operating_point_metrics({**validation[f"{setting}_metrics"],
                                       "roc_auc": validation["roc_auc"], "brier_score": validation["brier_score"]}),
        })

    rows = model_rows + baseline_rows
    results = pd.DataFrame(rows + validation_rows)
    errors = error_analysis(X_test, y_test, probabilities, predictions["pred_selected"].to_numpy())
    results.to_csv(tables / "final_test_results.csv", index=False)
    predictions.to_csv(tables / "final_test_predictions.csv", index=False)
    errors.to_csv(tables / "final_error_analysis.csv", index=False)
    save_figures(y_test, probabilities, model_rows)
    save_model(model, config, X_train, X_test, probabilities, rows, thresholds)

    print(results[["dataset", "model", "setting", "threshold", "f1", "recall", "fn", "fp", "cost", "cost_per_student"]]
          .round(4).to_string(index=False))
    print("Reloaded artifact produced identical probabilities and predictions.")
    print(f"Final evaluation completed in {perf_counter() - start:.2f}s.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
