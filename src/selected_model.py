import json
from hashlib import sha256

import numpy as np

from src.config import ARTIFACTS_DIR, FALSE_NEGATIVE_COST, FALSE_POSITIVE_COST, RANDOM_STATE
from src.models.classifiers import build_model, get_classifiers


def load_selected_config():
    path = ARTIFACTS_DIR / "selected_model_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    costs = config["cost_assumptions"]
    if config["random_seed"] != RANDOM_STATE or (
        costs["false_negative"], costs["false_positive"]
    ) != (FALSE_NEGATIVE_COST, FALSE_POSITIVE_COST):
        raise ValueError("The frozen seed and error costs must match the project configuration.")
    if not 0 <= config["selected_threshold"] <= 1:
        raise ValueError("The frozen threshold must be between 0 and 1.")
    return config


def configuration_id(config):
    return sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()


def build_selected_model(config):
    if config["feature_selection"] is not None or config["calibration"] is not None:
        raise ValueError("The frozen pipeline must use all input features and native probabilities.")

    classifiers = [model.named_steps["classifier"] for model in get_classifiers().values()]
    classifier = next((item for item in classifiers if type(item).__name__ == config["estimator"]), None)
    if classifier is None:
        raise ValueError(f"Unknown frozen estimator: {config['estimator']}")
    classifier.set_params(**config["hyperparameters"])
    expected = config["preprocessing"]
    model = build_model(classifier, scale=expected["numerical"].get("scaling") == "StandardScaler")
    actual = {}
    columns = []
    for name, pipeline, features in model.named_steps["preprocessor"].transformers:
        steps = pipeline.named_steps
        actual[name] = {"features": features, "imputation": steps["imputer"].strategy}
        if "scaler" in steps:
            actual[name]["scaling"] = type(steps["scaler"]).__name__
        if "encoder" in steps:
            actual[name]["encoding"] = type(steps["encoder"]).__name__
            actual[name]["handle_unknown"] = steps["encoder"].handle_unknown
        columns.extend(features)
    if actual != expected or sorted(columns) != sorted(config["feature_list"]):
        raise ValueError("The repository preprocessing no longer matches the frozen configuration.")
    return model


def required_inputs(frame, features):
    missing = [feature for feature in features if feature not in frame]
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing)}")
    selected = frame.loc[:, features]
    if not selected.columns.is_unique:
        raise ValueError("Required features must occur exactly once.")
    return selected


def dropout_probabilities(model, frame):
    X = required_inputs(frame, list(model.feature_names_in_))
    positive = np.flatnonzero(model.classes_ == 1).item()
    return model.predict_proba(X)[:, positive]


def threshold_predictions(probabilities, threshold):
    return (np.asarray(probabilities) >= threshold).astype(int)
