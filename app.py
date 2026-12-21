import json
from math import isfinite

import joblib
import pandas as pd
import streamlit as st

from src.config import ARTIFACTS_DIR
from src.selected_model import dropout_probabilities
from src.uci_categories import CATEGORY_LABELS


SEMESTER = "Curricular units 1st sem"
UNIT_COUNTS = ("credited", "enrolled", "evaluations", "approved", "without evaluations")
LIMITS = {
    "Application order": (0, 9),
    "Age at enrollment": (1, None),
    "Admission grade": (0, 200),
    "Previous qualification (grade)": (0, 200),
    f"{SEMESTER} (grade)": (0, 20),
    "Unemployment rate": (0, 100),
    **{f"{SEMESTER} ({name})": (0, None) for name in UNIT_COUNTS},
}


def load_model():
    model = joblib.load(ARTIFACTS_DIR / "final_model.joblib")
    metadata = json.loads(
        (ARTIFACTS_DIR / "model_metadata.json").read_text(encoding="utf-8")
    )
    if list(model.feature_names_in_) != metadata["feature_list"] or set(model.classes_) != {0, 1}:
        raise ValueError("The model and metadata must use the same features and binary classes.")
    if not 0 <= metadata["decision_threshold"] <= 1:
        raise ValueError("The decision threshold must be between 0 and 1.")
    return model, metadata


def input_field(feature, metadata):
    if feature in metadata["numerical_features"]:
        lower, upper = LIMITS.get(feature, (None, None))
        integer = metadata["expected_dtypes"][feature].startswith("int")
        if not integer:
            lower = float(lower) if lower is not None else None
            upper = float(upper) if upper is not None else None
        return st.number_input(
            feature,
            min_value=lower,
            max_value=upper,
            step=1 if integer else 0.01,
            value=None,
            placeholder="Unknown",
        )

    if feature in metadata["binary_features"]:
        labels = {0: "No", 1: "Yes"}
        if feature == "Daytime/evening attendance":
            labels = {0: "Evening", 1: "Daytime"}
        codes = metadata["valid_binary_values"][feature]
        return st.selectbox(
            feature, codes, index=None, placeholder="Unknown", format_func=labels.get
        )

    labels = CATEGORY_LABELS[feature]
    codes = sorted(set(metadata["valid_categorical_values"][feature]) | labels.keys())
    return st.selectbox(
        feature, codes, index=None, placeholder="Unknown",
        format_func=lambda code: f"{labels[code]} ({code})" if code in labels else str(code),
    )


def main():
    st.title("Student Dropout Prediction")
    st.write("Enter the records available at the end of the first semester. Leave unknown values blank.")

    try:
        model, metadata = load_model()
    except (OSError, AttributeError, KeyError, TypeError, ValueError) as error:
        st.error(f"Could not load the saved model and metadata. {error}")
        return

    features = metadata["feature_list"]
    threshold = metadata["decision_threshold"]
    with st.form("student_profile"):
        columns = st.columns(2)
        values = {}
        for i, feature in enumerate(features):
            with columns[i % len(columns)]:
                values[feature] = input_field(feature, metadata)
        submitted = st.form_submit_button("Predict")

    if not submitted:
        return

    if all(value is None for value in values.values()):
        st.error("Enter at least one student input before predicting.")
        return

    enrolled = values[f"{SEMESTER} (enrolled)"]
    for name in ("approved", "credited", "without evaluations"):
        units = values[f"{SEMESTER} ({name})"]
        if enrolled is not None and units is not None and units > enrolled:
            st.error(f"Units {name} cannot exceed units enrolled.")
            return

    try:
        # The fitted pipeline imputes these missing values using training statistics.
        student = pd.DataFrame([values], columns=features).astype(float)
        probability = float(dropout_probabilities(model, student)[0])
        if not isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("The model returned an invalid probability.")
    except (TypeError, ValueError, OverflowError) as error:
        st.error(f"Could not predict dropout risk. {error}")
        return

    classification = "At Risk" if probability >= threshold else "Not Flagged"
    st.subheader(classification)
    st.write(f"Estimated dropout probability: **{probability:.1%}**")
    st.caption(
        f"Alert threshold: {threshold:.0%}. This estimate reflects the training dataset "
        "and is uncertain for individual students. Use it to guide supportive outreach."
    )


if __name__ == "__main__":
    main()
