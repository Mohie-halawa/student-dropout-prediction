
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
)

from src.features import (
    MODEL_NUMERICAL_FEATURES,
    MODEL_NOMINAL_FEATURES,
    MODEL_BINARY_FEATURES,
)


def build_preprocessor(scale=True):
    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]

    if scale:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(
        steps=numerical_steps
    )

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ])

    binary_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
    ])

    return ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                MODEL_NUMERICAL_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                MODEL_NOMINAL_FEATURES,
            ),
            (
                "binary",
                binary_pipeline,
                MODEL_BINARY_FEATURES,
            ),
        ],
        remainder="drop",
    )
