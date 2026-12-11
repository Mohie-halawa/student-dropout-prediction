
from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from src.config import (
    FALSE_NEGATIVE_COST,
    FALSE_POSITIVE_COST,
)


def error_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return (
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    )


def get_scoring(include_auc=True):
    scoring = {
        "accuracy": "accuracy",

        "precision": make_scorer(
            precision_score,
            zero_division=0,
        ),

        "recall": make_scorer(
            recall_score,
            zero_division=0,
        ),

        "f1": make_scorer(
            f1_score,
            zero_division=0,
        ),

        "cost": make_scorer(
            error_cost,
            greater_is_better=False,
        ),
    }

    if include_auc:
        scoring["roc_auc"] = "roc_auc"

    return scoring
