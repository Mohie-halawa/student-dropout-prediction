
import numpy as np

from sklearn.dummy import DummyClassifier
from sklearn.base import BaseEstimator, ClassifierMixin


class ZeroApprovedUnitsClassifier(
    ClassifierMixin,
    BaseEstimator,
):
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        approved = X[
            "Curricular units 1st sem (approved)"
        ]

        return approved.eq(0).astype(int).to_numpy()


def get_baselines():
    return {
        "Dummy": DummyClassifier(
            strategy="most_frequent"
        ),

        "Zero Approved Units":
            ZeroApprovedUnitsClassifier(),
            
        "Always Dropout": DummyClassifier(
            strategy="constant",
            constant=1,
        ),
    }
