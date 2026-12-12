
import numpy as np

from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
)


class KNNFromScratch(ClassifierMixin, BaseEstimator):

    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if y.ndim != 1:
            raise ValueError("y must be a 1D array.")

        if len(X) != len(y):
            raise ValueError(
                "X and y must have the same number of samples."
            )

        if X.shape[1] == 0:
            raise ValueError("X must contain features.")

        if not isinstance(
            self.n_neighbors, (int, np.integer)
        ) or isinstance(self.n_neighbors, bool):
            raise ValueError("n_neighbors must be an integer.")

        if not 1 <= self.n_neighbors <= len(X):
            raise ValueError(
                "n_neighbors must be between 1 "
                "and the number of training samples."
            )

        if not np.isfinite(X).all():
            raise ValueError("X contains non-finite values.")

        self.X_train_ = X.copy()

        self.classes_, self.y_encoded_ = np.unique(
            y,
            return_inverse=True,
        )

        self.n_features_in_ = X.shape[1]

        return self

    def _validate_input(self, X):
        if not hasattr(self, "X_train_"):
            raise ValueError("The model has not been fitted.")

        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "Incorrect number of input features."
            )

        if not np.isfinite(X).all():
            raise ValueError("X contains non-finite values.")

        return X

    def _compute_distances(self, x):
        differences = self.X_train_ - x

        squared_distances = np.sum(
            differences ** 2,
            axis=1,
        )

        return np.sqrt(squared_distances)

    def _get_neighbor_indices(self, x):
        distances = self._compute_distances(x)

        sorted_indices = np.argsort(
            distances,
            kind="stable",
        )

        return sorted_indices[:self.n_neighbors]

    def predict_proba(self, X):
        X = self._validate_input(X)

        probabilities = np.zeros(
            (len(X), len(self.classes_)),
            dtype=np.float64,
        )

        for i, x in enumerate(X):
            neighbor_indices = (
                self._get_neighbor_indices(x)
            )

            neighbor_labels = (
                self.y_encoded_[neighbor_indices]
            )

            votes = np.bincount(
                neighbor_labels,
                minlength=len(self.classes_),
            )

            probabilities[i] = (
                votes / self.n_neighbors
            )

        return probabilities

    def predict(self, X):
        probabilities = self.predict_proba(X)

        predicted_indices = np.argmax(
            probabilities,
            axis=1,
        )

        return self.classes_[predicted_indices]
