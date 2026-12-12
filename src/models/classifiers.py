
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from src.config import RANDOM_STATE
from src.preprocessing import build_preprocessor
from src.models.knn_scratch import KNNFromScratch


def build_model(classifier, scale=True):
    return Pipeline([
        (
            "preprocessor",
            build_preprocessor(scale=scale),
        ),
        (
            "classifier",
            classifier,
        ),
    ])


def get_classifiers():
    return {
        "KNN": build_model(
            KNeighborsClassifier(
                n_neighbors=5,
            ),
            scale=True,
        ),

        "Gaussian Naive Bayes": build_model(
            GaussianNB(),
            scale=False,
        ),

        "Decision Tree": build_model(
            DecisionTreeClassifier(
                random_state=RANDOM_STATE,
            ),
            scale=False,
        ),

        "Random Forest": build_model(
            RandomForestClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            scale=False,
        ),

        "Logistic Regression": build_model(
            LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
            scale=True,
        ),

        "SVM": build_model(
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                random_state=RANDOM_STATE,
            ),
            scale=True,
        ),
        "KNN From Scratch": build_model(
            KNNFromScratch(
                n_neighbors=5,
            ),
            scale=True,
        ),
    }
