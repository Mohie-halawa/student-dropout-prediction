import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline

from experiments._comparison import evaluate, save_plot, save_tables, training_data_and_splits
from src.models.classifiers import get_classifiers


class ValidatedSelectKBest(SelectKBest):
    def fit(self, X, y=None):
        if self.k != "all" and self.k > X.shape[1]:
            raise ValueError(
                f"Cannot select {self.k} features from {X.shape[1]} transformed columns."
            )
        return super().fit(X, y)


def main():
    X, y, splits = training_data_and_splits()
    models = get_classifiers()
    results = []
    fold_results = []

    for name in ("Logistic Regression", "KNN", "SVM"):
        preprocessor, classifier = models[name].steps
        for k in ("all", 10, 20, 30):
            feature_set = "All" if k == "all" else f"Top {k}"
            print(f"Evaluating {name} with {feature_set} features", flush=True)
            selector = (
                "passthrough" if k == "all" else ValidatedSelectKBest(score_func=f_classif, k=k)
            )
            pipeline = Pipeline([preprocessor, ("selector", selector), classifier])
            summary, folds, estimators = evaluate(pipeline, X, y, splits, return_estimators=True)
            available = [
                len(estimator.named_steps["preprocessor"].get_feature_names_out())
                for estimator in estimators
            ]
            folds["available_features"] = available
            folds["selected_features"] = available if k == "all" else k
            results.append({"model": name, "feature_set": feature_set, **summary})
            fold_results.append(folds.assign(model=name, feature_set=feature_set))

    results = pd.DataFrame(results)
    save_tables("feature_selection", results, pd.concat(fold_results, ignore_index=True))
    save_plot("feature_selection_comparison", results, "feature_set", "Feature selection")
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
