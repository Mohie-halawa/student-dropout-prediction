import pandas as pd
from sklearn.base import clone

from experiments._comparison import evaluate, save_plot, save_tables, training_data_and_splits
from src.models.classifiers import build_model, get_classifiers


def main():
    X, y, splits = training_data_and_splits()
    models = get_classifiers()
    results = []
    fold_results = []

    for name in ("KNN", "SVM"):
        classifier = models[name].named_steps["classifier"]
        for scaling, scale in (("Unscaled", False), ("StandardScaler", True)):
            print(f"Evaluating {name} with {scaling}", flush=True)
            pipeline = build_model(clone(classifier), scale=scale)
            summary, folds, _ = evaluate(pipeline, X, y, splits)
            results.append({"model": name, "scaling": scaling, **summary})
            fold_results.append(folds.assign(model=name, scaling=scaling))

    results = pd.DataFrame(results)
    save_tables("scaling", results, pd.concat(fold_results, ignore_index=True))
    save_plot("scaling_comparison", results, "scaling", "Raw vs. scaled features")
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
