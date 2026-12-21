# Student Dropout Prediction

This project estimates the risk of recorded student dropout after the first semester. The Streamlit app helps academic advisors prioritize supportive check-ins. It uses a fitted Logistic Regression pipeline with `C=1`, 25 eligible inputs and a frozen decision threshold of **0.19**. An alert is an input to professional judgment and is intended for non-punitive outreach.

The project uses 4,424 records from the UCI *Predict Students' Dropout and Academic Success* dataset. Dropout is class 1. Graduate and Enrolled are combined as class 0. The project compares six classifier families, simple baselines and a NumPy KNN implementation, then evaluates a training-selected operating point on a reserved holdout. [UCI dataset and license](https://doi.org/10.24432/C5MC89)

## Repository layout

| Path | Contents |
| --- | --- |
| [`app.py`](app.py) | Student form, dropout classification and estimated probability |
| [`src/`](src/) | Dataset preparation, preprocessing, models and evaluation |
| [`experiments/`](experiments/) | Baselines, controlled experiments, robustness and final evaluation |
| [`data/`](data/) | Source CSV and fixed stratified training and holdout splits |
| [`results/tables/`](results/tables/) and [`results/figures/`](results/figures/) | Saved experiment outputs |
| [`artifacts/`](artifacts/) | Frozen configuration, metadata and the fitted model for the app |
| [`tests/`](tests/) | NumPy KNN unit tests |
| [`docs/`](docs/) | Report, data dictionary, experiment log and contribution statement |

## Installation and launch

Use Python **3.11**. The project was verified with **CPython 3.11.9**. Open a terminal in the repository root after cloning it. The commands below assume the indicated Python executable is on your path.

**Windows PowerShell**

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks script activation, use `.\.venv\Scripts\python.exe` in place of `python` for the install, test and launch commands.

**Linux or macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The app loads the [fitted model](artifacts/final_model.joblib) and its [metadata](artifacts/model_metadata.json). Enter first-semester records and leave unknown values blank for the fitted pipeline to impute. Select **Predict** to see the classification and estimated dropout probability. The estimate is uncertain for individual students and is intended to support advising.

```bash
python -m pytest tests/ -v
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

## Reproducing the experiments

Use a separate checkout to regenerate results. The included source and split CSVs are in `data/`. Use `python -m src.data_loader` to fetch the source if needed. Use `python -m src.split_data` to recreate the stratified 80/20 split with seed 42, giving 3,539 training records and 885 holdout records. These commands write the dataset files.

Training experiments use shuffled, stratified five-fold cross-validation with seed 42. Imputation, encoding, scaling and feature selection are fit inside training folds. The SVM probability comparison uses nested stratified calibration folds with the same seed. Robustness tests use seeded changes to copies of validation rows and the frozen decision rule. The primary cost is `5 × FN + FP`.

```bash
python -m src.inspect_data
python -m src.eda
python -m src.inspect_preprocessing
python -m experiments.baseline_comparison
python -m experiments.knn_verification
python -m experiments.scaling_experiment
python -m experiments.feature_selection
python -m experiments.hyperparameter_tuning
python -m experiments.model_complexity
python -m experiments.model_selection
python -m experiments.threshold_optimization
python -m experiments.robustness_testing
```

Tables and plots go to [`results/tables/`](results/tables/) and [`results/figures/`](results/figures/). Threshold optimization writes the [frozen configuration](artifacts/selected_model_config.json). In a new reproduction, run `python -m experiments.final_evaluation` only after completing the training-only experiments above. It fits the frozen pipeline on the training split, scores the reserved holdout, and saves the final results, model and metadata. Use the supplied artifact for app use.

The saved outputs were produced on Windows with CPython 3.11.9 and [pinned dependencies](requirements.txt). KNN can differ on nearly tied distances across native thread counts. The tuning and later comparisons limit native threads. The archived initial baseline table predates the addition of the Always Dropout baseline. See the [experiment log](docs/experiment_log.md) for settings, outputs and unsuccessful trials.

## Final holdout results

The table uses the reserved **885 records** and the same fitted model at both thresholds. Costs use the project assumption `5 × FN + FP`.

| Logistic Regression | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier | FN | FP | Cost | Flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default 0.50 | 0.8395 | 0.8142 | 0.6479 | 0.7216 | 0.8871 | 0.1149 | 100 | 42 | 542 | 25.54% |
| Selected 0.19 | 0.7424 | 0.5657 | 0.8486 | 0.6789 | 0.8871 | 0.1149 | 43 | 185 | 400 | 48.14% |

This is a single-institution dataset with unresolved outcomes for Enrolled students and unknown dropout dates. Scoring requires first-semester records. External validation and subgroup fairness remain unestablished. Missing inputs and changes in academic measurements can affect predictions and workload. The 5:1 ratio represents a decision assumption, with no monetary units.

## Documentation

- [Final report PDF](docs/final_report.pdf) and [editable Markdown](docs/final_report.md)
- [Experiment log](docs/experiment_log.md) and [data dictionary](docs/data_dictionary.md)
- [Individual contributions and AI disclosure](docs/contributions.md)
