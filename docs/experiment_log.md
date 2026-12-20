# Experiment Log

## Experiment 001 - Dataset Inspection

Objective:
Understand the dataset structure and quality.

Dataset:
UCI Predict Students' Dropout and Academic Success.

## Experiment 002 - Stratified Data Splitting

Objective:
Establish a reproducible holdout test set.

Configuration:
- Random seed: 42
- Training size: 80%
- Testing size: 20%
- Stratification: Binary target

Results:
Pending execution.

Observations:
Pending inspection.

## Experiment 003 — Exploratory Data Analysis

### Objective

Investigate data quality, feature distributions, statistical outliers, feature relationships and potential data leakage.

### Experimental configuration

- Training records: 3,539
- Holdout records: 885
- Original input features: 36
- Candidate model features: 25
- Random seed: 42
- Analysis restricted to the training dataset.

### Findings

- No explicit missing values or duplicate records were detected during initial dataset inspection.
- No invalid values were detected by the implemented range and binary-value checks.
- Unknown parental qualifications were identified in 97 maternal and 85 paternal qualification records.
- First-semester grades had the highest proportion of IQR-flagged observations at 16.73%.
- Credited units and units without evaluations exhibited zero interquartile ranges, demonstrating a limitation of IQR-based outlier detection.
- First-semester approved units and grades exhibited the strongest measured negative correlations with dropout, at −0.4823 and −0.4697, respectively.
- Age exhibited a positive correlation of 0.2447 with dropout.
- Scholarship status exhibited a negative correlation of −0.2445 with dropout.

### Engineering decisions

- Retain statistically unusual observations unless evidence establishes that they are erroneous.
- Preserve encoded unknown qualifications as separate categorical values.
- Exclude second-semester information from first-semester prediction models.
- Retain weakly correlated features until controlled feature selection experiments are conducted.
- Include missing-value imputation to support incomplete future inputs and robustness experiments.

### Limitations

Pearson correlation measures linear association and does not establish causality. Statistical outliers do not necessarily represent erroneous observations. The timing of dropout events and certain administrative features cannot be fully established from the available dataset.

### Conclusion

The dataset is suitable for further machine learning experimentation. Academic performance features appear promising for dropout classification, but their predictive usefulness must be verified through cross-validation and final holdout evaluation.

### Additional academic performance investigation

Students with zero approved first-semester curricular units exhibited a dropout rate of 77.78%, compared with 23.09% among students with at least one approved unit.

Zero approved units and zero grades occurred in exactly the same 585 training observations. However, the two features were not identical for nonzero values.

Approved units were strongly correlated with enrolled units (r = 0.7615) and first-semester grades (r = 0.7073). These relationships suggest potential feature redundancy, which will be investigated through controlled feature selection experiments.

An exploratory rule-based classifier predicting dropout whenever approved units equal zero achieved 77.06% training accuracy but only 40.02% recall. This demonstrates the limitations of accuracy as an isolated performance metric.

No inconsistencies were detected by the three academic consistency checks.

All observations were retained. The absence of individual dropout timestamps remains a limitation when interpreting first-semester academic features as predictors of future dropout.

## Experiment 004 — Initial Classifier Comparison

### Objective

Establish baseline performance and compare six supervised machine learning classifiers under identical cross-validation conditions.

### Configuration

- Training samples: 3,539
- Candidate features: 25
- Cross-validation: Stratified 5-fold
- Random seed: 42
- Preprocessing fitted independently within each training fold.
- Initial hyperparameter configurations without optimization.
- False negative cost: 5
- False positive cost: 1
- Reserved test set remains untouched.

### Models

- Majority-class baseline
- Zero approved units rule-based baseline
- K-Nearest Neighbors
- Gaussian Naive Bayes
- Decision Tree
- Random Forest
- Logistic Regression
- Support Vector Machine

### Evaluation metrics

Accuracy, precision, recall, F1-score, ROC-AUC, error cost, training-validation F1 gap and fitting time.

### Results

Pending experiment execution.

### Conclusion

Pending analysis of experimental results.

### Results

All six library classifiers, two initial baselines and the custom NumPy KNN implementation were evaluated using stratified five-fold cross-validation.

Logistic Regression achieved the strongest initial performance:

- Accuracy: 0.8296
- Precision: 0.7943
- Recall: 0.6350
- F1-score: 0.7053
- ROC-AUC: 0.8809
- Total validation error cost: 2263

Random Forest and SVM achieved competitive validation performance, but neither exceeded Logistic Regression in F1-score or ROC-AUC.

### Overfitting analysis

Decision Tree and Random Forest achieved perfect training F1-scores of 1.0, with training-validation gaps of 0.3961 and 0.3192, respectively.

These results indicate substantial overfitting or generalization gaps that require further investigation through model complexity control and hyperparameter tuning.

Logistic Regression exhibited a substantially smaller generalization gap of 0.0307.

### Gaussian Naive Bayes analysis

Gaussian Naive Bayes achieved high recall (0.9666) but poor accuracy (0.3461), precision (0.3256) and ROC-AUC (0.5119).

Potential explanations include violations of Gaussian distribution and conditional independence assumptions, correlated academic features, categorical feature encoding and variance smoothing.

Further controlled experiments are required to investigate these explanations.

### Cost-sensitive analysis

Logistic Regression achieved the lowest observed validation error cost, reducing cost by approximately 60.19% compared with the majority-class baseline.

An additional always-dropout baseline was proposed because the asymmetric error cost makes constant positive predictions a meaningful reference.

### Custom KNN integration

The custom KNN implementation reproduced all reported classification metrics of the Scikit-learn implementation.

### Conclusion

Logistic Regression is the leading initial classifier based on validation F1-score, ROC-AUC and the proposed error cost.

However, final model selection is postponed until controlled preprocessing experiments, feature selection, hyperparameter tuning and decision threshold optimization are completed.

The reserved test set remains untouched.

### Reproducibility

Detailed results are stored in:

- results/tables/baseline_comparison.csv
- results/tables/baseline_fold_results.csv
- results/tables/knn_verification.csv

## Experiment 005 — Scaling

### Objective

Measure the effect of standardizing numerical and ordinal features for KNN and RBF SVM.

### Configuration

- Data: 3,539 records and 25 candidate input features from `data/processed/train.csv`.
- Cross-validation: stratified five-fold, shuffled with seed 42. The same splits were used in Experiment 006.
- The unscaled and scaled pipelines used identical imputation, one-hot encoding and classifier settings. StandardScaler was fitted inside each training fold. Binary and one-hot columns retained their original values.
- KNN used 5 neighbors. SVM used an RBF kernel with `C=1.0` and `gamma="scale"`.
- Validation cost: 5 per false negative and 1 per false positive. Total cost sums the five validation folds.

### Results

F1-score and ROC-AUC are shown as the fold mean ± population standard deviation.

| Model | Scaling | Validation F1 | ROC-AUC | Total validation cost |
| --- | --- | ---: | ---: | ---: |
| KNN | Unscaled | 0.5927 ± 0.0114 | 0.7780 ± 0.0095 | 3,051 |
| KNN | StandardScaler | 0.6050 ± 0.0167 | 0.7908 ± 0.0070 | 2,990 |
| SVM | Unscaled | 0.5299 ± 0.0214 | 0.8299 ± 0.0085 | 3,530 |
| SVM | StandardScaler | 0.6754 ± 0.0188 | 0.8751 ± 0.0075 | 2,572 |

### Observations and limitations

- Scaling increased F1 by 0.0123 for KNN and by 0.1455 for SVM. It reduced their total validation costs by 61 and 958, respectively.
- Both unscaled configurations underperformed their scaled counterparts on every reported validation metric. Unscaled SVM had the lowest recall at 0.4019, compared with 0.5717 after scaling.
- SVM retained `gamma="scale"` in both pipelines. Its effective gamma depends on the variance of the transformed inputs, so the observed change includes the estimator's response to the new input variance.
- The observed differences describe these five folds and the fixed classifier settings.

### Conclusion

StandardScaler gave higher F1 and ROC-AUC and lower validation cost for both models. The effect was larger for SVM.

### Reproducibility

- Command: `python -m experiments.scaling_experiment`
- Summary: `results/tables/scaling_comparison.csv`
- Per-fold metrics: `results/tables/scaling_fold_results.csv`
- Figure: `results/figures/scaling_comparison.png`

## Experiment 006 — Feature Selection

### Objective

Measure how retaining the top 10, 20 or 30 transformed columns affects Logistic Regression, KNN and RBF SVM compared with their all-feature pipelines.

### Configuration

- Data and validation: `data/processed/train.csv` and the same stratified five folds as Experiment 005.
- Each model retained its baseline settings and used StandardScaler for numerical and ordinal columns. Imputation, scaling and one-hot encoding were fitted inside each training fold.
- For the reduced configurations, `SelectKBest(f_classif)` ranked transformed columns after preprocessing and before fitting the classifier, using only the training fold. The available count was checked before selection. All folds supported every requested count, with 194–201 transformed columns available per fold.
- The CSVs report accuracy, precision, recall, F1, ROC-AUC, error cost, training F1 and the training-validation F1 gap. Summary metrics include the mean and population standard deviation across folds.

### Results

F1-score and ROC-AUC are shown as the fold mean ± population standard deviation. Total validation cost sums `5 × FN + FP` over the five folds.

| Model | Transformed features | Validation F1 | ROC-AUC | Total validation cost |
| --- | --- | ---: | ---: | ---: |
| Logistic Regression | All | 0.7053 ± 0.0162 | 0.8809 ± 0.0064 | 2,263 |
| Logistic Regression | Top 10 | 0.6638 ± 0.0101 | 0.8436 ± 0.0111 | 2,553 |
| Logistic Regression | Top 20 | 0.6870 ± 0.0170 | 0.8686 ± 0.0092 | 2,445 |
| Logistic Regression | Top 30 | 0.6881 ± 0.0120 | 0.8726 ± 0.0104 | 2,444 |
| KNN | All | 0.6050 ± 0.0167 | 0.7908 ± 0.0070 | 2,990 |
| KNN | Top 10 | 0.6348 ± 0.0201 | 0.8023 ± 0.0095 | 2,681 |
| KNN | Top 20 | 0.6499 ± 0.0258 | 0.8114 ± 0.0108 | 2,594 |
| KNN | Top 30 | 0.6378 ± 0.0198 | 0.8054 ± 0.0118 | 2,732 |
| SVM | All | 0.6754 ± 0.0188 | 0.8751 ± 0.0075 | 2,572 |
| SVM | Top 10 | 0.6454 ± 0.0076 | 0.8300 ± 0.0116 | 2,723 |
| SVM | Top 20 | 0.6599 ± 0.0230 | 0.8524 ± 0.0067 | 2,672 |
| SVM | Top 30 | 0.6740 ± 0.0119 | 0.8572 ± 0.0135 | 2,564 |

### Observations and limitations

- KNN improved in F1 and ROC-AUC with all three reduced sets. Top 20 gave its highest F1 and ROC-AUC and reduced its total cost by 396. Its recall rose from 0.5083 to 0.5875 while precision fell from 0.7475 to 0.7286.
- All three reduced Logistic Regression configurations had lower F1 and ROC-AUC and higher validation cost than the all-feature model. Top 10 had the largest decline.
- SVM with top 10 and top 20 had lower F1 and ROC-AUC and higher cost than its all-feature configuration. Top 30 had nearly the same F1 and a cost reduction of 8, with a lower ROC-AUC of 0.8572 and a smaller F1 gap of 0.0465 versus 0.1025.
- ANOVA ranks columns individually, so related one-hot columns compete separately and the ranking does not account for interactions. The comparisons use the same five validation folds, so small differences remain uncertain.

### Conclusion

Logistic Regression with all transformed features achieved the highest mean F1 and ROC-AUC and the lowest total validation cost across both experiments. Top 20 was the strongest feature set for KNN on those three metrics. Both experiments were completed using only the training records.

### Reproducibility

- Command: `python -m experiments.feature_selection`
- Summary: `results/tables/feature_selection_comparison.csv`
- Per-fold metrics: `results/tables/feature_selection_fold_results.csv`
- Figure: `results/figures/feature_selection_comparison.png`
