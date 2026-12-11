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