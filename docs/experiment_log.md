# Experiment Log

## Experiment 001 - Dataset Inspection

### Objective

Confirm the source dimensions, target labels and basic data quality before splitting.

### Configuration and results

`python -m src.inspect_data` inspects `data/raw/students.csv`, the UCI Predict Students' Dropout and Academic Success dataset. The saved source has 4,424 rows, 36 input columns and one target. It contains 2,209 Graduate, 1,421 Dropout and 794 Enrolled records, with zero explicit missing entries and zero exact duplicate rows.

### Observations, limitations and conclusion

Dropout accounts for 32.12% of source records, so later comparisons need a majority-class baseline and class-specific metrics. Encoded unknown categories can be present despite the absence of blank cells. The original outcome labels were retained in the raw CSV and recoded only in the split files.

## Experiment 002 - Stratified Data Splitting

### Objective

Establish a fixed holdout for evaluation after model and threshold selection.

### Configuration

`python -m src.split_data` maps Dropout to 1 and Graduate or Enrolled to 0, then applies a stratified 80/20 split with seed 42.

### Results

| Split | Records | Dropout | Non-dropout | Dropout share |
| --- | ---: | ---: | ---: | ---: |
| Training | 3,539 | 1,137 | 2,402 | 32.13% |
| Holdout | 885 | 284 | 601 | 32.09% |

### Observations, limitations and conclusion

The split preserves the source dropout share to rounding and was reused for the recorded experiments. Stratification controls the class proportions within this dataset. It does not validate performance on a new institution or time period. The reserved split was used for the final comparison in Experiment 012.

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

The dedicated verification compared `k=5`, uniform weights and Euclidean distance on shared fold-local transformed inputs. All 3,539 predictions matched, and every fold recorded 100% probability agreement within numerical tolerance. These checks apply to the tested configuration. The later top-20 diagnostic in Experiment 009 identified numerical tie sensitivity in the library implementation.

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

## Experiment 007 — Hyperparameter Tuning

### Objective

Compare six tuned classifiers with their untuned configurations and measure how much of the KNN improvement comes from feature selection.

### Configuration

- All evaluations used the 3,539 records in `data/processed/train.csv` and identical stratified five-fold splits shuffled with seed 42.
- Each pipeline fitted its preprocessing on the training portion of each fold. KNN used StandardScaler and `SelectKBest(f_classif, k=20)` for tuning and the matched untuned run. The original all-feature KNN was included as a separate reference.
- Logistic Regression and RBF SVM used scaled numerical and ordinal features and all eligible columns. Decision Tree, Random Forest and Gaussian Naive Bayes retained their original unscaled preprocessing.
- GridSearchCV evaluated 68 candidates and retained training scores. The highest mean validation F1 selected each classifier's hyperparameters. Ties follow grid order. The search did not refit on all training records.
- Both scripts limit native math libraries to one thread per process. GridSearchCV uses up to four worker processes.
- F1 balances the precision and recall of dropout predictions. Error cost remains important for decision support because a missed dropout risk can mean a missed opportunity for outreach, while a false alarm consumes outreach capacity. The experiment uses the project's fixed relative weights of 5 per false negative and 1 per false positive.

### Search spaces

| Model | Hyperparameters |
| --- | --- |
| KNN | `n_neighbors=[3, 5, 7, 11, 15, 21]`, `weights=["uniform", "distance"]` |
| Logistic Regression | `C=[0.01, 0.1, 1, 10, 100]` |
| Decision Tree | `max_depth=[3, 5, 10, 15, None]`, `min_samples_leaf=[1, 5, 10, 20]` |
| Random Forest | `n_estimators=[100, 200]`, `max_depth=[5, 10, None]`, `min_samples_leaf=[1, 5, 10]` |
| SVM | `C=[0.1, 1, 10]`, `gamma=["scale", 0.01, 0.1]`, fixed `kernel="rbf"` |
| Gaussian Naive Bayes | `var_smoothing=[1e-11, 1e-9, 1e-7, 1e-5]` |

### Results

Arrows show matched untuned → tuned results. KNN used the top 20 transformed features in both columns. F1 and ROC-AUC are validation fold means, and cost is the sum of `5 × FN + FP` over the five folds.

| Model | Best hyperparameters by F1 | Validation F1 | ROC-AUC | Total validation cost | Training-validation F1 gap |
| --- | --- | ---: | ---: | ---: | ---: |
| KNN | `n_neighbors=7`, `weights="uniform"` | 0.6528 → 0.6706 | 0.8122 → 0.8241 | 2,576 → 2,497 | 0.0970 → 0.0605 |
| Logistic Regression | `C=1` | 0.7053 → 0.7053 | 0.8809 → 0.8809 | 2,263 → 2,263 | 0.0307 → 0.0307 |
| Decision Tree | `max_depth=5`, `min_samples_leaf=20` | 0.6039 → 0.6725 | 0.7079 → 0.8314 | 2,697 → 2,463 | 0.3961 → 0.0321 |
| Random Forest | `n_estimators=200`, `max_depth=None`, `min_samples_leaf=1` | 0.6808 → 0.6826 | 0.8637 → 0.8653 | 2,505 → 2,500 | 0.3192 → 0.3174 |
| SVM | `C=10`, `gamma=0.01` | 0.6754 → 0.6922 | 0.8751 → 0.8773 | 2,572 → 2,388 | 0.1025 → 0.0933 |
| Gaussian Naive Bayes | `var_smoothing=1e-5` | 0.4871 → 0.5538 | 0.5119 → 0.7535 | 2,466 → 3,090 | 0.0105 → 0.0356 |

The original all-feature KNN scored 0.6050 F1, 0.7908 ROC-AUC and cost 2,990. Under the same run settings, selecting 20 features reduced cost by 414, and tuning the neighborhood reduced it by a further 79.

### Observations and limitations

- Logistic Regression kept its baseline `C` and had the highest mean F1 and ROC-AUC among the F1-selected configurations. `C=10` cost 2,259 with a slightly lower F1 of 0.7024. The best-F1 setting cost 2,263.
- Tuning reduced the tree's F1 gap by 0.3640. The F1-selected forest added 100 trees and reduced total cost by five, while its training-validation gap stayed above 0.31. A shallower forest with 100 trees, depth 5 and leaf size 10 had a lower F1 of 0.5951 and higher cost of 3,181.
- SVM with `C=0.1` and `gamma=0.1` performed poorly, with F1 of 0.4872 and cost of 3,829. The best-F1 SVM cost 2,388, while `C=10` with `gamma="scale"` cost 2,339 and scored 0.6798 F1.
- Smoothing Gaussian Naive Bayes raised mean precision from 0.3256 to 0.5731 and reduced mean recall from 0.9666 to 0.5365. The resulting increase in missed dropouts raised total cost by 624 despite higher F1 and ROC-AUC.
- The repeated top-20, five-neighbor KNN scored 0.6528 F1 under the one-thread setting. A diagnostic run with the prior default thread settings reproduced the 0.6499 from Experiment 006. The table uses the same one-thread setting for all three KNN configurations.
- These are model-selection cross-validation results. Selecting a candidate and reporting its performance on the same folds can make the reported score optimistic. The reserved holdout was left untouched.

### Conclusion

Logistic Regression remained the F1 leader on the shared folds. The tuned tree had the largest F1 gain and gap reduction, and SVM improved both F1 and cost. The Gaussian Naive Bayes results show that a gain in F1 can coincide with a higher cost at the default decision rule.

### Reproducibility

- `python -m experiments.hyperparameter_tuning` completed in 252.80 seconds, measured inside the script.
- `results/tables/tuning_comparison.csv` contains the untuned and tuned metrics, fold standard deviations and elapsed times.
- `results/tables/tuning_search_results.csv` contains all 68 complete grid candidates, including non-winning settings and their fold scores and timings.
- `results/tables/best_hyperparameters.json` records the selected parameters.
- `results/figures/tuning_comparison.png` compares untuned and tuned F1.

## Experiment 008 — Underfitting and Overfitting Analysis

### Objective

Measure how tree depth and neighborhood size affect training fit, validation performance and error cost.

### Configuration

- Both models used the same training records and stratified five folds as Experiment 007. Each curve shows the means and one population standard deviation across folds.
- Decision Tree varied `max_depth` over `[1, 2, 3, 5, 10, 15, 20, None]` with the original unscaled preprocessing and baseline settings. `Unlimited` in the CSV and figure denotes `None`.
- KNN varied `n_neighbors` over `[1, 3, 5, 7, 11, 15, 21, 31, 51]` with uniform weights, StandardScaler and fold-local top-20 ANOVA feature selection.

### Results

| Model | Complexity setting | Training F1 | Validation F1 | F1 gap | ROC-AUC | Total validation cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | Depth 1 | 0.6750 | 0.6752 | -0.0002 | 0.7594 | 2,331 |
| Decision Tree | Depth 3 | 0.6602 | 0.6463 | 0.0139 | 0.8291 | 2,657 |
| Decision Tree | Depth 5 | 0.7236 | 0.6684 | 0.0552 | 0.8272 | 2,455 |
| Decision Tree | Depth 10 | 0.8824 | 0.6540 | 0.2284 | 0.7280 | 2,498 |
| Decision Tree | Unlimited | 1.0000 | 0.6039 | 0.3961 | 0.7079 | 2,697 |
| KNN | 1 neighbor | 0.9699 | 0.6072 | 0.3628 | 0.7114 | 2,712 |
| KNN | 7 neighbors | 0.7311 | 0.6706 | 0.0605 | 0.8241 | 2,497 |
| KNN | 11 neighbors | 0.7097 | 0.6684 | 0.0414 | 0.8381 | 2,556 |
| KNN | 51 neighbors | 0.6350 | 0.6141 | 0.0209 | 0.8520 | 3,044 |

### Observations and limitations

- The unlimited tree fit the training labels perfectly and had the lowest validation F1 in the tree sweep. Training F1 rose from depth 5 onward while validation F1 fell, giving clear evidence of overfitting in deeper trees.
- Depth 1 achieved the highest validation F1 and lowest cost in the tree sweep, so its small training-validation gap does not establish underfitting on those metrics. Depth 3 had the highest ROC-AUC, with lower F1 and higher cost than depth 1.
- One-neighbor KNN had a large training-validation gap. Increasing to seven neighbors narrowed that gap, raised validation F1 to its peak, and reduced cost to its minimum. The close F1 means at seven and eleven neighbors should be interpreted alongside their fold variability.
- At 51 neighbors, both training and validation F1 were below their values at seven neighbors, consistent with underfitting at the default decision rule. ROC-AUC improved to 0.8520 while cost rose to 3,044, showing that the improved ranking did not translate to better decisions at that rule.
- The curves describe these model pipelines and splits. Fold standard deviations describe variability across folds and do not provide confidence intervals for differences between configurations.

### Conclusion

Restricting tree depth or increasing KNN neighborhood size from one reduced overfitting. The findings depended on the metric. Here, a depth-1 tree and seven-neighbor KNN had the highest validation F1 and lowest cost in their respective sweeps, while other settings achieved the highest ROC-AUC.

### Reproducibility

- `python -m experiments.model_complexity` completed in 55.50 seconds, measured inside the script.
- `results/tables/model_complexity.csv` contains results for all 17 settings.
- `results/figures/decision_tree_complexity.png` and `results/figures/knn_complexity.png` show the validation curves.

## Experiment 009 — Model Selection

### Objective

Compare eight candidate configurations and three baselines at their estimator decision rules. Assess missed dropouts and alert burden alongside F1 and ranking performance.

### Configuration

- Used the 3,539 records in `data/processed/train.csv` and the same shuffled stratified five-fold splits with seed 42. Each training record received exactly one prediction from its validation fold for each candidate and baseline.
- Loaded the six tuned configurations from `best_hyperparameters.json`. Also evaluated the original Decision Tree with `max_depth=1` and the original Gaussian Naive Bayes because they performed well on cost in earlier experiments.
- Fit preprocessing in each training fold. KNN used the top 20 transformed columns selected within that fold. SVM used its uncalibrated decision function only for ranking. The zero-approved-units rule supplied labels without a continuous score.
- Restricted native math libraries to one thread per process to match Experiment 007.

### Results

Mean fold F1 gives each validation fold equal weight. Pooled F1 uses the summed confusion counts over all out-of-fold predictions. Recall, ROC-AUC, FN, FP and cost below are pooled.

| Candidate or baseline | Mean fold F1 | Pooled F1 | Recall | ROC-AUC | FN | FP | Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuned Logistic Regression | 0.7053 | 0.7054 | 0.6350 | 0.8810 | 415 | 188 | 2,263 |
| Decision Tree (depth 1) | 0.6752 | 0.6750 | 0.6420 | 0.7523 | 407 | 296 | 2,331 |
| Tuned SVM | 0.6922 | 0.6926 | 0.6104 | 0.8771 | 443 | 173 | 2,388 |
| Always Dropout | 0.4863 | 0.4863 | 1.0000 | 0.5000 | 0 | 2,402 | 2,402 |
| Tuned Decision Tree | 0.6725 | 0.6735 | 0.6051 | 0.8316 | 449 | 218 | 2,463 |
| Untuned Gaussian Naive Bayes | 0.4871 | 0.4871 | 0.9666 | 0.5119 | 38 | 2,276 | 2,466 |
| Tuned KNN | 0.6706 | 0.6713 | 0.5972 | 0.8241 | 458 | 207 | 2,497 |
| Tuned Random Forest | 0.6826 | 0.6827 | 0.5866 | 0.8651 | 470 | 150 | 2,500 |
| Tuned Gaussian Naive Bayes | 0.5538 | 0.5540 | 0.5365 | 0.7524 | 527 | 455 | 3,090 |
| Zero Approved Units | 0.5283 | 0.5285 | 0.4002 | — | 682 | 130 | 3,540 |
| Majority Class | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 1,137 | 0 | 5,685 |

### Observations and limitations

- Logistic Regression, the depth-1 tree and SVM were the only candidates whose default error cost beat Always Dropout. The simpler depth-1 tree missed eight fewer dropouts than Logistic Regression and produced 108 more false alerts, with weaker ranking discrimination.
- Majority Class attained 0.6787 accuracy while missing all 1,137 dropouts. F1 rewards precision and recall together, while the cost function gives a missed outreach opportunity five times the weight of an unnecessary alert. The tuned Gaussian Naive Bayes improved F1 over the untuned version while increasing cost by 624.
- SVM's pooled ROC-AUC compares margins produced by different fold models. Its fold ROC-AUC and pooled ROC-AUC are reported separately. The zero-approved-units rule has no ROC-AUC entry because it provides a hard label only.
- The folds overlap with those used in tuning. These are training-only model-selection results and can be optimistic.

### KNN discrepancy investigation

Reproduced the untuned top-20, five-neighbor KNN from Experiments 006 and 007 on the same stratified folds. Both runs used uniform weights, the same preprocessing and the same ANOVA selector. The fitted transformed values, ANOVA scores and selected columns were identical. With one native thread, mean F1 was 0.6528 and cost was 2,576. With eight threads, mean F1 was 0.6499 and cost was 2,594. Each run reproduced its historical fold F1, ROC-AUC and cost.

Using the same fitted classifier and validation matrix, raising only OpenMP from one to eight threads changed 41 probability estimates and six class decisions. Raising only BLAS threads changed none. For all 41 changed estimates, the fifth- and sixth-neighbor squared distances differed by at most `1.74e-17`. Repeated predictions at each setting agreed. This isolates the discrepancy to OpenMP-dependent tie handling at the neighbor cutoff.

### Conclusion

Logistic Regression had the lowest observed cost at the estimator decision rule. The depth-1 tree offered a simpler decision rule, while SVM ranked risks nearly as well as Logistic Regression. Threshold optimization assessed whether improved recall could justify the associated workload.

### Reproducibility

- `python -m experiments.model_selection` completed in 28.64 seconds, measured inside the script.
- `results/tables/model_selection.csv` contains fold means, population standard deviations and pooled metrics.
- `results/tables/model_selection_fold_results.csv` and `results/tables/model_oof_predictions.csv` contain the fold and row-level results.
- `results/figures/model_selection_comparison.png` compares pooled metrics.

## Experiment 010 — Decision Threshold Optimization

### Objective

Select a model and alert threshold using training-only probabilities. Measure how the threshold changes missed dropouts, false alerts and outreach workload under different cost assumptions.

### Configuration

- Used the same eight candidates, data and outer folds as Experiment 009. Seven candidates used native `predict_proba`. SVM used `CalibratedClassifierCV` with sigmoid calibration and shuffled, stratified five-fold internal CV with seed 42. Each inner and outer fit included the preprocessing pipeline. With `ensemble=False`, the calibration map used inner out-of-fold scores and the base pipeline was fitted on the outer training fold.
- Evaluated all 101 thresholds from 0.00 through 1.00 in steps of 0.01. An alert was issued when the estimated dropout probability was at least the threshold. An exact probability of 0.50 therefore triggers an alert in this experiment. Experiment 009 used each estimator's prediction method, which can resolve tied probabilities differently. SVM also uses a different decision rule here because it is calibrated.
- Chose the minimum total cost, preferring higher recall and then higher precision on cost ties. Identical operating points used the smallest threshold. The comparison also includes each model's maximum-F1 threshold, with ties favoring lower cost, higher recall, higher precision and then the smaller threshold.
- The 1:1, 2:1, 5:1 and 10:1 FN-to-FP ratios represent assumed decision-support scenarios. A missed dropout may be a missed outreach opportunity, while a false alert uses outreach capacity. These weights do not measure financial costs or intervention effectiveness.

### Results

The arrows compare the 0.50 probability rule with each candidate's minimum-cost threshold under the 5:1 assumption. F1, recall, precision, accuracy and workload at both thresholds and at the maximum-F1 threshold are retained in the comparison CSV.

| Model | Max-F1 threshold | Min-cost threshold | FN | FP | Cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tuned Logistic Regression | 0.34 | 0.19 | 415 → 145 | 188 → 728 | 2,263 → 1,453 |
| Tuned SVM | 0.34 | 0.18 | 436 → 145 | 177 → 767 | 2,357 → 1,492 |
| Tuned Random Forest | 0.37 | 0.21 | 462 → 133 | 154 → 926 | 2,464 → 1,591 |
| Tuned Decision Tree | 0.46 | 0.15 | 443 → 175 | 225 → 961 | 2,440 → 1,836 |
| Tuned KNN | 0.29 | 0.15 | 458 → 226 | 207 → 770 | 2,497 → 1,900 |
| Decision Tree (depth 1) | 0.17 | 0.17 | 407 → 407 | 296 → 296 | 2,331 → 2,331 |
| Tuned Gaussian Naive Bayes | 0.01 | 0.00 | 527 → 0 | 455 → 2,402 | 3,090 → 2,402 |
| Untuned Gaussian Naive Bayes | 1.00 | 0.00 | 38 → 0 | 2,276 → 2,402 | 2,466 → 2,402 |

### Calibration and cost sensitivity

Calibration describes whether a predicted probability matches the observed dropout frequency among records assigned similar scores. Reliability diagrams compare these quantities in ten equal-width bins and omit empty bins. Brier scores measure mean squared probability error. Logistic Regression had the lowest observed Brier score at 0.1212, followed by sigmoid-calibrated SVM at 0.1234 and Random Forest at 0.1301. Tuned and untuned Gaussian Naive Bayes had scores of 0.2622 and 0.6538. The untuned model predicted 95.37% dropout probability on average against a 32.13% observed dropout rate.

| FN:FP cost ratio | Lowest-cost candidate | Threshold | FN | FP | Cost | Students flagged |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1:1 | Tuned Logistic Regression | 0.55 | 451 | 150 | 601 | 23.62% |
| 2:1 | Tuned Logistic Regression | 0.34 | 275 | 366 | 916 | 34.70% |
| 5:1 | Tuned Logistic Regression | 0.19 | 145 | 728 | 1,453 | 48.60% |
| 10:1 | Tuned SVM | 0.11 | 58 | 1,333 | 1,913 | 68.15% |

Higher false-negative weights generally favored lower thresholds and larger workloads. At 10:1, Logistic Regression moved to 0.08 and flagged 70.08%, with cost 1,926. SVM's threshold of 0.11 had slightly higher FN and lower FP, giving the lowest cost for that scenario. Always Dropout had cost 2,402 at every ratio.

### Observations and limitations

- The selected Logistic Regression rule raised recall from 63.50% to 87.25%, detecting 270 additional dropouts and generating 540 additional false alerts. The number flagged rose from 910 to 1,720 out of 3,539 records, or from 25.71% to 48.60%. Cost fell by 810 (35.8%) from the default and by 949 (39.5%) versus Always Dropout.
- The Logistic Regression threshold with maximum F1 was 0.34, with F1 of 0.7290 and cost of 1,741. The 0.19 threshold lowered F1 to 0.6944 and further lowered cost. Accuracy also fell from 0.8296 to 0.7533 at 0.19, because the additional true alerts came with more false alerts.
- At its cost minimum, SVM missed the same 145 dropouts as Logistic Regression and generated 39 more false alerts. The forest missed 12 fewer dropouts than Logistic Regression and generated 198 more false alerts. The depth-1 tree had lower workload and a simpler rule, with cost 2,331. Its 0.17 minimum-cost threshold produced the same decisions as 0.50.
- Neither Gaussian Naive Bayes variant improved on Always Dropout under 5:1. Both chose 0.00, which flags all records.
- Hyperparameters and thresholds were selected on the same training cross-validation data. Out-of-fold fitting and inner calibration avoid direct leakage of the held-out fold into a fit, while reuse of these scores for selection can still make the results optimistic. The reserved holdout is for later final evaluation. The reported flag rates measure workload on these records and do not establish future outreach capacity or impact.

### Conclusion

Selected tuned Logistic Regression with `C=1`, all 25 eligible inputs, native probabilities and threshold 0.19 for the 5:1 scenario. It had the lowest cost, highest probability ROC-AUC (0.8810) and lowest Brier score among the tested candidates. Its linear model has no additional calibration stage, and it flags fewer students than the minimum-cost SVM and forest. Selection saved the configuration without fitting a production model.

### Reproducibility

- `python -m experiments.threshold_optimization` completed in 77.60 seconds, measured inside the script.
- `results/tables/threshold_search_results.csv` contains all 808 threshold evaluations. `results/tables/threshold_comparison.csv` compares the default, maximum-F1 and minimum-cost settings against Always Dropout.
- `results/tables/cost_sensitivity.csv` and `results/tables/calibration_comparison.csv` contain the 32 model-by-cost scenarios and probability diagnostics.
- The figures are `results/figures/threshold_cost_curve.png`, `results/figures/threshold_precision_recall.png`, `results/figures/threshold_confusion_matrices.png` and `results/figures/calibration_curves.png`.
- `artifacts/selected_model_config.json` records the parameters, training-only metrics and cost assumptions for the selected model.

## Experiment 011 — Robustness Testing

### Objective

Measure how the frozen Logistic Regression pipeline responds to missing inputs, numerical noise, lower first-semester performance inputs and unseen category codes.

### Configuration

- Loaded the model, ordered feature list, preprocessing and 0.19 threshold from `artifacts/selected_model_config.json`. Used only the 3,539 training records and the same shuffled stratified five folds with seed 42.
- Fitted one pipeline on each clean training fold, then evaluated independent validation copies. The same fitted model and threshold were used for all 12 scenarios in each fold.
- Missingness used a seeded random cell ordering across all 25 eligible inputs, including numerical, categorical and binary columns. The 5%, 10%, 20% and 30% masks were nested within each fold.
- Gaussian noise used one shared draw per numerical cell across the three levels. Its scale was 5%, 10% or 20% of that feature's population standard deviation in the clean training fold. Numerical inputs were clipped to project grade, age, application-order and count bounds, or the training fold's observed ranges for economic indicators. Integer fields were rounded. The perturbation kept credited units and units without evaluations within enrollment counts, and approved units within both enrollment and evaluation counts. Grades were zero for zero approvals and at least the training fold's minimum positive grade otherwise.
- The academic shifts reduced first-semester approved units and semester grade by 10%, 20% or 30%. Approved units were rounded to integers, and grades remained zero for zero approvals. Other inputs, including enrollment and evaluation counts, retained their observed values.
- The unseen-category scenario replaced 10% of categorical cells with reserved codes below the training fold's minimum observed code for each column. Numerical and binary inputs were preserved. The existing one-hot encoder ignored the unseen category codes.

### Results

F1, recall and ROC-AUC are means across validation folds. FN, FP, cost and flagged percentage use the pooled counts.

| Scenario | F1 | Recall | ROC-AUC | FN | FP | Flagged | Cost | Cost change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.6946 | 0.8725 | 0.8809 | 145 | 728 | 48.60% | 1,453 | 0 |
| Missing 5% | 0.6888 | 0.8531 | 0.8692 | 167 | 710 | 47.47% | 1,545 | +92 |
| Missing 10% | 0.6759 | 0.8303 | 0.8536 | 193 | 713 | 46.82% | 1,678 | +225 |
| Missing 20% | 0.6507 | 0.7872 | 0.8267 | 242 | 719 | 45.61% | 1,929 | +476 |
| Missing 30% | 0.6252 | 0.7468 | 0.7989 | 288 | 729 | 44.59% | 2,169 | +716 |
| Noise 5% | 0.6947 | 0.8716 | 0.8809 | 146 | 726 | 48.52% | 1,456 | +3 |
| Noise 10% | 0.6851 | 0.8655 | 0.8779 | 153 | 753 | 49.08% | 1,518 | +65 |
| Noise 20% | 0.6593 | 0.8690 | 0.8657 | 149 | 874 | 52.61% | 1,619 | +166 |
| Academic shift 10% | 0.6174 | 0.9226 | 0.8716 | 88 | 1,213 | 63.92% | 1,653 | +200 |
| Academic shift 20% | 0.6038 | 0.9411 | 0.8732 | 67 | 1,338 | 68.04% | 1,673 | +220 |
| Academic shift 30% | 0.5501 | 0.9745 | 0.8564 | 29 | 1,784 | 81.72% | 1,929 | +476 |
| Unseen categories 10% | 0.6979 | 0.8699 | 0.8797 | 148 | 708 | 47.95% | 1,448 | −5 |

### Observations and limitations

- The 30% missingness scenario had the highest cost and lowest ROC-AUC. Missed dropouts rose from 145 to 288 despite nearly unchanged false alerts.
- The 30% academic shift had the lowest F1 and largest outreach burden, with 1,784 false alerts and 81.72% of records flagged. At 20% numerical noise, increased cost came mostly from false alerts.
- All scenarios completed. The unseen-category scenario had a small cost decrease of five with three additional missed dropouts. That result reflects one fixed mask and offers little evidence about other unseen codes or different rates.
- Corruptions were applied one family at a time and used one seeded realization per fold. Random missingness may differ from systematically missing information. Independent numerical perturbations can break correlations among features, even when values remain in bounds. Synthetic academic shifts keep the original labels and measure sensitivity to changed inputs. They cannot estimate future performance after a real change in student outcomes or reporting.

### Conclusion

Extensive missingness posed the greatest cost risk, and reduced academic inputs produced the largest increase in alerts. The model configuration and 0.19 threshold remained frozen for the holdout evaluation.

### Reproducibility

- `python -m experiments.robustness_testing` completed in 10.72 seconds, measured inside the script.
- `results/tables/robustness_results.csv` contains all pooled counts, means, population standard deviations and changes from clean validation data. `results/tables/robustness_fold_results.csv` contains the 60 fold-by-scenario rows.
- `results/figures/robustness_comparison.png` and `results/figures/robustness_cost.png` summarize the results.

## Experiment 012 — Final Holdout Evaluation

### Objective

Evaluate the frozen pipeline once on the reserved holdout and compare its default and selected operating points with simple baselines.

### Configuration

- Completed Experiment 011 before loading the holdout. Fitted the frozen pipeline on all 3,539 clean training records, then scored the 885 reserved records using that fit. The holdout contained 284 dropout and 601 non-dropout labels.
- Applied both thresholds to the same probability estimates. The selected decision rule remains probability ≥ 0.19. The majority baseline learned its label from the training set, and the other baselines used the existing fixed rules.
- Saved the fitted pipeline and separate metadata. Reloaded the artifact and verified exact equality of the holdout probabilities, estimator predictions and predictions from both thresholds.

### Results

The fitted pipeline had holdout ROC-AUC **0.8871**, Brier score **0.1149** and average precision **0.831**. These probability metrics are shared by both thresholds.

| Holdout decision rule | Accuracy | Precision | Recall | F1 | Specificity | TP | TN | FP | FN | Cost | Flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression at 0.50 | 0.8395 | 0.8142 | 0.6479 | 0.7216 | 0.9301 | 184 | 559 | 42 | 100 | 542 | 226 (25.54%) |
| Logistic Regression at 0.19 | 0.7424 | 0.5657 | 0.8486 | 0.6789 | 0.6922 | 241 | 416 | 185 | 43 | 400 | 426 (48.14%) |
| Always Dropout | 0.3209 | 0.3209 | 1.0000 | 0.4859 | 0.0000 | 284 | 0 | 601 | 0 | 601 | 885 (100.00%) |
| Majority Class | 0.6791 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0 | 601 | 0 | 284 | 1,420 | 0 (0.00%) |
| Zero Approved Units | 0.7887 | 0.8647 | 0.4049 | 0.5516 | 0.9700 | 115 | 583 | 18 | 169 | 863 | 133 (15.03%) |

The 0.19 rule detected 57 additional dropouts and issued 143 additional false alerts compared with 0.50. Cost fell by 142 units (26.2%) and was 201 units (33.4%) below Always Dropout. It flagged 200 more records than 0.50 and 459 fewer than Always Dropout.

| Threshold | Training OOF F1 | Holdout F1 | Training OOF recall | Holdout recall | OOF cost per student | Holdout cost per student |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 0.7054 | 0.7216 | 0.6350 | 0.6479 | 0.6394 | 0.6124 |
| 0.19 | 0.6944 | 0.6789 | 0.8725 | 0.8486 | 0.4106 | 0.4520 |

The selected rule had lower holdout recall than in training cross-validation, with roughly similar flag rates of 48.14% and 48.60%. Probability ROC-AUC went from 0.8810 to 0.8871 and Brier score went from 0.1212 to 0.1149.

### Representative failure patterns at 0.19

- Among the 43 missed dropouts, 29 had at least four approved first-semester units and a semester grade of 12 or above. Their median predicted probability was 0.102. The holdout contained 59 dropouts with that academic profile.
- All 28 non-dropouts with one to three approved units and a semester grade below 12 were flagged. The median predicted probability among those false alerts was 0.527. Another 18 false alerts had zero approved units and zero grade.
- The examples describe aggregate profiles with at least five errors and contain no individual records. They describe associations in this sample and do not explain any student's outcome.

### Limitations

- The binary label groups Graduate and Enrolled as non-dropout. Enrolled students' eventual outcomes are unknown, so some apparent false positives may involve students whose outcomes were unresolved at recording time.
- The model assumes first-semester academic measures are available when it is scored. Individual dropout timestamps are unavailable, so the lead time before withdrawal cannot be established. The model's predictions may reflect disengagement already underway.
- This is one reserved split from the same dataset. There is no external validation across institutions, time periods or recording systems. Eligibility rules and observed associations may reflect dataset-specific bias, and aggregate error counts do not establish subgroup fairness.
- The native probabilities have no separate calibration model. The reliability diagram summarizes observed frequencies in bins from one holdout and does not establish accuracy for an individual or another cohort.
- The cost ratio is an assumed relative priority for outreach. Actual costs, staff capacity and intervention effects were not measured. The selected rule flagged almost half the holdout, so the workload remains material even relative to the lower modeled error cost.

### Conclusion

The frozen 0.19 decision rule retained the lowest observed holdout cost among the evaluated rules and achieved 84.86% recall at a 48.14% flag rate. The holdout results did not alter the pipeline, feature list or threshold.

### Reproducibility

- `python -m experiments.final_evaluation` completed in 4.05 seconds, measured inside the script.
- `results/tables/final_test_results.csv` includes both holdout and explicitly labeled training out-of-fold metrics. `results/tables/final_test_predictions.csv` contains the holdout probabilities and decisions, and `results/tables/final_error_analysis.csv` contains aggregate error profiles.
- The four holdout plots are `results/figures/final_confusion_matrices.png`, `results/figures/final_roc_curve.png`, `results/figures/final_precision_recall.png` and `results/figures/final_calibration_curve.png`.
- The pipeline is in `artifacts/final_model.joblib`, with the feature schema, threshold, probabilities and evaluation details described in `artifacts/model_metadata.json`.
- `python -m pytest tests/ -v` passed all 19 tests. The focused tests exercise thresholding, error cost, missing and unseen values, serialization and feature validation using synthetic inputs.
