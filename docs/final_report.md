# Student Dropout Prediction: A Machine Learning Decision-Support System

**Data Mining and Machine Learning**

An-Najah National University · Computer Engineering

| Submission details | |
| --- | --- |
| Student 1 | [Full name] · [Student ID] |
| Student 2, if applicable | [Full name] · [Student ID] |
| Instructor | [Instructor name] |
| Submission date | [Submission date] |

<!-- pagebreak -->

## Abstract

This project estimates student dropout risk after the first semester using 4,424 records from the UCI Predict Students' Dropout and Academic Success dataset. Six classifier families and simple baselines were evaluated with stratified cross-validation. Logistic Regression with all 25 eligible inputs and `C=1` was selected using a cost of five units for a missed dropout and one unit for a false alert. On the 885-record holdout, the fixed 0.19 threshold achieved 84.86% recall, 0.6789 F1 and 400 cost units. The same fitted model at 0.50 achieved 64.79% recall and 542 cost units. Holdout ROC-AUC was 0.8871 and Brier score was 0.1149. A Streamlit application presents estimates, outreach guidance and the saved evaluation.

## 1. Introduction and Problem Definition

An advisor with limited time needs a way to prioritize supportive check-ins. This project estimates whether a student will have the recorded dropout outcome given eligible enrollment information and first-semester records. An alert can lead to a conversation about academic progress, tutoring or other assistance. Academic advisors retain responsibility for the decision. The system is for supportive, non-punitive outreach.

A false negative can mean a missed opportunity to offer support. A false positive uses advising time and may create an unnecessary contact. The project assigns five cost units to a false negative and one to a false positive, so total cost is **5 × FN + FP**. These weights express an assumed decision priority and have no monetary units. Accuracy alone masks missed cases because a majority-class rule can correctly classify many non-dropouts while failing to detect any dropout.

## 2. Dataset and Exploratory Data Analysis

The [UCI dataset](https://doi.org/10.24432/C5MC89) contains 36 original inputs and a three-class outcome. The original labels were Graduate (2,209), Dropout (1,421) and Enrolled (794). Mapping Dropout to 1 and the other labels to 0 produced 1,421 positives (32.12%) and 3,003 negatives. The training set contains 1,137 positives and 2,402 negatives. The negative label treats unresolved Enrolled outcomes as non-dropout at recording time.

![Class distribution in the 3,539-record training set](../results/figures/class_distribution.png)

*Figure 1. The training set contains about twice as many non-dropouts as dropouts.*

<!-- pagebreak -->

### 2.1 Quality checks and feature eligibility

Inspection of the source data found no explicit missing cells or exact duplicate rows. The training data included the encoded unknown qualification in 97 maternal and 85 paternal records. Range and consistency checks found no violations of the checked rules. A 1.5-IQR rule flagged 16.73% of first-semester grades. Some count fields had an IQR of zero, including credited units and units without evaluations. These observations were retained because unusual values can be legitimate.

In training, 77.78% of students with zero approved units had the dropout label, compared with 23.09% of those with at least one. First-semester approved units and grades had Pearson correlations of -0.4823 and -0.4697 with the binary target. Zero approvals and zero grades occurred in the same 585 observations. These associations motivate ablation and robustness tests and do not establish causal effects.

![Admission and first-semester feature distributions by training outcome](../results/figures/features_by_outcome.png)

*Figure 2. Training distributions show separation and overlap between the two recorded outcomes.*

The 25 eligible inputs consist of **13 numerical or ordinal values** (application order, previous qualification grade, admission grade, enrollment age, six first-semester measures, unemployment, inflation and GDP), **eight nominal variables** (marital status, application mode, course, previous qualification, and each parent's education and occupation), and **four binary variables** (daytime/evening schedule, displaced, scholarship and international status). The [data dictionary](data_dictionary.md) lists exact field names. Six second-semester fields were excluded because they are unavailable at first-semester scoring. Gender, nationality and educational special needs were excluded as sensitive inputs. Debtor status and tuition fee status were excluded because the recording time was unclear. Actual dropout dates are unknown, so lead time cannot be measured.

## 3. Data Preprocessing and Experimental Methodology

The fixed, stratified 80/20 split with seed 42 produced 3,539 training and 885 holdout records. Training comparisons used shuffled, stratified five-fold cross-validation with the same seed. The pipeline applied median imputation to numerical inputs, most-frequent imputation to nominal and binary inputs, and one-hot encoding to nominal inputs. The encoder ignored unfamiliar codes. Scaling experiments toggled `StandardScaler` for numerical and ordinal inputs. The final Logistic Regression pipeline uses scaling and all eligible inputs.

Each fold fitted the pipeline using its training partition only. ANOVA selection, where used, operated on transformed training columns inside the pipeline. Models, feature sets, hyperparameters and decision thresholds were compared using training-fold predictions. The holdout was reserved for evaluation after the configuration was fixed. Reusing the same training folds for several selection decisions can make cross-validation estimates optimistic.

<!-- pagebreak -->

## 4. Machine Learning Models

| Classifier | Role and implementation |
| --- | --- |
| K-Nearest Neighbors (KNN) | Local majority vote over nearby training cases. Scaling and feature selection change the distance calculation. |
| Gaussian Naive Bayes | Class-conditional Gaussian likelihoods with a conditional independence assumption. |
| Decision Tree | Recursive rules over input values. Depth and minimum leaf size control the ability to fit small groups. |
| Random Forest | Ensemble of randomized trees that averages probability estimates. |
| Logistic Regression | Linear combination of the transformed inputs on a log-odds scale, with probability estimates from the logistic link. |
| Support Vector Machine (SVM) | Radial basis function classifier. Its decision function provides ranking scores. Sigmoid calibration was used for the probability-threshold comparison. |

The simple baselines predict the most frequent training label, flag every student, or flag students with zero first-semester approved units. Always Dropout was added after the initial comparison to make the high-recall cost reference explicit.

### 4.1 NumPy KNN verification

The implementation computes Euclidean distances to the stored training rows, stably sorts those distances, and takes the first *k* neighbors. It counts class votes, divides by *k* for probability estimates and returns the class with the largest vote. With identical fold-local preprocessing, `k=5`, Euclidean distance and uniform weighting, it matched scikit-learn's brute-force implementation on **all 3,539 validation predictions**. All five folds showed 100% probability agreement within numerical tolerance and zero prediction mismatches. The NumPy implementation was slower in the recorded fold timings and its agreement is specific to the evaluated setup. Near-tied distances can change library predictions across thread settings (Section 5.2).

## 5. Controlled Experiments and Results

### 5.1 Baseline comparison

*Table 1. Initial training cross-validation means. Cost sums validation-fold errors.*

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8296 | 0.7943 | 0.6350 | 0.7053 | 0.8809 | 2,263 |
| Random Forest | 0.8234 | 0.8125 | 0.5867 | 0.6808 | 0.8637 | 2,505 |
| SVM | 0.8237 | 0.8262 | 0.5717 | 0.6754 | 0.8751 | 2,572 |
| KNN / NumPy KNN | 0.7869 | 0.7475 | 0.5083 | 0.6050 | 0.7908 | 2,990 |
| Decision Tree | 0.7443 | 0.6024 | 0.6060 | 0.6039 | 0.7079 | 2,697 |
| Gaussian Naive Bayes | 0.3461 | 0.3256 | 0.9666 | 0.4871 | 0.5119 | 2,466 |
| Zero Approved Units | 0.7706 | 0.7780 | 0.4001 | 0.5283 | — | 3,540 |
| Majority Class | 0.6787 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 5,685 |

The majority rule missed every dropout. Gaussian Naive Bayes detected many positives, with low precision and weak ranking. Logistic Regression led the initial table on F1, ROC-AUC and cost. The rule based on approved units supplies hard labels without a continuous ROC score.

<!-- pagebreak -->

### 5.2 Feature scaling

*Table 2. Unscaled → StandardScaler, with all other model settings fixed.*

| Model | Validation F1 | ROC-AUC | Cost |
| --- | ---: | ---: | ---: |
| KNN | 0.5927 → 0.6050 | 0.7780 → 0.7908 | 3,051 → 2,990 |
| RBF SVM | 0.5299 → 0.6754 | 0.8299 → 0.8751 | 3,530 → 2,572 |

Standardizing numerical inputs reduced differences due to measurement units. The RBF kernel was particularly sensitive to scaling. The effective value of `gamma="scale"` also changed with the variance of the processed inputs.

### 5.3 Feature selection

*Table 3. Mean validation F1 for all features and the top transformed columns, ranked with fold-local ANOVA F scores.*

| Model | All | Top 10 | Top 20 | Top 30 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7053 | 0.6638 | 0.6870 | 0.6881 |
| KNN | 0.6050 | 0.6348 | 0.6499 | 0.6378 |
| SVM | 0.6754 | 0.6454 | 0.6599 | 0.6740 |

Top-20 KNN reduced cost from 2,990 to 2,594. Removing columns can improve neighborhood distances when the discarded columns add noise. Selection reduced Logistic Regression and SVM ROC-AUC at every tested subset size. The SVM top-30 cost was slightly lower (2,564 versus 2,572), illustrating how ranking and one threshold can respond differently. ANOVA ranks individual transformed columns and can overlook combinations of features.

The top-20 untuned KNN F1 changed from 0.6499 in Experiment 006 to 0.6528 in Experiment 007. A fixed-pipeline diagnostic reproduced the difference. Changing OpenMP from one to eight threads altered 41 probability estimates and six class decisions at tied or numerically indistinguishable neighbor boundaries. Changing BLAS threads alone had no effect in the diagnostic.

### 5.4 Hyperparameter tuning

*Table 4. Grid search selected the highest mean validation F1 across 68 configurations. KNN uses the matched top-20 starting point.*

| Model | Search space | Selected setting | F1 before → after |
| --- | --- | --- | ---: |
| KNN | k: 3, 5, 7, 11, 15, 21. Uniform or distance weighting. | k=7, uniform | 0.6528 → 0.6706 |
| Logistic Regression | C: 0.01, 0.1, 1, 10, 100. | C=1 | 0.7053 → 0.7053 |
| Decision Tree | Depth: 3, 5, 10, 15, unlimited. Leaf minimum: 1, 5, 10, 20. | Depth 5, leaf 20 | 0.6039 → 0.6725 |
| Random Forest | Trees: 100, 200. Depth: 5, 10, unlimited. Leaf minimum: 1, 5, 10. | 200 trees, unlimited, leaf 1 | 0.6808 → 0.6826 |
| RBF SVM | C: 0.1, 1, 10. Gamma: scale, 0.01, 0.1. | C=10, gamma=0.01 | 0.6754 → 0.6922 |
| Gaussian Naive Bayes | Variance smoothing: 10⁻¹¹, 10⁻⁹, 10⁻⁷, 10⁻⁵. | 10⁻⁵ | 0.4871 → 0.5538 |

The tuned tree narrowed its training–validation F1 gap from 0.3961 to 0.0321. Logistic Regression retained its default C. The forest added 100 trees for a gain of 0.0018 F1 (from unrounded scores). Tuning Gaussian Naive Bayes raised cost from 2,466 to 3,090 despite improving F1. SVM with C=0.1 and gamma=0.1 scored 0.4872 F1 and cost 3,829.

<!-- pagebreak -->

### 5.5 Model complexity

The unrestricted tree reached 1.0000 training F1 and 0.6039 validation F1, indicating overfitting. Depth 1 achieved training and validation F1 of 0.6750 and 0.6752, so a shallow tree offered a useful cost baseline. In the controlled KNN sweep, `k=1` produced 0.9699 training F1 and 0.6072 validation F1. At `k=7`, the gap narrowed to 0.0605 and validation F1 reached 0.6706. At `k=51`, training and validation F1 fell to 0.6350 and 0.6141. That pattern is consistent with excess smoothing for the default rule, although ROC-AUC rose to 0.8520.

![Training and validation F1 curves over decision tree depth](../results/figures/decision_tree_complexity.png)

*Figure 3. Additional depth improves the tree's fit to training labels while validation F1 declines at larger depths. Bands are one fold standard deviation.*

### 5.6 Training-only model selection

Logistic Regression led eight candidates at their estimator decision rules with pooled ROC-AUC of 0.8810 and cost of 2,263. The depth-1 tree had cost 2,331 and a simpler rule, with ROC-AUC of 0.7523. Logistic Regression also had the lowest Brier score, 0.1212, compared with 0.1234 for sigmoid-calibrated SVM and 0.1301 for Random Forest. SVM calibration used stratified inner folds within each outer training fold. Logistic Regression uses native probabilities and avoids the extra calibration fit. At 5:1 it ultimately achieved lower cost and fewer flags than the competing optimized SVM and forest.

### 5.7 Threshold optimization

The fitted score estimates risk. The threshold converts that estimate into an alert. For each candidate, the study evaluated probability thresholds from 0.00 to 1.00 in steps of 0.01 using pooled out-of-fold predictions. Minimum cost was the primary criterion, with higher recall and then higher precision breaking ties. For Logistic Regression, moving from **0.50 to 0.19** reduced cost from **2,263 to 1,453** and raised recall from **63.50% to 87.25%**. Precision fell from **79.34% to 57.67%** and flags rose from **910 to 1,720**. The maximum-F1 threshold, 0.34, cost 1,741. The Always Dropout reference cost 2,402.

*Table 5. Minimum-cost candidates under alternative assumed error weights.*

| FN:FP | Candidate | Threshold | Cost | Flagged |
| --- | --- | ---: | ---: | ---: |
| 1:1 | Logistic Regression | 0.55 | 601 | 23.62% |
| 2:1 | Logistic Regression | 0.34 | 916 | 34.70% |
| 5:1 | Logistic Regression | 0.19 | 1,453 | 48.60% |
| 10:1 | Sigmoid-calibrated SVM | 0.11 | 1,913 | 68.15% |

<!-- pagebreak -->

### 5.8 Robustness testing

Each model fit used a clean training fold and scored independent copies of its validation fold at the frozen 0.19 threshold. Missingness was introduced into 5%, 10%, 20% or 30% of all eligible input cells with nested masks. Gaussian noise used the training fold's own standard deviations, at 5%, 10% and 20%, with shared draws and constraints on ranges and integer counts. Academic shifts reduced approved units and first-semester grades by 10%, 20% and 30%, preserving count and grade constraints. The final scenario substituted unseen codes into 10% of categorical cells.

*Table 6. Training-fold robustness. F1 and ROC-AUC are fold means. Counts and costs are pooled.*

| Scenario | F1 | ROC-AUC | FN | FP | Cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.6946 | 0.8809 | 145 | 728 | 1,453 |
| Missing 5% | 0.6888 | 0.8692 | 167 | 710 | 1,545 |
| Missing 10% | 0.6759 | 0.8536 | 193 | 713 | 1,678 |
| Missing 20% | 0.6507 | 0.8267 | 242 | 719 | 1,929 |
| Missing 30% | 0.6252 | 0.7989 | 288 | 729 | 2,169 |
| Noise 5% | 0.6947 | 0.8809 | 146 | 726 | 1,456 |
| Noise 10% | 0.6851 | 0.8779 | 153 | 753 | 1,518 |
| Noise 20% | 0.6593 | 0.8657 | 149 | 874 | 1,619 |
| Academic shift 10% | 0.6174 | 0.8716 | 88 | 1,213 | 1,653 |
| Academic shift 20% | 0.6038 | 0.8732 | 67 | 1,338 | 1,673 |
| Academic shift 30% | 0.5501 | 0.8564 | 29 | 1,784 | 1,929 |
| Unseen codes 10% | 0.6979 | 0.8797 | 148 | 708 | 1,448 |

![Pooled cost by corruption scenario, split into weighted missed dropouts and false alerts](../results/figures/robustness_cost.png)

*Figure 4. Missing values raise cost chiefly through missed dropouts. Reduced academic inputs raise it chiefly through false alerts.*

The 30% missingness case had the highest cost (+716), while the 30% academic shift had the lowest F1 and flagged 81.72% of records. Unseen codes reduced cost by five in this draw while adding three missed dropouts. These perturbations retain the original labels and measure sensitivity to changes in the input records. Real changes in student outcomes or recording practices require new validation.

<!-- pagebreak -->

## 6. Final Holdout Evaluation

After robustness testing, the frozen pipeline was fitted on all 3,539 training records and applied to the reserved 885 records. The two thresholds were applied to the same probabilities. Holdout scores and operating points below are from the saved [evaluation CSV](../results/tables/final_test_results.csv). The selected rule remains 0.19.

*Table 7. Holdout metrics for the two Logistic Regression decision rules.*

| Metric | Default 0.50 | Selected 0.19 |
| --- | ---: | ---: |
| Accuracy | 0.8395 | 0.7424 |
| Precision | 0.8142 | 0.5657 |
| Recall | 0.6479 | 0.8486 |
| F1 | 0.7216 | 0.6789 |
| ROC-AUC | 0.8871 | 0.8871 |
| Brier score | 0.1149 | 0.1149 |
| Specificity | 0.9301 | 0.6922 |
| TP / TN / FP / FN | 184 / 559 / 42 / 100 | 241 / 416 / 185 / 43 |
| Flagged | 226 (25.54%) | 426 (48.14%) |
| Error cost | 542 | 400 |

![Holdout confusion matrices at the default and selected thresholds](../results/figures/final_confusion_matrices.png)

*Figure 5. The 0.19 rule detected 57 additional dropouts and issued 143 additional false alerts.*

The cost reduction was 142 units (26.2%). Always Dropout flagged everyone and cost 601. The zero-approved-units rule cost 863 and Majority Class cost 1,420. The selected rule cost 201 units less than Always Dropout and flagged 459 fewer students. Precision and accuracy fell when the lower threshold increased the alert workload.

At 0.19, pooled training out-of-fold recall was 87.25% and holdout recall was 84.86%. Cost per student rose from 0.4106 to 0.4520. At 0.50, the corresponding costs were 0.6394 and 0.6124. Holdout ROC-AUC and Brier score were slightly better than the out-of-fold values of 0.8810 and 0.1212. The two sets differ in size and purpose. Cross-validation informed decisions, while holdout scoring used the frozen model and threshold. These differences are descriptive for one split.

In the aggregate error profiles at 0.19, 29 of 43 missed dropouts had four or more approved units and a grade of at least 12. All 28 non-dropouts with one to three approved units and a grade below 12 received an alert. The patterns show where academic inputs can disagree with the final recorded outcome. Small groups were suppressed and the profiles contain no individual records.

<!-- pagebreak -->

## 7. Streamlit Decision-Support Application

The app provides a 25-field form for first-semester records. It checks numeric ranges and course-unit counts, then passes blank inputs to the fitted imputers. Selecting **Predict** displays the Logistic Regression estimate for the dropout class and the classification given the fixed 0.19 threshold. An **At Risk** classification supports a check-in with the student. The estimate remains uncertain for an individual student.

## 8. Limitations and Future Work

**Outcome and timing.** The binary target groups Enrolled with Graduate. Later outcomes for students still enrolled are unknown. The project requires first-semester records, and the lack of dropout timestamps prevents estimating how much notice the alert provides. Some first-semester measures may reflect disengagement already underway.

**Generalization and fairness.** The data originate from one institutional setting. The held-out records come from the same dataset, with no external or temporal validation. Excluding selected sensitive columns does not establish subgroup fairness because other inputs can still reflect group differences. A future study could validate on later cohorts and other institutions and report subgroup error rates with sample sizes and uncertainty.

**Calibration and missing data.** The final model uses native Logistic Regression probabilities. The holdout reliability diagram and Brier score summarize this cohort. They do not establish reliability for individual students or new distributions. Extensive missingness raised error cost, and reduced academic inputs caused many more alerts. Future work could assess systematic missingness and validate probability calibration on a separately reserved cohort.

**Costs and workload.** The 5:1 cost ratio encodes an assumption. The 0.19 rule flagged 48.14% of the holdout, a substantial potential workload. An institution would need to measure outreach capacity, test whether alerts arrive early enough to help, and evaluate interventions before relying on such a system in practice. No intervention outcomes were measured here.

## 9. Conclusion

Under the chosen cost assumption, Logistic Regression with all 25 inputs and threshold 0.19 offered the strongest training-only combination of error cost, probability quality and simplicity. On the reserved split, the rule identified 241 of 284 recorded dropouts and had the lowest cost of the evaluated decision rules. Extensive missingness increased missed cases, and shifted academic inputs increased alerts. The Streamlit form gives advisors a classification and an estimated probability for a supportive check-in.

## References

- An-Najah National University, Computer Engineering. *Data Mining & Machine Learning: Semester Project Brief*. Supplied course handout.
- Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository. [doi:10.24432/C5MC89](https://doi.org/10.24432/C5MC89).
- Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). Predicting student dropout and academic success. *Data*, 7(11), 146. [doi:10.3390/data7110146](https://doi.org/10.3390/data7110146).
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. [Article](https://jmlr.org/papers/v12/pedregosa11a.html).
- Streamlit. *Streamlit documentation*. [Official documentation](https://docs.streamlit.io/).
