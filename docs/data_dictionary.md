# Data Dictionary

The UCI source contains 36 original input columns and one target. Names below match the repository CSV. **Documented** ranges or codes come from the dataset description. **Observed** ranges are the minimum and maximum of the project's 3,539 training records, using the [descriptive statistics](../results/tables/descriptive_statistics.csv) and training split. Observed limits describe this sample. The official code lists can include values absent from training. [UCI dataset and variable descriptions](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)

### Preprocessing key

- **Nominal** · Most-frequent imputation, then one-hot encoding with unknown codes ignored. Training codes are recorded in [model metadata](../artifacts/model_metadata.json). The app's verified label mappings are in [`src/uci_categories.py`](../src/uci_categories.py). For long code lists below, use UCI's Variables table for the full documented values.
- **Numerical / ordinal** · Median imputation, then standardization in the final pipeline. Counts and ordinal values are represented numerically. Experiments with unscaled inputs omitted standardization.
- **Binary** · Most-frequent imputation. Input codes remain 0 or 1 before imputation, with no one-hot encoding or scaling.
- **Excluded** · Omitted before modeling. See [feature definitions](../src/features.py) for the inclusion lists and [preprocessing code](../src/preprocessing.py) for the transformers.

### Enrollment and background

| Original field | Meaning | Type | Documented values or observed range | Model use |
| --- | --- | --- | --- | --- |
| `Marital Status` | Marital status at enrollment | Integer code | Documented 1 single, 2 married, 3 widowed, 4 divorced, 5 domestic partnership, 6 legally separated | Included, nominal |
| `Application mode` | Admission route | Integer code | Documented admissions routes, e.g. 1 first-round general admission, 42 transfer, 43 program change. Full codes in UCI. | Included, nominal |
| `Application order` | Preference rank of the application | Ordinal integer | Documented 0 first choice through 9 last choice. Observed 0–9. | Included, ordinal |
| `Course` | Degree program | Integer code | Documented program codes, e.g. 9147 Management, 9500 Nursing, 9991 evening Management. Full codes in UCI. | Included, nominal |
| `Daytime/evening attendance` | Attendance schedule | Binary integer | Documented 0 evening, 1 daytime | Included, binary |
| `Previous qualification` | Qualification before enrollment | Integer code | Documented education codes, e.g. 1 secondary education, 2 bachelor's degree. Full codes in UCI. | Included, nominal |
| `Previous qualification (grade)` | Grade for prior qualification | Continuous | Documented 0–200. Observed 95–190. | Included, numerical |
| `Nacionality` | Student nationality, using the original spelling | Integer code | Documented country codes, e.g. 1 Portuguese, 2 German. Full codes in UCI. | Excluded, sensitive input |
| `Mother's qualification` | Recorded maternal education | Integer code | Documented education codes, including 34 unknown. Full codes in UCI. | Included, nominal |
| `Father's qualification` | Recorded paternal education | Integer code | Documented education codes, including 34 unknown. Full codes in UCI. | Included, nominal |
| `Mother's occupation` | Recorded maternal occupation | Integer code | Documented occupation codes, including 0 student, 90 other situation and 99 recorded blank. Full codes in UCI. | Included, nominal |
| `Father's occupation` | Recorded paternal occupation | Integer code | Documented occupation codes, including 0 student, 90 other situation and 99 recorded blank. Full codes in UCI. | Included, nominal |
| `Admission grade` | Grade used for admission | Continuous | Documented 0–200. Observed 95–190. | Included, numerical |
| `Displaced` | Recorded displaced-student indicator | Binary integer | Documented 0 no, 1 yes | Included, binary |
| `Educational special needs` | Recorded educational special needs indicator | Binary integer | Documented 0 no, 1 yes | Excluded, sensitive input |
| `Debtor` | Recorded debtor indicator | Binary integer | Documented 0 no, 1 yes | Excluded, recording time unclear |
| `Tuition fees up to date` | Whether tuition was current when recorded | Binary integer | Documented 0 no, 1 yes | Excluded, recording time unclear |
| `Gender` | Recorded binary gender code in the source | Binary integer | Documented 0 female, 1 male | Excluded, sensitive input |
| `Scholarship holder` | Scholarship indicator | Binary integer | Documented 0 no, 1 yes | Included, binary |
| `Age at enrollment` | Recorded age at enrollment in years | Integer | Observed 17–62. UCI describes the field without giving limits. | Included, numerical |
| `International` | International student indicator | Binary integer | Documented 0 no, 1 yes | Included, binary |

### Academic performance and economic context

| Original field | Meaning | Type | Documented values or observed range | Model use |
| --- | --- | --- | --- | --- |
| `Curricular units 1st sem (credited)` | First-semester units credited | Integer count | Observed 0–20 | Included, numerical |
| `Curricular units 1st sem (enrolled)` | First-semester units enrolled | Integer count | Observed 0–26 | Included, numerical |
| `Curricular units 1st sem (evaluations)` | First-semester evaluations recorded | Integer count | Observed 0–45 | Included, numerical |
| `Curricular units 1st sem (approved)` | First-semester units passed | Integer count | Observed 0–26 | Included, numerical |
| `Curricular units 1st sem (grade)` | First-semester average grade | Continuous | Documented 0–20. Observed 0–18. | Included, numerical |
| `Curricular units 1st sem (without evaluations)` | First-semester units with no evaluations | Integer count | Observed 0–12 | Included, numerical |
| `Curricular units 2nd sem (credited)` | Second-semester units credited | Integer count | Observed 0–19 | Excluded, future information |
| `Curricular units 2nd sem (enrolled)` | Second-semester units enrolled | Integer count | Observed 0–23 | Excluded, future information |
| `Curricular units 2nd sem (evaluations)` | Second-semester evaluations recorded | Integer count | Observed 0–33 | Excluded, future information |
| `Curricular units 2nd sem (approved)` | Second-semester units passed | Integer count | Observed 0–20 | Excluded, future information |
| `Curricular units 2nd sem (grade)` | Second-semester average grade | Continuous | Documented 0–20. Observed 0–18.5714. | Excluded, future information |
| `Curricular units 2nd sem (without evaluations)` | Second-semester units with no evaluations | Integer count | Observed 0–12 | Excluded, future information |
| `Unemployment rate` | Economic unemployment rate | Continuous percentage | Observed 7.6–16.2%. UCI gives units without fixed bounds. | Included, numerical |
| `Inflation rate` | Economic inflation rate | Continuous percentage | Observed −0.8–3.7%. UCI gives units without fixed bounds. | Included, numerical |
| `GDP` | GDP value as recorded by the source | Continuous | Observed −4.06–3.51. UCI's variable description does not specify units or bounds. | Included, numerical |
| `Target` | Recorded outcome at the course outcome horizon | Categorical label | Documented Dropout, Enrolled, Graduate | Outcome only. Dropout becomes 1. Enrolled and Graduate become 0. |

The count fields have nonnegative values, with no fixed upper limit stated in the source descriptions. The app validates that approved units, credited units and units without evaluations do not exceed enrolled units when both counts are present. Past encoded unknown values are preserved as categories. A blank app input is imputed by the pipeline. These are distinct cases.
