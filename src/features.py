
NOMINAL_FEATURES = [
    "Marital Status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]

BINARY_FEATURES = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]

ORDINAL_FEATURES = [
    "Application order",
]

NUMERICAL_FEATURES = [
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]

ALL_FEATURES = (
    NOMINAL_FEATURES
    + BINARY_FEATURES
    + ORDINAL_FEATURES
    + NUMERICAL_FEATURES
)


# Information unavailable at prediction time.
TEMPORAL_EXCLUSIONS = [
    feature
    for feature in ALL_FEATURES
    if "2nd sem" in feature
]

# Exclude from the initial predictive model.
SENSITIVE_EXCLUSIONS = [
    "Gender",
    "Nacionality",
    "Educational special needs",
]

# Exclude until recording time can be established.
TIMING_EXCLUSIONS = [
    "Debtor",
    "Tuition fees up to date",
]

EXCLUDED_FEATURES = (
    TEMPORAL_EXCLUSIONS
    + SENSITIVE_EXCLUSIONS
    + TIMING_EXCLUSIONS
)

MODEL_FEATURES = [
    feature
    for feature in ALL_FEATURES
    if feature not in EXCLUDED_FEATURES
]

MODEL_NOMINAL_FEATURES = [
    f for f in NOMINAL_FEATURES
    if f in MODEL_FEATURES
]

MODEL_NUMERICAL_FEATURES = [
    f for f in NUMERICAL_FEATURES + ORDINAL_FEATURES
    if f in MODEL_FEATURES
]

MODEL_BINARY_FEATURES = [
    f for f in BINARY_FEATURES
    if f in MODEL_FEATURES
]

assert set(MODEL_FEATURES) == set(
    MODEL_NOMINAL_FEATURES
    + MODEL_NUMERICAL_FEATURES
    + MODEL_BINARY_FEATURES
)

assert len(MODEL_FEATURES) == (
    len(MODEL_NOMINAL_FEATURES)
    + len(MODEL_NUMERICAL_FEATURES)
    + len(MODEL_BINARY_FEATURES)
)