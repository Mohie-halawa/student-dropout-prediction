
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    TARGET_COLUMN,
)

from src.features import (
    ALL_FEATURES,
    MODEL_FEATURES,
    NOMINAL_FEATURES,
    NUMERICAL_FEATURES,
    ORDINAL_FEATURES,
    BINARY_FEATURES,
)

FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")

assert set(df.columns) == set(
    ALL_FEATURES + [TARGET_COLUMN]
), "Feature schema does not match dataset"

print("Training dataset:", df.shape)
print("Candidate model features:", len(MODEL_FEATURES))


print("\n--- Numerical statistics ---")

statistics = df[NUMERICAL_FEATURES].describe().T

print(statistics)

statistics.to_csv(
    TABLES_DIR / "descriptive_statistics.csv"
)

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x=TARGET_COLUMN,
    order=[0, 1],
)

plt.xticks([0, 1], ["Non-dropout", "Dropout"])
plt.title("Training Set Class Distribution")
plt.ylabel("Number of Students")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "class_distribution.png",
    dpi=300,
)

plt.close()

numerical = [
    f for f in NUMERICAL_FEATURES
    if f in MODEL_FEATURES
]

df[numerical].hist(
    figsize=(16, 12),
    bins=30,
    edgecolor="black",
)

plt.suptitle("Numerical Feature Distributions")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "numerical_distributions.png",
    dpi=300,
)

plt.close()



outlier_results = []

for feature in numerical:
    q1 = df[feature].quantile(0.25)
    q3 = df[feature].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    mask = (
        (df[feature] < lower)
        | (df[feature] > upper)
    )

    outlier_results.append({
        "feature": feature,
        "lower_bound": lower,
        "upper_bound": upper,
        "outlier_count": int(mask.sum()),
        "outlier_percentage": mask.mean() * 100,
        "zero_iqr": iqr == 0,
    })

outliers = pd.DataFrame(outlier_results)

outliers = outliers.sort_values(
    "outlier_percentage",
    ascending=False,
)

print("\n--- Potential outliers ---")
print(outliers.to_string(index=False))

outliers.to_csv(
    TABLES_DIR / "outliers.csv",
    index=False,
)


print("\n--- Invalid value checks ---")

checks = {
    "Invalid admission grade":
        ~df["Admission grade"].between(0, 200),

    "Invalid previous qualification grade":
        ~df["Previous qualification (grade)"]
        .between(0, 200),

    "Invalid first semester grade":
        ~df["Curricular units 1st sem (grade)"]
        .between(0, 20),

    "Invalid application order":
        ~df["Application order"].between(0, 9),

    "Non-positive age":
        df["Age at enrollment"] <= 0,
}

for feature in BINARY_FEATURES:
    checks[f"Invalid binary: {feature}"] = (
        ~df[feature].isin([0, 1])
    )

for feature in numerical:
    if (
        feature.startswith("Curricular units")
        and "(grade)" not in feature
    ):
        checks[f"Negative count: {feature}"] = (
            df[feature] < 0
        )

for name, mask in checks.items():
    print(f"{name}: {mask.sum()}")

print("\n--- Encoded unknown qualifications ---")

for feature in [
    "Mother's qualification",
    "Father's qualification",
]:
    print(f"{feature}: {(df[feature] == 34).sum()}")



correlation_features = [
    feature
    for feature in (
        NUMERICAL_FEATURES
        + BINARY_FEATURES
        + ORDINAL_FEATURES
    )
    if feature in MODEL_FEATURES
]

correlation = df[
    correlation_features + [TARGET_COLUMN]
].corr()

plt.figure(figsize=(15, 12))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
)

plt.title("Training Feature Correlation Matrix")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "correlation_matrix.png",
    dpi=300,
)

plt.close()

print("\n--- Correlation with target ---")

target_corr = correlation[TARGET_COLUMN].drop(
    TARGET_COLUMN
)

print(
    target_corr.sort_values(
        key=abs,
        ascending=False,
    )
)



comparison_features = [
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for feature, ax in zip(
    comparison_features,
    axes.flatten(),
):
    sns.boxplot(
        data=df,
        x=TARGET_COLUMN,
        y=feature,
        ax=ax,
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Non-dropout", "Dropout"])
    ax.set_xlabel("Outcome")
    ax.set_title(feature)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "features_by_outcome.png",
    dpi=300,
)

plt.close()



approved = "Curricular units 1st sem (approved)"
grade = "Curricular units 1st sem (grade)"
enrolled = "Curricular units 1st sem (enrolled)"

print("\n--- Zero approved units ---")

print(
    df.groupby(df[approved].eq(0))[TARGET_COLUMN]
    .agg(["count", "sum", "mean"])
)

print("\n--- Zero first-semester grade ---")

print(
    df.groupby(df[grade].eq(0))[TARGET_COLUMN]
    .agg(["count", "sum", "mean"])
)

print("\n--- Academic feature correlations ---")

print(df[[approved, grade, enrolled]].corr())

print("\n--- Academic consistency checks ---")

print(
    "Approved units greater than enrolled units:",
    (df[approved] > df[enrolled]).sum(),
)

print(
    "Zero approved units with positive grade:",
    ((df[approved] == 0) & (df[grade] > 0)).sum(),
)

print(
    "Positive approved units with zero grade:",
    ((df[approved] > 0) & (df[grade] == 0)).sum(),
)

print("\nEDA completed.")
