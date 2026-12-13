
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "results" / "figures"
TABLES = ROOT / "results" / "tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

# Load training data only
df = pd.read_csv(ROOT / "data/processed/train.csv")

sns.set_theme(style="whitegrid")

# 1. Class distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="y", hue="y", legend=False)
plt.xticks([0, 1], ["No", "Yes"])
plt.title("Training Class Distribution")
plt.xlabel("Subscription")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(FIGURES / "class_distribution.png", dpi=300)
plt.close()

# 2. Unknown values
unknown = df.eq("unknown").sum()
unknown = unknown[unknown > 0].sort_values()

plt.figure(figsize=(8, 5))
unknown.plot(kind="barh")
plt.title("Unknown Values by Feature")
plt.xlabel("Number of Records")
plt.tight_layout()
plt.savefig(FIGURES / "unknown_values.png", dpi=300)
plt.close()

# 3. Numerical features
numeric_cols = df.select_dtypes(
    include="number"
).columns.drop("y")

# 4. Histograms
for col in numeric_cols:
    plt.figure(figsize=(7, 5))
    sns.histplot(df[col], bins=30)
    plt.title(f"Distribution of {col}")
    plt.tight_layout()
    plt.savefig(
        FIGURES / f"distribution_{col}.png", dpi=300
    )
    plt.close()

# 5. Outlier detection using IQR
outlier_results = []

for col in numeric_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    count = (
        (df[col] < lower) |
        (df[col] > upper)
    ).sum()

    outlier_results.append({
        "feature": col,
        "lower_bound": lower,
        "upper_bound": upper,
        "outlier_count": count,
        "percentage": round(count / len(df) * 100, 2)
    })

    plt.figure(figsize=(8, 4))
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")
    plt.tight_layout()
    plt.savefig(
        FIGURES / f"boxplot_{col}.png", dpi=300
    )
    plt.close()

outliers = pd.DataFrame(outlier_results)

outliers.to_csv(
    TABLES / "outlier_analysis.csv", index=False
)

print("\n===== OUTLIER ANALYSIS =====")
print(outliers.to_string(index=False))

# 6. Correlation matrix
plt.figure(figsize=(10, 8))

sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Numerical Feature Correlation")
plt.tight_layout()
plt.savefig(FIGURES / "correlation_matrix.png", dpi=300)
plt.close()

# 7. Save descriptive statistics
df.describe().T.to_csv(
    TABLES / "descriptive_statistics.csv"
)

print("\n===== EDA COMPLETED =====")
print("Figures saved:", FIGURES)
print("Tables saved:", TABLES)
