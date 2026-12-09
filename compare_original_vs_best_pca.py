
import os
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# FOLDER PATHS
# --------------------------------------------------

# This script is inside the project root.

PROJECT_DIR = Path(__file__).resolve().parent

STATISTICAL_PCA_CSV = (
    PROJECT_DIR
    / "01_Statistical_features"
    / "PCA"
    / "results"
    / "patch_features"
    / "pca_comparison.csv"
)

CNN_PCA_DIR = PROJECT_DIR / "02_DL_feature_extraction" / "PCA" / "results"

OUTPUT_DIR = PROJECT_DIR / "pca_comparison_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Representation name, feature family, PCA comparison CSV
REPRESENTATIONS = [
    ("Statistical features", "Statistical", STATISTICAL_PCA_CSV),
    ("AlexNet", "CNN", CNN_PCA_DIR / "alexnet" / "pca_comparison.csv"),
    ("ResNet50", "CNN", CNN_PCA_DIR / "resnet50" / "pca_comparison.csv"),
    ("MobileNetV2", "CNN", CNN_PCA_DIR / "mobilenetv2" / "pca_comparison.csv"),
    ("EfficientNet-B0", "CNN", CNN_PCA_DIR / "efficientnet_b0" / "pca_comparison.csv"),
]

METRIC_COLUMNS = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
]

# --------------------------------------------------
# FUNCTIONS
# --------------------------------------------------

def load_comparison(csv_path):
    """Read a PCA comparison CSV and validate its required columns."""

    if not csv_path.exists():
        raise FileNotFoundError(f"PCA comparison CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required = {"configuration", "classifier", *METRIC_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns {sorted(missing)} in {csv_path}"
        )

    if df.empty:
        raise ValueError(f"The CSV is empty: {csv_path}")

    # Normalise the configuration labels so "Original" and "PCA ..." match
    df = df.copy()
    df["configuration"] = df["configuration"].astype(str).str.strip()

    return df


def best_row(df, mask):
    """Return the row with the highest accuracy (tie-break on macro-F1)."""

    candidates = df[mask].sort_values(
        ["accuracy", "f1_macro", "classifier"],
        ascending=[False, False, True],
    )

    if candidates.empty:
        raise ValueError("No matching rows found.")

    return candidates.iloc[0]


def to_percentage(value):
    value = float(value)
    return value * 100 if value <= 1 else value


# --------------------------------------------------
# EXTRACT ORIGINAL AND BEST-PCA ACCURACIES
# --------------------------------------------------

results = []

for name, family, csv_path in REPRESENTATIONS:

    print(f"\nProcessing {name}...")

    df = load_comparison(csv_path)

    original = best_row(df, df["configuration"] == "Original")
    best_pca = best_row(df, df["configuration"].str.startswith("PCA"))

    row = {
        "representation": name,
        "feature_family": family,
        "source_csv": str(csv_path.relative_to(PROJECT_DIR)),
        "original_classifier": original["classifier"],
        "original_accuracy": to_percentage(original["accuracy"]),
        "original_f1_macro": to_percentage(original["f1_macro"]),
        "best_pca_configuration": best_pca["configuration"],
        "best_pca_classifier": best_pca["classifier"],
        "best_pca_accuracy": to_percentage(best_pca["accuracy"]),
        "best_pca_f1_macro": to_percentage(best_pca["f1_macro"]),
        "best_pca_reduced_features": (
            int(best_pca["reduced_features"])
            if "reduced_features" in df.columns
            else np.nan
        ),
        "best_pca_explained_variance": (
            float(best_pca["explained_variance"])
            if "explained_variance" in df.columns
            else np.nan
        ),
    }

    row["delta_accuracy"] = (
        row["best_pca_accuracy"] - row["original_accuracy"]
    )

    results.append(row)

    print(
        f"  Original: {row['original_accuracy']:.2f}% "
        f"({row['original_classifier']})"
    )
    print(
        f"  Best PCA: {row['best_pca_accuracy']:.2f}% "
        f"({row['best_pca_configuration']} - {row['best_pca_classifier']})"
    )

results_df = pd.DataFrame(results)

# Round metric columns for a cleaner CSV (floating point artefacts)
for column in [
    "original_accuracy",
    "original_f1_macro",
    "best_pca_accuracy",
    "best_pca_f1_macro",
    "delta_accuracy",
]:
    results_df[column] = results_df[column].round(4)

csv_path = OUTPUT_DIR / "original_vs_best_pca_accuracy.csv"
results_df.to_csv(csv_path, index=False)

# --------------------------------------------------
# CREATE COMPARISON GRAPH
# --------------------------------------------------

labels = results_df["representation"].tolist()

x = np.arange(len(labels))
width = 0.35

original_accuracies = results_df["original_accuracy"].tolist()
pca_accuracies = results_df["best_pca_accuracy"].tolist()

fig, ax = plt.subplots(figsize=(13, 7))

ax.bar(
    x - width / 2,
    original_accuracies,
    width,
    label="Original features",
    color="#4C72B0",
)

ax.bar(
    x + width / 2,
    pca_accuracies,
    width,
    label="Best PCA",
    color="#DD8452",
)

# Separate the statistical representation from the CNN representations
ax.axvline(0.5, linestyle="--", linewidth=1, color="grey", alpha=0.7)

ax.set_xlabel("Feature representation", fontsize=12)
ax.set_ylabel("Classification accuracy (%)", fontsize=12)

ax.set_title(
    "Comparison of original and best-PCA classification accuracy "
    "across the statistical and CNN feature representations",
    fontsize=13,
    fontweight="bold",
    pad=28,
)

ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=15)
ax.set_ylim(0, 100)

ax.text(
    0,
    101,
    "Statistical",
    ha="center",
    va="bottom",
    fontsize=10,
    color="grey",
)
ax.text(
    (1 + len(labels) - 1) / 2,
    101,
    "CNN",
    ha="center",
    va="bottom",
    fontsize=10,
    color="grey",
)

ax.legend(fontsize=10)
ax.grid(axis="y", linestyle="--", alpha=0.5)

# Display accuracy values above each bar
for i in range(len(labels)):

    ax.text(
        x[i] - width / 2,
        original_accuracies[i] + 1,
        f"{original_accuracies[i]:.1f}%",
        ha="center",
        fontsize=8,
    )

    ax.text(
        x[i] + width / 2,
        pca_accuracies[i] + 1,
        f"{pca_accuracies[i]:.1f}%",
        ha="center",
        fontsize=8,
    )

fig.tight_layout()

graph_path = OUTPUT_DIR / "original_vs_best_pca_accuracy.png"
fig.savefig(graph_path, dpi=300)
plt.show()

# --------------------------------------------------
# PRINT COMPARISON RESULTS
# --------------------------------------------------

print("\n=================================================")
print("ORIGINAL VS BEST-PCA ACCURACY COMPARISON")
print("=================================================")

for _, row in results_df.iterrows():

    print(f"\n{row['representation']} ({row['feature_family']})")
    print(
        f"  Original: {row['original_accuracy']:.2f}% "
        f"({row['original_classifier']})"
    )
    print(
        f"  Best PCA: {row['best_pca_accuracy']:.2f}% "
        f"({row['best_pca_configuration']} - {row['best_pca_classifier']})"
    )
    print(f"  Difference: {row['delta_accuracy']:+.2f}%")

print("\nCSV saved at:")
print(csv_path)

print("\nGraph saved at:")
print(graph_path)
