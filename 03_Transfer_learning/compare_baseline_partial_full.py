
import os
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# FOLDER PATHS
# --------------------------------------------------

# This script is inside:
# 03_Transfer_learning/

TRANSFER_DIR = Path(__file__).resolve().parent

APPROACHES = {
    "baseline": {
        "folder": TRANSFER_DIR / "baseline models",
        "label": "Baseline Transfer Learning",
        "color": "#4C72B0",
    },
    "partial": {
        "folder": TRANSFER_DIR / "partial fine tuning models",
        "label": "Partial Fine-Tuning",
        "color": "#DD8452",
    },
    "full": {
        "folder": TRANSFER_DIR / "full fine tuning models",
        "label": "Full Fine-Tuning",
        "color": "#55A868",
    },
}

OUTPUT_DIR = TRANSFER_DIR / "comparison_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Model folder names
models = {
    "AlexNet": "alexnet",
    "EfficientNet-B0": "efficientnet_b0",
    "MobileNetV2": "mobilenetv2",
    "ResNet50": "resnet50",
}

METRIC_COLUMNS = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
]

# --------------------------------------------------
# FUNCTION TO READ METRICS
# --------------------------------------------------

def get_metrics(model_folder):
    """Find the metrics summary CSV for a model and return its last row."""

    if not model_folder.exists():
        raise FileNotFoundError(
            f"Model folder not found: {model_folder}"
        )

    # Find the evaluation summary CSV, regardless of output folder name
    csv_files = list(
        model_folder.rglob("*metrics_summary*.csv")
    )

    if not csv_files:
        raise FileNotFoundError(
            f"No metrics summary CSV found in: {model_folder}"
        )

    csv_path = max(csv_files, key=lambda p: p.stat().st_mtime)

    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError(f"The CSV is empty: {csv_path}")

    row = df.iloc[-1]

    metrics = {}
    for column in METRIC_COLUMNS:
        if column not in df.columns:
            raise ValueError(
                f"'{column}' column not found in {csv_path}"
            )
        value = float(row[column])
        # Convert decimal metrics to percentage
        if value <= 1:
            value *= 100
        metrics[column] = value

    print(f"Read: {csv_path}")

    return metrics


# --------------------------------------------------
# EXTRACT BASELINE, PARTIAL AND FULL ACCURACIES
# --------------------------------------------------

results = []

for model_name, folder_name in models.items():

    print(f"\nProcessing {model_name}...")

    baseline_accuracy = None

    for approach, details in APPROACHES.items():

        model_folder = details["folder"] / folder_name

        metrics = get_metrics(model_folder)

        if approach == "baseline":
            baseline_accuracy = metrics["accuracy"]

        results.append(
            {
                "model": model_name,
                "approach": approach,
                "approach_label": details["label"],
                **metrics,
            }
        )

        print(
            f"  {details['label']}: "
            f"{metrics['accuracy']:.2f}% accuracy"
        )

# --------------------------------------------------
# BUILD COMPARISON TABLE
# --------------------------------------------------

results_df = pd.DataFrame(results)

baseline_lookup = (
    results_df[results_df["approach"] == "baseline"]
    .set_index("model")["accuracy"]
)

results_df["delta_accuracy_vs_baseline"] = results_df.apply(
    lambda row: (
        0.0
        if row["approach"] == "baseline"
        else row["accuracy"] - baseline_lookup[row["model"]]
    ),
    axis=1,
)

results_df["approach"] = pd.Categorical(
    results_df["approach"],
    categories=list(APPROACHES.keys()),
    ordered=True,
)

results_df = results_df.sort_values(
    ["model", "approach"]
).reset_index(drop=True)

csv_path = OUTPUT_DIR / "baseline_partial_full_comparison.csv"
results_df.to_csv(csv_path, index=False)

# --------------------------------------------------
# CREATE COMPARISON GRAPH
# --------------------------------------------------

model_names = list(models.keys())

x = np.arange(len(model_names))
width = 0.25

plt.figure(figsize=(14, 7))

for offset, (approach, details) in enumerate(APPROACHES.items()):

    accuracies = [
        results_df[
            (results_df["model"] == model_name)
            & (results_df["approach"] == approach)
        ].iloc[0]["accuracy"]
        for model_name in model_names
    ]

    positions = x + (offset - 1) * width

    bars = plt.bar(
        positions,
        accuracies,
        width,
        label=details["label"],
        color=details["color"],
    )

    for position, accuracy in zip(positions, accuracies):
        plt.text(
            position,
            accuracy + 1,
            f"{accuracy:.1f}%",
            ha="center",
            fontsize=8,
        )

plt.xlabel("CNN Models", fontsize=12)
plt.ylabel("Test Accuracy (%)", fontsize=12)

plt.title(
    "Baseline vs Partial Fine-Tuning vs Full Fine-Tuning",
    fontsize=14,
    fontweight="bold"
)

plt.xticks(x, model_names)
plt.ylim(0, 100)

plt.legend(fontsize=10)
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

# --------------------------------------------------
# SAVE GRAPH
# --------------------------------------------------

graph_path = OUTPUT_DIR / "baseline_partial_full_accuracy.png"

plt.savefig(graph_path, dpi=300)
plt.show()

# --------------------------------------------------
# PRINT COMPARISON RESULTS
# --------------------------------------------------

print("\n================================================")
print("BASELINE VS PARTIAL VS FULL FINE-TUNING")
print("================================================")

for model_name in model_names:

    print(f"\n{model_name}")

    for approach, details in APPROACHES.items():

        row = results_df[
            (results_df["model"] == model_name)
            & (results_df["approach"] == approach)
        ].iloc[0]

        print(
            f"  {details['label']}: "
            f"{row['accuracy']:.2f}% "
            f"(F1 macro: {row['f1_macro']:.2f}%) "
            f"[{row['delta_accuracy_vs_baseline']:+.2f}% vs baseline]"
        )

print("\nCSV saved at:")
print(csv_path)

print("\nGraph saved at:")
print(graph_path)
