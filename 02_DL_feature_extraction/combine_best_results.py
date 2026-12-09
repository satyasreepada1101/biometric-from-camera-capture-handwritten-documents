import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# 1. PATHS
# ============================================================

# This script is placed inside 02_DL_feature_extraction
BASE_DIR = Path(__file__).resolve().parent

# New folder outside all individual model folders
OUTPUT_DIR = BASE_DIR / "best_classifier_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Individual classifier result files
RESULT_FILES = {
    "AlexNet": BASE_DIR / "alexnet" / "classifier_results" / "classification_results.csv",

    "EfficientNet-B0": BASE_DIR / "efficientnet_b0" / "classifier_results"
                      / "efficientnet_b0_classification_results.csv",

    "MobileNetV2": BASE_DIR / "mobilenetv2" / "classifier_results"
                  / "classification_results.csv",

    "ResNet50": BASE_DIR / "resnet50" / "classifier_results"
                / "classifier_results.csv"
}


# ============================================================
# 2. READ ALL INDIVIDUAL CSV FILES
# ============================================================

all_results = []

for model_name, file_path in RESULT_FILES.items():

    if not file_path.exists():
        print(f"WARNING: File not found for {model_name}:")
        print(file_path)
        continue

    df = pd.read_csv(file_path)

    # Make sure the model name is consistent
    df["Model"] = model_name

    all_results.append(df)

    print(f"\nLoaded {model_name}")
    print(f"File: {file_path}")
    print(f"Number of classifiers: {len(df)}")


if not all_results:
    raise FileNotFoundError("No classifier result files were found.")


# Combine all individual classifier results
combined_results = pd.concat(all_results, ignore_index=True)


# ============================================================
# 3. SELECT BEST CLASSIFIER FOR EACH CNN
# ============================================================
#
# Primary criterion:
#       Highest Test Accuracy
#
# Tie-breaking criterion:
#       Highest Test F1
#
# This is important for MobileNetV2, where RF and Logistic
# Regression both have 57.5% test accuracy.
# ============================================================

best_results = (
    combined_results
    .sort_values(
        by=["Model", "Test Accuracy", "Test F1"],
        ascending=[True, False, False]
    )
    .groupby("Model", as_index=False)
    .first()
)


# Arrange models in the desired order
model_order = [
    "AlexNet",
    "EfficientNet-B0",
    "MobileNetV2",
    "ResNet50"
]

best_results["Model"] = pd.Categorical(
    best_results["Model"],
    categories=model_order,
    ordered=True
)

best_results = best_results.sort_values("Model")


# ============================================================
# 4. SAVE BEST CLASSIFIER CSV
# ============================================================

output_csv = OUTPUT_DIR / "best_classifier_per_cnn.csv"

best_results.to_csv(
    output_csv,
    index=False
)

print("\n" + "=" * 70)
print("BEST CLASSIFIER RESULTS")
print("=" * 70)

print(
    best_results[
        [
            "Model",
            "Classifier",
            "Train Accuracy",
            "Test Accuracy",
            "Test Precision",
            "Test Recall",
            "Test F1"
        ]
    ].to_string(index=False)
)

print("\nSaved:")
print(output_csv)


# ============================================================
# 5. TRAIN VS TEST ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(10, 6))

x = range(len(best_results))
width = 0.35

train_values = best_results["Train Accuracy"].values * 100
test_values = best_results["Test Accuracy"].values * 100

plt.bar(
    [i - width / 2 for i in x],
    train_values,
    width=width,
    label="Train Accuracy"
)

plt.bar(
    [i + width / 2 for i in x],
    test_values,
    width=width,
    label="Test Accuracy"
)


# Add percentage values above bars
for i, value in enumerate(train_values):
    plt.text(
        i - width / 2,
        value + 1,
        f"{value:.1f}%",
        ha="center",
        va="bottom"
    )

for i, value in enumerate(test_values):
    plt.text(
        i + width / 2,
        value + 1,
        f"{value:.1f}%",
        ha="center",
        va="bottom"
    )


plt.xticks(
    list(x),
    best_results["Model"]
)

plt.ylabel("Accuracy (%)")
plt.xlabel("CNN Architecture")
plt.title("Train vs. Test Accuracy of Best Classifier for Each CNN")

plt.ylim(0, 110)

plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()

train_test_graph = OUTPUT_DIR / "train_vs_test_accuracy.png"

plt.savefig(
    train_test_graph,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSaved:")
print(train_test_graph)


# ============================================================
# 6. BEST TEST ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(9, 6))

test_values = best_results["Test Accuracy"].values * 100

bars = plt.bar(
    best_results["Model"],
    test_values
)

# Add percentage values above bars
for bar, value in zip(bars, test_values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f"{value:.1f}%",
        ha="center",
        va="bottom"
    )


plt.ylabel("Test Accuracy (%)")
plt.xlabel("CNN Architecture")
plt.title("Best Test Accuracy Across CNN Architectures")

plt.ylim(0, 100)

plt.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()

test_accuracy_graph = OUTPUT_DIR / "best_test_accuracy_by_cnn.png"

plt.savefig(
    test_accuracy_graph,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSaved:")
print(test_accuracy_graph)


# ============================================================
# 7. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PROCESS COMPLETED")
print("=" * 70)

print(f"\nOutput folder:")
print(OUTPUT_DIR)

print("\nFiles created:")
print("1. best_classifier_per_cnn.csv")
print("2. train_vs_test_accuracy.png")
print("3. best_test_accuracy_by_cnn.png")