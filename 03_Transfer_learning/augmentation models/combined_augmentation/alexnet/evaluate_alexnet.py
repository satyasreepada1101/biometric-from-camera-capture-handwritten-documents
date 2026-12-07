
# ============================================================
# ALEXNET - COMBINED AUGMENTATION EVALUATION
# Evaluation on original, unaugmented test images
# PAGE-LEVEL EVALUATION
# ============================================================

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ============================================================
# SETTINGS
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "..",
        "..",
        ".."
    )
)

CSV_PATH = os.path.join(
    PROJECT_ROOT, "patch_dataset", "metadata.csv"
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    HERE, "alexnet_combined_augmented.pth"
)

BATCH_SIZE = 16
MODEL_NAME = "AlexNet - Combined Augmentation"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# ============================================================
# CHECK MODEL
# ============================================================

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Model checkpoint not found: {MODEL_PATH}\n"
        "Run train.py first."
    )

# ============================================================
# LOAD METADATA
# ============================================================

df = pd.read_csv(CSV_PATH)

df = df[df["kept"] == 1].copy()

df["filepath"] = df["patch_path"].apply(
    lambda p: os.path.normpath(
        os.path.join(PROJECT_ROOT, p)
    )
)

df = df[df["filepath"].apply(os.path.isfile)].copy()

test_df = df[df["split"] == "test"].copy()
test_df = test_df.reset_index(drop=True)

if test_df.empty:
    raise ValueError("No test images found in metadata.csv.")

print("Total saved patches:", len(df))
print("Test patches:", len(test_df))

# ============================================================
# LOAD CHECKPOINT
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

writer_to_idx = checkpoint["writer_to_idx"]

idx_to_writer = {
    int(k): v
    for k, v in checkpoint["idx_to_writer"].items()
}

NUM_CLASSES = checkpoint["num_classes"]

print("Number of writers:", NUM_CLASSES)
print("Best training epoch:", checkpoint["best_epoch"])
print(
    "Best validation accuracy:",
    checkpoint["best_val_accuracy"]
)

# ============================================================
# TEST TRANSFORM
# ============================================================

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ============================================================
# DATASET
# ============================================================

class WriterDataset(Dataset):

    def __init__(self, dataframe, transform):

        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        with Image.open(row["filepath"]) as img:
            image = img.convert("RGB")

        image = self.transform(image)

        label = writer_to_idx[row["writer"]]

        return (
            image,
            torch.tensor(label, dtype=torch.long)
        )


# ============================================================
# DATALOADER
# ============================================================

test_dataset = WriterDataset(
    test_df,
    test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ============================================================
# LOAD ALEXNET
# ============================================================

model = models.alexnet(weights=None)

num_features = model.classifier[6].in_features

model.classifier[6] = nn.Linear(
    num_features,
    NUM_CLASSES
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()

# ============================================================
# PAGE-LEVEL TESTING
# ============================================================

all_probabilities = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

all_probabilities = np.array(all_probabilities)

if len(all_probabilities) != len(test_df):
    raise ValueError(
        "Prediction count does not match test dataframe."
    )

# ============================================================
# AVERAGE PATCH PROBABILITIES PER PAGE
# ============================================================

page_predictions = []
page_labels = []

for (writer, page), group in test_df.groupby(
    ["writer", "page"], sort=False
):

    patch_indices = group.index.to_numpy()

    page_probabilities = all_probabilities[
        patch_indices
    ].mean(axis=0)

    predicted_writer = np.argmax(page_probabilities)

    actual_writer = writer_to_idx[writer]

    page_predictions.append(predicted_writer)
    page_labels.append(actual_writer)

all_predictions = np.array(page_predictions)
all_labels = np.array(page_labels)

total = len(all_labels)

# ============================================================
# CALCULATE PAGE-LEVEL METRICS
# ============================================================

test_accuracy = accuracy_score(
    all_labels, all_predictions
)

precision_macro = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

recall_macro = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

f1_macro = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

precision_weighted = precision_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

recall_weighted = recall_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

f1_weighted = f1_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

# ============================================================
# PRINT RESULTS
# ============================================================

print("\n========== ALEXNET PAGE-LEVEL TEST RESULTS ==========")

print("Test pages         :", total)
print(f"Accuracy           : {test_accuracy:.4f}")

print(f"Macro Precision    : {precision_macro:.4f}")
print(f"Macro Recall       : {recall_macro:.4f}")
print(f"Macro F1-score     : {f1_macro:.4f}")

print(f"Weighted Precision : {precision_weighted:.4f}")
print(f"Weighted Recall    : {recall_weighted:.4f}")
print(f"Weighted F1-score  : {f1_weighted:.4f}")

# ============================================================
# CLASSIFICATION REPORT
# ============================================================

target_names = [
    idx_to_writer[i]
    for i in range(NUM_CLASSES)
]

report_text = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=target_names,
    zero_division=0
)

report_dict = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=target_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report_dict).transpose()

report_df.index.name = "class_or_average"

report_csv_path = os.path.join(
    OUTPUT_DIR,
    "alexnet_combined_classification_report.csv"
)

report_df.to_csv(report_csv_path)

report_txt_path = os.path.join(
    OUTPUT_DIR,
    "alexnet_combined_classification_report.txt"
)

with open(report_txt_path, "w", encoding="utf-8") as f:
    f.write(f"Model: {MODEL_NAME}\n")
    f.write("Evaluation Level: Page-level\n\n")
    f.write(report_text)

print("\nClassification report saved.")

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES))
)

cm_df = pd.DataFrame(
    cm,
    index=[f"Actual_{name}" for name in target_names],
    columns=[f"Predicted_{name}" for name in target_names]
)

cm_csv_path = os.path.join(
    OUTPUT_DIR,
    "alexnet_combined_confusion_matrix.csv"
)

cm_df.to_csv(cm_csv_path)

# ============================================================
# CONFUSION MATRIX GRAPH
# ============================================================

plt.figure(figsize=(16, 14))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=target_names,
    yticklabels=target_names
)

plt.xlabel("Predicted Writer")
plt.ylabel("Actual Writer")

plt.title(
    "AlexNet - Combined Augmentation - Page-Level Confusion Matrix"
)

plt.tight_layout()

cm_png_path = os.path.join(
    OUTPUT_DIR,
    "alexnet_combined_confusion_matrix.png"
)

plt.savefig(
    cm_png_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# SUMMARY METRICS CSV
# ============================================================

summary = pd.DataFrame([{
    "model": MODEL_NAME,
    "experiment": "Combined_Augmentation",
    "test_pages": total,
    "accuracy": test_accuracy,
    "precision_macro": precision_macro,
    "recall_macro": recall_macro,
    "f1_macro": f1_macro,
    "precision_weighted": precision_weighted,
    "recall_weighted": recall_weighted,
    "f1_weighted": f1_weighted
}])

summary_path = os.path.join(
    OUTPUT_DIR,
    "alexnet_combined_metrics_summary.csv"
)

summary.to_csv(summary_path, index=False)

# ============================================================
# COMPLETION
# ============================================================

print("\n========== EVALUATION COMPLETE ==========")

print("Metrics summary:", summary_path)
print("Classification report:", report_csv_path)
print("Confusion matrix CSV:", cm_csv_path)
print("Confusion matrix graph:", cm_png_path)
print("Evaluation level: Page-level")
