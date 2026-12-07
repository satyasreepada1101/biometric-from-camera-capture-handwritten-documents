
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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

import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# SETTINGS
# ==========================================

# AUGMENTATION TYPE: Brightness and Contrast (0.1)

PROJECT_ROOT = r"C:\Users\prave\Desktop\college projects\biometric-from-camera-capture-handwritten-documents"

CSV_PATH = os.path.join(
    PROJECT_ROOT,
    "patch_dataset",
    "metadata.csv"
)

BATCH_SIZE = 16

HERE = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(HERE, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    HERE,
    "alexnet_brightness_contrast_writer_classifier.pth"
)

MODEL_NAME = "AlexNet"
EXPERIMENT_NAME = "Brightness and Contrast (0.1)"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(CSV_PATH)

df = df[df["kept"] == 1].copy()

df["filepath"] = df["patch_path"].apply(
    lambda p: os.path.normpath(
        os.path.join(PROJECT_ROOT, p)
    )
)

df = df[
    df["filepath"].apply(os.path.isfile)
].copy()

# Use original test split only
test_df = df[df["split"] == "test"].copy()

if test_df.empty:
    raise ValueError("No test images found.")

print("Total saved patches:", len(df))
print("Test patches:", len(test_df))


# ==========================================
# LOAD CHECKPOINT
# ==========================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

writer_to_idx = checkpoint["writer_to_idx"]

idx_to_writer = {
    int(k): v
    for k, v in checkpoint["idx_to_writer"].items()
}

num_classes = checkpoint["num_classes"]

print("Number of classes:", num_classes)


# ==========================================
# TRANSFORM
# ==========================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )

])


# ==========================================
# DATASET
# ==========================================

class WriterDataset(Dataset):

    def __init__(self, frame):
        self.df = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):

        row = self.df.iloc[i]

        with Image.open(row["filepath"]) as im:
            image = im.convert("RGB")

        image = transform(image)

        label = torch.tensor(
            writer_to_idx[row["writer"]],
            dtype=torch.long
        )

        return image, label


# ==========================================
# DATALOADER
# ==========================================

test_dataset = WriterDataset(test_df)

loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# RECREATE ALEXNET
# ==========================================

model = models.alexnet(weights=None)

model.classifier[6] = nn.Linear(
    model.classifier[6].in_features,
    num_classes
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()


# ==========================================
# PAGE-LEVEL EVALUATION
# ==========================================

all_probabilities = []

with torch.no_grad():

    for images, labels in loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


all_probabilities = np.array(all_probabilities)

# Reset index to match DataLoader order
test_df = test_df.reset_index(drop=True)

page_predictions = []
page_labels = []

# Average patch probabilities for each page
for (writer, page), group_indices in test_df.groupby(
    ["writer", "page"],
    sort=False
).groups.items():

    page_probabilities = all_probabilities[
        list(group_indices)
    ]

    average_probabilities = np.mean(
        page_probabilities,
        axis=0
    )

    predicted_writer = np.argmax(
        average_probabilities
    )

    actual_writer = writer_to_idx[writer]

    page_predictions.append(predicted_writer)
    page_labels.append(actual_writer)


# ==========================================
# METRICS
# ==========================================

test_accuracy = accuracy_score(
    page_labels,
    page_predictions
)

precision_macro = precision_score(
    page_labels,
    page_predictions,
    average="macro",
    zero_division=0
)

recall_macro = recall_score(
    page_labels,
    page_predictions,
    average="macro",
    zero_division=0
)

f1_macro = f1_score(
    page_labels,
    page_predictions,
    average="macro",
    zero_division=0
)

precision_weighted = precision_score(
    page_labels,
    page_predictions,
    average="weighted",
    zero_division=0
)

recall_weighted = recall_score(
    page_labels,
    page_predictions,
    average="weighted",
    zero_division=0
)

f1_weighted = f1_score(
    page_labels,
    page_predictions,
    average="weighted",
    zero_division=0
)


# ==========================================
# PRINT RESULTS
# ==========================================

print("\n========== ALEXNET AUGMENTATION RESULTS ==========")

print("Experiment          :", EXPERIMENT_NAME)
print("Test pages          :", len(page_labels))

print(f"Accuracy            : {test_accuracy:.4f}")
print(f"Macro Precision     : {precision_macro:.4f}")
print(f"Macro Recall        : {recall_macro:.4f}")
print(f"Macro F1-score      : {f1_macro:.4f}")

print(f"Weighted Precision  : {precision_weighted:.4f}")
print(f"Weighted Recall     : {recall_weighted:.4f}")
print(f"Weighted F1-score   : {f1_weighted:.4f}")


# ==========================================
# SUMMARY METRICS CSV
# ==========================================

metrics = {

    "model": MODEL_NAME,

    "experiment": EXPERIMENT_NAME,

    "test_pages": len(page_labels),

    "accuracy": test_accuracy,

    "precision_macro": precision_macro,

    "recall_macro": recall_macro,

    "f1_macro": f1_macro,

    "precision_weighted": precision_weighted,

    "recall_weighted": recall_weighted,

    "f1_weighted": f1_weighted

}

print("\nSummary Metrics:")
print(pd.Series(metrics))

pd.DataFrame([metrics]).to_csv(
    os.path.join(OUTPUT_DIR, "metrics_summary.csv"),
    index=False
)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

names = [
    idx_to_writer[i]
    for i in range(num_classes)
]

report = classification_report(
    page_labels,
    page_predictions,
    labels=list(range(num_classes)),
    target_names=names,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    os.path.join(OUTPUT_DIR, "classification_report.csv"),
    index_label="class_or_average"
)

with open(
    os.path.join(OUTPUT_DIR, "classification_report.txt"),
    "w",
    encoding="utf-8"
) as f:

    f.write(
        classification_report(
            page_labels,
            page_predictions,
            labels=list(range(num_classes)),
            target_names=names,
            zero_division=0
        )
    )


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    page_labels,
    page_predictions,
    labels=list(range(num_classes))
)

# Save confusion matrix as CSV
pd.DataFrame(
    cm,
    index=[f"Actual_{n}" for n in names],
    columns=[f"Predicted_{n}" for n in names]
).to_csv(
    os.path.join(OUTPUT_DIR, "confusion_matrix.csv")
)


# Plot confusion matrix
plt.figure(figsize=(16, 14))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=names,
    yticklabels=names
)

plt.xlabel("Predicted Writer")
plt.ylabel("Actual Writer")

plt.title(
    "AlexNet - Brightness and Contrast (0.1) - Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# ==========================================
# COMPLETE
# ==========================================

print("\n========== EVALUATION COMPLETE ==========")

print("Evaluation outputs saved to:", OUTPUT_DIR)
