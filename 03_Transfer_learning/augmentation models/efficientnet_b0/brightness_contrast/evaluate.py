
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
# MODEL: EfficientNet-B0
# AUGMENTATION: Brightness and Contrast (0.1)
# ==========================================

PROJECT_ROOT = r"C:\Users\prave\Desktop\college projects\biometric-from-camera-capture-handwritten-documents"

CSV_PATH = os.path.join(
    PROJECT_ROOT,
    "patch_dataset",
    "metadata.csv"
)

BATCH_SIZE = 16

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(HERE, "output-efficient-brigtness")

MODEL_PATH = os.path.join(
    HERE,
    "efficientnet_b0_brightness_contrast_writer_classifier.pth"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv(CSV_PATH)

df = df[df["kept"] == 1].copy()

df["filepath"] = df["patch_path"].apply(
    lambda p: os.path.normpath(os.path.join(PROJECT_ROOT, p))
)

df = df[df["filepath"].apply(os.path.isfile)].copy()

test_df = df[df["split"] == "test"].copy()
test_df = test_df.reset_index(drop=True)

if test_df.empty:
    raise ValueError(
        "No test images found; check metadata.csv and PROJECT_ROOT."
    )

print("Total saved patches:", len(df))
print("Test patches:", len(test_df))


# ==========================================
# LOAD CHECKPOINT
# ==========================================

checkpoint = torch.load(MODEL_PATH, map_location=device)

writer_to_idx = checkpoint["writer_to_idx"]

idx_to_writer = {
    int(k): v for k, v in checkpoint["idx_to_writer"].items()
}

num_classes = checkpoint["num_classes"]


# ==========================================
# TRANSFORMS
# ==========================================

test_transform = transforms.Compose([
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

        label = writer_to_idx[row["writer"]]

        return (
            test_transform(image),
            torch.tensor(label, dtype=torch.long)
        )


# ==========================================
# DATALOADER
# ==========================================

test_loader = DataLoader(
    WriterDataset(test_df),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# LOAD EFFICIENTNET-B0 MODEL
# ==========================================

model = models.efficientnet_b0(weights=None)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    num_classes
)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)
model.eval()


# ==========================================
# PATCH-LEVEL PROBABILITY PREDICTION
# ==========================================

all_probabilities = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

        all_labels.extend(labels.numpy())


all_probabilities = np.array(all_probabilities)
all_labels = np.array(all_labels)


# ==========================================
# PAGE-LEVEL AGGREGATION
# ==========================================

page_df = test_df[["writer", "page"]].copy()

page_df["true_label"] = all_labels
page_df["row_index"] = np.arange(len(page_df))

page_predictions = []
page_labels = []

for (writer, page), group in page_df.groupby(
    ["writer", "page"],
    sort=False
):

    indices = group["row_index"].values

    # Average patch probabilities belonging to this page
    avg_probabilities = all_probabilities[indices].mean(axis=0)

    # Predicted writer for the page
    predicted_label = np.argmax(avg_probabilities)

    # Actual writer
    true_label = group["true_label"].iloc[0]

    page_predictions.append(predicted_label)
    page_labels.append(true_label)


page_predictions = np.array(page_predictions)
page_labels = np.array(page_labels)

print("\nTotal test pages:", len(page_labels))


# ==========================================
# PAGE-LEVEL EVALUATION METRICS
# ==========================================

metrics = {

    "model": "EfficientNet-B0",

    "experiment": "Brightness and Contrast (0.1)",

    "test_pages": len(page_labels),

    "accuracy": accuracy_score(
        page_labels,
        page_predictions
    ),

    "precision_macro": precision_score(
        page_labels,
        page_predictions,
        average="macro",
        zero_division=0
    ),

    "recall_macro": recall_score(
        page_labels,
        page_predictions,
        average="macro",
        zero_division=0
    ),

    "f1_macro": f1_score(
        page_labels,
        page_predictions,
        average="macro",
        zero_division=0
    ),

    "precision_weighted": precision_score(
        page_labels,
        page_predictions,
        average="weighted",
        zero_division=0
    ),

    "recall_weighted": recall_score(
        page_labels,
        page_predictions,
        average="weighted",
        zero_division=0
    ),

    "f1_weighted": f1_score(
        page_labels,
        page_predictions,
        average="weighted",
        zero_division=0
    )
}


print("\nPAGE-LEVEL EVALUATION RESULTS")
print(pd.Series(metrics))


# ==========================================
# SAVE METRICS SUMMARY
# ==========================================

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
        "Model: EfficientNet-B0\n"
        "Augmentation: Brightness and Contrast (0.1)\n"
        "Evaluation: Page-Level\n\n"
    )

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

pd.DataFrame(
    cm,
    index=[f"Actual_{n}" for n in names],
    columns=[f"Predicted_{n}" for n in names]
).to_csv(
    os.path.join(OUTPUT_DIR, "confusion_matrix.csv")
)


# ==========================================
# CONFUSION MATRIX PLOT
# ==========================================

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
    "EfficientNet-B0 - Brightness and Contrast (0.1) - Page-Level Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nEvaluation outputs saved to:", OUTPUT_DIR)
