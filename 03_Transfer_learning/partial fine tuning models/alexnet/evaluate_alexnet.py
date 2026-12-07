
import os
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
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


# ==========================================
# SETTINGS
# ==========================================

PROJECT_ROOT = r"C:\Users\prave\Desktop\college projects\biometric-from-camera-capture-handwritten-documents"

CSV_PATH = os.path.join(
    PROJECT_ROOT, "patch_dataset", "metadata.csv"
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    SCRIPT_DIR, "alexnet_partial_finetuned.pth"
)

OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 16
MODEL_NAME = "AlexNet Partial Fine-Tuning"

SUMMARY_CSV = os.path.join(
    OUTPUT_DIR,
    "transfer_learning_metrics_summary.csv"
)

CLASS_REPORT_CSV = os.path.join(
    OUTPUT_DIR,
    "alexnet_partial_finetuning_classification_report.csv"
)

CONFUSION_MATRIX_PNG = os.path.join(
    OUTPUT_DIR,
    "alexnet_partial_finetuning_confusion_matrix.png"
)


# ==========================================
# DEVICE
# ==========================================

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

# Use only original test pages
test_df = df[df["split"] == "test"].copy()

if test_df.empty:
    raise ValueError(
        "No test images found. Check metadata.csv paths."
    )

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

NUM_CLASSES = checkpoint["num_classes"]

print("Number of classes:", NUM_CLASSES)


# ==========================================
# TRANSFORM
# ==========================================

test_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ==========================================
# DATASET
# ==========================================

class WriterDataset(Dataset):

    def __init__(self, dataframe, transform=None):

        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image = Image.open(
            row["filepath"]
        ).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = writer_to_idx[row["writer"]]

        return image, torch.tensor(
            label,
            dtype=torch.long
        )


# ==========================================
# DATALOADER
# ==========================================

test_dataset = WriterDataset(
    test_df,
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# LOAD ALEXNET
# ==========================================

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



# ==========================================
# PAGE-LEVEL EVALUATION
# ==========================================

all_probabilities = []

model.eval()

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


# ==========================================
# AVERAGE PATCH PROBABILITIES PER PAGE
# ==========================================

all_probabilities = np.array(all_probabilities)

test_df = test_df.reset_index(drop=True)

page_predictions = []
page_labels = []

for (writer, page), group_indices in test_df.groupby(
    ["writer", "page"], sort=False
).groups.items():

    # Get probabilities for all patches belonging to this page
    page_probabilities = all_probabilities[
        list(group_indices)
    ]

    # Average patch probabilities
    average_probabilities = np.mean(
        page_probabilities,
        axis=0
    )

    # Predict writer for the complete page
    predicted_writer = np.argmax(average_probabilities)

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

test_pages = len(page_labels)


print("\n========== ALEXNET PARTIAL FINE-TUNING PAGE-LEVEL RESULTS ==========")

print(f"Test Pages         : {test_pages}")
print(f"Accuracy           : {test_accuracy:.4f}")
print(f"Macro Precision    : {precision_macro:.4f}")
print(f"Macro Recall       : {recall_macro:.4f}")
print(f"Macro F1-score     : {f1_macro:.4f}")
print(f"Weighted Precision : {precision_weighted:.4f}")
print(f"Weighted Recall    : {recall_weighted:.4f}")
print(f"Weighted F1-score  : {f1_weighted:.4f}")


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

target_names = [
    idx_to_writer[i]
    for i in range(NUM_CLASSES)
]

report = classification_report(
    page_labels,
    page_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=target_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.index.name = "class_or_average"

report_df.to_csv(CLASS_REPORT_CSV)


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    page_labels,
    page_predictions,
    labels=list(range(NUM_CLASSES))
)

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
    "AlexNet Partial Fine-Tuning Page-Level Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    CONFUSION_MATRIX_PNG,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# ==========================================
# SUMMARY METRICS CSV
# ==========================================

summary = pd.DataFrame([{

    "model": MODEL_NAME,

    "test_pages": test_pages,

    "accuracy": test_accuracy,

    "precision_macro": precision_macro,

    "recall_macro": recall_macro,

    "f1_macro": f1_macro,

    "precision_weighted": precision_weighted,

    "recall_weighted": recall_weighted,

    "f1_weighted": f1_weighted

}])


# Replace only the current model's previous result
if os.path.exists(SUMMARY_CSV):

    previous = pd.read_csv(SUMMARY_CSV)

    previous = previous[
        previous["model"] != MODEL_NAME
    ]

    summary = pd.concat(
        [previous, summary],
        ignore_index=True
    )


summary.to_csv(
    SUMMARY_CSV,
    index=False
)


# ==========================================
# COMPLETE
# ==========================================

print("\n========== EVALUATION COMPLETE ==========")

print("Summary metrics:", SUMMARY_CSV)

print("Classification report:", CLASS_REPORT_CSV)

print("Confusion matrix:", CONFUSION_MATRIX_PNG)
