import os
import pandas as pd
import torch
import torch.nn as nn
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
import matplotlib.pyplot as plt
import seaborn as sns


# SETTINGS
PROJECT_ROOT = r"C:\Users\prave\Desktop\college projects\biometric-from-camera-capture-handwritten-documents"

CSV_PATH = os.path.join(
    PROJECT_ROOT, "patch_dataset", "metadata.csv"
)

# Keep this consistent with where train_resnet50.py saves its checkpoint
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "resnet50_writer_classifier.pth"
)

BATCH_SIZE = 16
MODEL_NAME = "ResNet50"

# Save results in Transfer_learning/output
TRANSFER_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
OUTPUT_DIR = os.path.join(TRANSFER_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SUMMARY_CSV = os.path.join(
    OUTPUT_DIR, "transfer_learning_metrics_summary.csv"
)
CLASS_REPORT_CSV = os.path.join(
    OUTPUT_DIR, "resnet50_classification_report.csv"
)
CONFUSION_MATRIX_PNG = os.path.join(
    OUTPUT_DIR, "resnet50_confusion_matrix.png"
)




# DEVICE


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)




# LOAD CSV
df = pd.read_csv(CSV_PATH)

# Keep only patches that were actually saved
df = df[df["kept"] == 1].copy()

# Metadata uses patch_path; the Dataset expects filepath
df["filepath"] = df["patch_path"].apply(
    lambda p: os.path.normpath(
        os.path.join(PROJECT_ROOT, p)
    )
)

# Keep only image files that exist
df = df[df["filepath"].apply(os.path.isfile)].copy()

# Use only the original test set
test_df = df[df["split"] == "test"].copy()

if test_df.empty:
    raise ValueError("No test images found. Check the metadata paths.")

print("Total saved patches:", len(df))
print("Test patches:", len(test_df))




# LOAD MODEL CHECKPOINT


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



# TRANSFORM


test_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])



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

        return (
            image,
            torch.tensor(
                label,
                dtype=torch.long
            )
        )



# DATALOADER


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




# RECREATE RESNET50 MODEL

model = models.resnet50(
    weights=None
)

# Replace final classification layer

num_features = model.fc.in_features

model.fc = nn.Linear(
    num_features,
    NUM_CLASSES
)

# Load trained weights

model.load_state_dict(
    checkpoint["model_state_dict"]
)

# Move model to device

model = model.to(device)

# Evaluation mode

model.eval()




# ==========================================
# TEST - COLLECT PATCH PROBABILITIES
# ==========================================

all_probabilities = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


# ==========================================
# PAGE-LEVEL EVALUATION
# ==========================================

print("\n========== PAGE-LEVEL EVALUATION ==========")

page_eval_df = test_df.reset_index(drop=True).copy()

probability_array = np.asarray(all_probabilities)

page_predictions = []
page_labels = []

for (writer, page), group in page_eval_df.groupby(
    ["writer", "page"], sort=False
):

    patch_indices = group.index.to_numpy()

    # Average probabilities of all patches in the page
    mean_probabilities = probability_array[
        patch_indices
    ].mean(axis=0)

    predicted_writer = np.argmax(mean_probabilities)
    actual_writer = writer_to_idx[writer]

    page_predictions.append(predicted_writer)
    page_labels.append(actual_writer)


# ==========================================
# PAGE-LEVEL METRICS
# ==========================================

page_accuracy = accuracy_score(
    page_labels, page_predictions
)

page_precision_macro = precision_score(
    page_labels, page_predictions,
    labels=list(range(NUM_CLASSES)),
    average="macro", zero_division=0
)

page_recall_macro = recall_score(
    page_labels, page_predictions,
    labels=list(range(NUM_CLASSES)),
    average="macro", zero_division=0
)

page_f1_macro = f1_score(
    page_labels, page_predictions,
    labels=list(range(NUM_CLASSES)),
    average="macro", zero_division=0
)

page_precision_weighted = precision_score(
    page_labels, page_predictions,
    labels=list(range(NUM_CLASSES)),
    average="weighted", zero_division=0
)

page_recall_weighted = recall_score(
    page_labels, page_predictions,
    labels=list(range(NUM_CLASSES)),
    average="weighted", zero_division=0
)

page_f1_weighted = f1_score(
    page_labels, page_predictions,
    labels=list(range(NUM_CLASSES)),
    average="weighted", zero_division=0
)


print("\n========== PAGE-LEVEL RESULTS ==========")

print("Model:", MODEL_NAME)
print("Total test pages:", len(page_labels))
print(f"Accuracy           : {page_accuracy:.4f}")
print(f"Macro Precision    : {page_precision_macro:.4f}")
print(f"Macro Recall       : {page_recall_macro:.4f}")
print(f"Macro F1-score     : {page_f1_macro:.4f}")
print(f"Weighted Precision : {page_precision_weighted:.4f}")
print(f"Weighted Recall    : {page_recall_weighted:.4f}")
print(f"Weighted F1-score  : {page_f1_weighted:.4f}")


# ==========================================
# PAGE-LEVEL CLASSIFICATION REPORT
# ==========================================

# Keep original ResNet50 filename
CLASS_REPORT_CSV = os.path.join(
    OUTPUT_DIR, "resnet50_classification_report.csv"
)

target_names = [
    idx_to_writer[i] for i in range(NUM_CLASSES)
]

page_report = classification_report(
    page_labels,
    page_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=target_names,
    output_dict=True,
    zero_division=0
)

page_report_df = pd.DataFrame(page_report).transpose()
page_report_df.index.name = "class_or_average"

page_report_df.to_csv(CLASS_REPORT_CSV)


# ==========================================
# PAGE-LEVEL CONFUSION MATRIX
# ==========================================

# Keep original ResNet50 filename
CONFUSION_MATRIX_PNG = os.path.join(
    OUTPUT_DIR, "resnet50_confusion_matrix.png"
)

page_cm = confusion_matrix(
    page_labels,
    page_predictions,
    labels=list(range(NUM_CLASSES))
)

plt.figure(figsize=(16, 14))

sns.heatmap(
    page_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=target_names,
    yticklabels=target_names
)

plt.xlabel("Predicted Writer")
plt.ylabel("Actual Writer")
plt.title(f"{MODEL_NAME} Page-Level Confusion Matrix")

plt.tight_layout()

plt.savefig(
    CONFUSION_MATRIX_PNG,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# ==========================================
# PAGE-LEVEL SUMMARY CSV
# ==========================================

# Keep original shared summary filename
SUMMARY_CSV = os.path.join(
    OUTPUT_DIR, "transfer_learning_metrics_summary.csv"
)

page_summary = pd.DataFrame([{
    "model": MODEL_NAME,
    "test_pages": len(page_labels),
    "accuracy": page_accuracy,
    "precision_macro": page_precision_macro,
    "recall_macro": page_recall_macro,
    "f1_macro": page_f1_macro,
    "precision_weighted": page_precision_weighted,
    "recall_weighted": page_recall_weighted,
    "f1_weighted": page_f1_weighted
}])


# Update ResNet50 row while preserving other models
if os.path.exists(SUMMARY_CSV):

    previous = pd.read_csv(SUMMARY_CSV)

    previous = previous[
        previous["model"] != MODEL_NAME
    ]

    page_summary = pd.concat(
        [previous, page_summary],
        ignore_index=True
    )

page_summary.to_csv(
    SUMMARY_CSV,
    index=False
)


print("\nPage-level results saved successfully:")
print("Classification report:", CLASS_REPORT_CSV)
print("Confusion matrix:", CONFUSION_MATRIX_PNG)
print("Summary:", SUMMARY_CSV)
