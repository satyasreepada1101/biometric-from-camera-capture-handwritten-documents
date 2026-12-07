# ============================================================
# AlexNet Feature Extraction
# ============================================================
#
# Purpose:
#   Extract deep features from a pretrained AlexNet without
#   training/fine-tuning the CNN.
#
# Dataset:
#   200 pages
#   40 writers
#   160 train pages
#   40 test pages
#
# Output:
#   features/
#       X_train_patches.npy
#       y_train_patches.npy
#       X_test_patches.npy
#       y_test_patches.npy
#       train_patch_metadata.csv
#       test_patch_metadata.csv
#
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import models


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path("../../")

PATCH_DATASET_DIR = PROJECT_ROOT / "patch_dataset"
METADATA_PATH = PATCH_DATASET_DIR / "metadata.csv"

FEATURE_DIR = Path("features")
FEATURE_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32
NUM_WORKERS = 0

EXPECTED_FEATURE_DIM = 4096


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 70)
print("AlexNet Feature Extraction")
print("=" * 70)

print(f"Device: {DEVICE}")
print(f"Metadata: {METADATA_PATH}")


# ============================================================
# LOAD METADATA
# ============================================================

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"Metadata file not found:\n{METADATA_PATH}"
    )

metadata = pd.read_csv(METADATA_PATH)

required_columns = [
    "writer",
    "page",
    "split",
    "kept",
    "patch_path"
]

missing_columns = [
    col for col in required_columns
    if col not in metadata.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns in metadata.csv: "
        f"{missing_columns}"
    )


# ============================================================
# KEEP ONLY VALID PATCHES
# ============================================================

metadata = metadata[metadata["kept"] == 1].copy()

metadata = metadata.reset_index(drop=True)

print(f"Total retained patches: {len(metadata)}")


# ============================================================
# WRITER → INTEGER ID
# ============================================================

writers = sorted(metadata["writer"].unique())

writer_to_id = {
    writer: idx
    for idx, writer in enumerate(writers)
}

metadata["writer_id"] = metadata["writer"].map(writer_to_id)

print(f"Number of writers: {len(writers)}")


# ============================================================
# CHECK TRAIN / TEST SPLIT
# ============================================================

train_metadata = metadata[
    metadata["split"].astype(str).str.lower() == "train"
].copy()

test_metadata = metadata[
    metadata["split"].astype(str).str.lower() == "test"
].copy()

print()
print("Patch split:")
print(f"Train patches: {len(train_metadata)}")
print(f"Test patches : {len(test_metadata)}")

print()
print("Page split:")
print(
    f"Train pages: "
    f"{train_metadata['page'].nunique()}"
)

print(
    f"Test pages : "
    f"{test_metadata['page'].nunique()}"
)


# ============================================================
# DATASET CLASS
# ============================================================

class PatchDataset(Dataset):

    def __init__(self, dataframe, transform):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        patch_path = Path(row["patch_path"])

        # Handle paths stored relative to project root
        if not patch_path.is_absolute():
            patch_path = PROJECT_ROOT / patch_path

        if not patch_path.exists():
            raise FileNotFoundError(
                f"Patch not found:\n{patch_path}"
            )

        image = Image.open(patch_path).convert("RGB")

        image = self.transform(image)

        label = int(row["writer_id"])

        return image, label


# ============================================================
# LOAD PRETRAINED ALEXNET
# ============================================================

print()
print("Loading pretrained AlexNet...")

weights = models.AlexNet_Weights.DEFAULT

alexnet = models.alexnet(weights=weights)

alexnet = alexnet.to(DEVICE)

alexnet.eval()

transform = weights.transforms()

print("AlexNet loaded.")
print("CNN weights are frozen.")
print()


# ============================================================
# DATA LOADERS
# ============================================================

train_dataset = PatchDataset(
    train_metadata,
    transform
)

test_dataset = PatchDataset(
    test_metadata,
    transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)


# ============================================================
# FEATURE EXTRACTION FUNCTION
# ============================================================

def extract_features(model, loader):

    all_features = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            # AlexNet convolutional features
            x = model.features(images)

            # Adaptive average pooling
            x = model.avgpool(x)

            # Flatten
            x = torch.flatten(x, 1)

            # Fully connected representation
            # Remove final 1000-class classification layer
            x = model.classifier[:-1](x)

            all_features.append(
                x.cpu().numpy()
            )

            all_labels.append(
                labels.numpy()
            )

    features = np.concatenate(
        all_features,
        axis=0
    )

    labels = np.concatenate(
        all_labels,
        axis=0
    )

    return features, labels


# ============================================================
# EXTRACT TRAIN FEATURES
# ============================================================

print("=" * 70)
print("Extracting TRAIN features...")
print("=" * 70)

X_train, y_train = extract_features(
    alexnet,
    train_loader
)

print(f"Train feature shape: {X_train.shape}")


# ============================================================
# EXTRACT TEST FEATURES
# ============================================================

print()
print("=" * 70)
print("Extracting TEST features...")
print("=" * 70)

X_test, y_test = extract_features(
    alexnet,
    test_loader
)

print(f"Test feature shape: {X_test.shape}")


# ============================================================
# FEATURE DIMENSION CHECK
# ============================================================

if X_train.shape[1] != EXPECTED_FEATURE_DIM:
    raise ValueError(
        f"Unexpected feature dimension. "
        f"Expected {EXPECTED_FEATURE_DIM}, "
        f"got {X_train.shape[1]}"
    )

if X_test.shape[1] != EXPECTED_FEATURE_DIM:
    raise ValueError(
        f"Unexpected test feature dimension. "
        f"Expected {EXPECTED_FEATURE_DIM}, "
        f"got {X_test.shape[1]}"
    )


# ============================================================
# SAVE FEATURES
# ============================================================

np.save(
    FEATURE_DIR / "X_train_patches.npy",
    X_train
)

np.save(
    FEATURE_DIR / "y_train_patches.npy",
    y_train
)

np.save(
    FEATURE_DIR / "X_test_patches.npy",
    X_test
)

np.save(
    FEATURE_DIR / "y_test_patches.npy",
    y_test
)


# ============================================================
# SAVE PATCH METADATA
# ============================================================

train_metadata_output = train_metadata[
    [
        "writer_id",
        "writer",
        "page",
        "split",
        "patch_path"
    ]
].reset_index(drop=True)

test_metadata_output = test_metadata[
    [
        "writer_id",
        "writer",
        "page",
        "split",
        "patch_path"
    ]
].reset_index(drop=True)


train_metadata_output.to_csv(
    FEATURE_DIR / "train_patch_metadata.csv",
    index=False
)

test_metadata_output.to_csv(
    FEATURE_DIR / "test_patch_metadata.csv",
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("FEATURE EXTRACTION COMPLETE")
print("=" * 70)

print(f"Train patches : {len(X_train)}")
print(f"Test patches  : {len(X_test)}")

print(f"Train features: {X_train.shape}")
print(f"Test features : {X_test.shape}")

print(
    f"Train pages   : "
    f"{train_metadata_output['page'].nunique()}"
)

print(
    f"Test pages    : "
    f"{test_metadata_output['page'].nunique()}"
)

print()
print("Saved files:")

print(
    FEATURE_DIR / "X_train_patches.npy"
)

print(
    FEATURE_DIR / "y_train_patches.npy"
)

print(
    FEATURE_DIR / "X_test_patches.npy"
)

print(
    FEATURE_DIR / "y_test_patches.npy"
)

print(
    FEATURE_DIR / "train_patch_metadata.csv"
)

print(
    FEATURE_DIR / "test_patch_metadata.csv"
)

print("=" * 70)