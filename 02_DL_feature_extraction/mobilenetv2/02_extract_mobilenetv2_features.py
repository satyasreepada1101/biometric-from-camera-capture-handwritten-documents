# ============================================================
# MobileNetV2 Feature Extraction
# ============================================================
#
# Purpose:
#   Use PRETRAINED MobileNetV2 as a frozen feature extractor.
#
# No training.
# No optimizer.
# No loss.
# No backward().
#
# Input:
#   ../../patch_dataset/metadata.csv
#
# Output:
#   features/X_train_patches.npy
#   features/y_train_patches.npy
#   features/X_test_patches.npy
#   features/y_test_patches.npy
#   features/train_patch_metadata.csv
#   features/test_patch_metadata.csv
# ============================================================


from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image

import torch
from torchvision import models


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path("../../")

PATCH_DATASET_DIR = PROJECT_ROOT / "patch_dataset"

METADATA_PATH = PATCH_DATASET_DIR / "metadata.csv"

FEATURE_DIR = Path("features")

BATCH_SIZE = 32

EXPECTED_FEATURE_DIM = 1280


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# PRINT HEADER
# ============================================================

print("=" * 70)
print("MobileNetV2 - Feature Extraction")
print("=" * 70)

print(
    f"\nUsing device: {DEVICE}"
)


# ============================================================
# LOAD PRETRAINED MOBILENETV2
# ============================================================

print(
    "\nLoading pretrained MobileNetV2..."
)

weights = models.MobileNet_V2_Weights.DEFAULT

mobilenetv2 = models.mobilenet_v2(
    weights=weights
)

mobilenetv2 = mobilenetv2.to(DEVICE)

mobilenetv2.eval()


# ============================================================
# IMAGE TRANSFORMS
# ============================================================

transform = weights.transforms()


# ============================================================
# LOAD METADATA
# ============================================================

print(
    "\nLoading metadata..."
)

if not METADATA_PATH.exists():

    raise FileNotFoundError(
        f"Metadata file not found:\n"
        f"{METADATA_PATH}"
    )


metadata = pd.read_csv(
    METADATA_PATH
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "writer",
    "page",
    "split",
    "kept",
    "patch_path"
]

missing_columns = [
    column
    for column in required_columns
    if column not in metadata.columns
]

if missing_columns:

    raise ValueError(
        f"Missing metadata columns: "
        f"{missing_columns}"
    )


# ============================================================
# KEEP ONLY VALID PATCHES
# ============================================================

metadata = metadata[
    metadata["kept"] == 1
].copy()


# ============================================================
# CONSISTENT WRITER IDs
# ============================================================

writers = sorted(
    metadata["writer"].unique()
)

writer_to_id = {
    writer: index
    for index, writer in enumerate(writers)
}

metadata["writer_id"] = (
    metadata["writer"]
    .map(writer_to_id)
)


# ============================================================
# FEATURE EXTRACTION FUNCTION
# ============================================================

def extract_features(
    split_metadata
):

    features = []

    labels = []

    output_metadata = []


    paths = split_metadata[
        "patch_path"
    ].tolist()


    print(
        f"\nNumber of patches: "
        f"{len(paths)}"
    )


    for start in range(
        0,
        len(paths),
        BATCH_SIZE
    ):

        batch_metadata = split_metadata.iloc[
            start:start + BATCH_SIZE
        ]


        images = []


        # ----------------------------------------------------
        # LOAD IMAGES
        # ----------------------------------------------------

        for _, row in batch_metadata.iterrows():

            image_path = (
                PATCH_DATASET_DIR.parent /
                row["patch_path"]
            )

            if not image_path.exists():

                raise FileNotFoundError(
                    f"Patch not found:\n"
                    f"{image_path}"
                )


            image = Image.open(
                image_path
            ).convert("RGB")


            image = transform(
                image
            )


            images.append(
                image
            )


        # ----------------------------------------------------
        # STACK IMAGES
        # ----------------------------------------------------

        images = torch.stack(
            images
        ).to(DEVICE)


        # ----------------------------------------------------
        # EXTRACT FEATURES
        # ----------------------------------------------------

        with torch.no_grad():

            x = mobilenetv2.features(
                images
            )


            # Global average pooling
            x = torch.nn.functional.adaptive_avg_pool2d(
                x,
                (1, 1)
            )


            # Flatten
            x = torch.flatten(
                x,
                1
            )


        x = x.cpu().numpy()


        # ----------------------------------------------------
        # STORE
        # ----------------------------------------------------

        features.append(
            x
        )


        labels.extend(
            batch_metadata["writer_id"]
            .tolist()
        )


        for _, row in batch_metadata.iterrows():

            output_metadata.append({

                "writer_id":
                    int(row["writer_id"]),

                "writer":
                    row["writer"],

                "page":
                    row["page"],

                "split":
                    row["split"],

                "patch_path":
                    row["patch_path"]
            })


        processed = min(
            start + BATCH_SIZE,
            len(paths)
        )


        print(
            f"Processed "
            f"{processed}/{len(paths)} patches"
        )


    # ========================================================
    # COMBINE
    # ========================================================

    features = np.concatenate(
        features,
        axis=0
    )


    labels = np.array(
        labels,
        dtype=np.int64
    )


    output_metadata = pd.DataFrame(
        output_metadata
    )


    # ========================================================
    # CHECK FEATURE DIMENSION
    # ========================================================

    print(
        f"\nFeature shape: "
        f"{features.shape}"
    )


    if features.shape[1] != EXPECTED_FEATURE_DIM:

        raise ValueError(
            f"Expected "
            f"{EXPECTED_FEATURE_DIM}-D features, "
            f"got {features.shape[1]}"
        )


    return (
        features,
        labels,
        output_metadata
    )


# ============================================================
# CREATE TRAIN / TEST METADATA
# ============================================================

train_metadata = metadata[
    metadata["split"] == "train"
].copy()

test_metadata = metadata[
    metadata["split"] == "test"
].copy()


# ============================================================
# SORT FOR REPRODUCIBILITY
# ============================================================

train_metadata = train_metadata.reset_index(
    drop=True
)

test_metadata = test_metadata.reset_index(
    drop=True
)


# ============================================================
# EXTRACT TRAIN FEATURES
# ============================================================

print()
print("=" * 70)
print("EXTRACTING TRAIN FEATURES")
print("=" * 70)

(
    X_train,
    y_train,
    train_output_metadata
) = extract_features(
    train_metadata
)


# ============================================================
# EXTRACT TEST FEATURES
# ============================================================

print()
print("=" * 70)
print("EXTRACTING TEST FEATURES")
print("=" * 70)

(
    X_test,
    y_test,
    test_output_metadata
) = extract_features(
    test_metadata
)


# ============================================================
# SANITY CHECKS
# ============================================================

print()
print("=" * 70)
print("FEATURE EXTRACTION SUMMARY")
print("=" * 70)

print(
    f"\nTrain patch features: "
    f"{X_train.shape}"
)

print(
    f"Test patch features : "
    f"{X_test.shape}"
)


if X_train.shape[1] != 1280:

    raise ValueError(
        "Train feature dimension is not 1280."
    )


if X_test.shape[1] != 1280:

    raise ValueError(
        "Test feature dimension is not 1280."
    )


# ============================================================
# SAVE
# ============================================================

FEATURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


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


train_output_metadata.to_csv(
    FEATURE_DIR / "train_patch_metadata.csv",
    index=False
)

test_output_metadata.to_csv(
    FEATURE_DIR / "test_patch_metadata.csv",
    index=False
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print()
print("=" * 70)
print("MobileNetV2 FEATURE EXTRACTION COMPLETED")
print("=" * 70)

print(
    "\nMobileNetV2 was used ONLY for feature extraction."
)

print(
    "MobileNetV2 weights were NOT trained or modified."
)

print(
    f"\nFeatures saved to: {FEATURE_DIR}"
)