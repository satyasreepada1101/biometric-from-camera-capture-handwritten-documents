# 02_extract_resnet50_features.py
#
# Purpose:
#   Use PRETRAINED ResNet50 as a feature extractor.
#
# ResNet50 is NOT trained.
# No optimizer.
# No loss.
# No backward().
# No modification of ResNet50 weights.
#
# Dataset:
#   patch_dataset/metadata.csv
#
# Output:
#   features/X_train_patches.npy
#   features/y_train_patches.npy
#   features/X_test_patches.npy
#   features/y_test_patches.npy
#   features/train_patch_metadata.csv
#   features/test_patch_metadata.csv


from pathlib import Path
import csv

import numpy as np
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

EXPECTED_FEATURE_DIM = 2048


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print("RESNET50 FEATURE EXTRACTION")
print("=" * 60)

print(f"\nUsing device: {DEVICE}")


# ============================================================
# LOAD PRETRAINED RESNET50
# ============================================================

print("\nLoading pretrained ResNet50...")

weights = models.ResNet50_Weights.DEFAULT

resnet50 = models.resnet50(
    weights=weights
)

resnet50 = resnet50.to(DEVICE)

resnet50.eval()


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

transform = weights.transforms()


# ============================================================
# LOAD METADATA
# ============================================================

def load_metadata():

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found:\n{METADATA_PATH}"
        )

    import pandas as pd

    metadata = pd.read_csv(METADATA_PATH)

    required_columns = [
        "writer",
        "page",
        "split",
        "kept",
        "patch_path"
    ]

    missing = [
        col for col in required_columns
        if col not in metadata.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required metadata columns: {missing}"
        )

    # Keep only retained patches
    metadata = metadata[
        metadata["kept"] == 1
    ].copy()

    metadata.reset_index(drop=True, inplace=True)

    return metadata


# ============================================================
# CREATE CONSISTENT WRITER IDs
# ============================================================

def create_writer_mapping(metadata):

    writers = sorted(
        metadata["writer"].astype(str).unique()
    )

    writer_to_id = {
        writer: idx
        for idx, writer in enumerate(writers)
    }

    metadata["writer_id"] = (
        metadata["writer"]
        .astype(str)
        .map(writer_to_id)
    )

    return metadata, writer_to_id


# ============================================================
# EXTRACT FEATURES FOR ONE SPLIT
# ============================================================

def extract_features_for_split(
    metadata,
    split_name
):

    import pandas as pd

    split_metadata = metadata[
        metadata["split"].astype(str).str.lower()
        == split_name.lower()
    ].copy()

    split_metadata.reset_index(drop=True, inplace=True)

    print("\n")
    print("=" * 60)
    print(f"Processing {split_name.upper()}")
    print("=" * 60)

    print(
        f"\nNumber of patches: "
        f"{len(split_metadata)}"
    )

    if len(split_metadata) == 0:
        raise RuntimeError(
            f"No patches found for split: {split_name}"
        )

    all_features = []

    all_labels = []

    all_metadata = []


    # ========================================================
    # PROCESS BATCHES
    # ========================================================

    for start in range(
        0,
        len(split_metadata),
        BATCH_SIZE
    ):

        batch_metadata = split_metadata.iloc[
            start:start + BATCH_SIZE
        ]

        batch_images = []

        batch_samples = []


        # ----------------------------------------------------
        # LOAD IMAGES
        # ----------------------------------------------------

        for _, row in batch_metadata.iterrows():

            patch_path = Path(
                str(row["patch_path"])
            )

            # Handle paths stored using Windows separators
            patch_path = (
                PROJECT_ROOT /
                patch_path
            )

            if not patch_path.exists():

                # Alternative: use patch_dataset directory
                patch_path = (
                    PATCH_DATASET_DIR /
                    patch_path.name
                )

            if not patch_path.exists():
                raise FileNotFoundError(
                    f"Patch not found:\n{row['patch_path']}"
                )

            image = Image.open(
                patch_path
            ).convert("RGB")

            image = transform(image)

            batch_images.append(image)

            batch_samples.append(row)


        # ----------------------------------------------------
        # STACK BATCH
        # ----------------------------------------------------

        batch_tensor = torch.stack(
            batch_images
        )


        # ----------------------------------------------------
        # EXTRACT RESNET FEATURES
        # ----------------------------------------------------

        batch_tensor = batch_tensor.to(
            DEVICE
        )

        with torch.no_grad():

            x = resnet50.conv1(batch_tensor)
            x = resnet50.bn1(x)
            x = resnet50.relu(x)
            x = resnet50.maxpool(x)

            x = resnet50.layer1(x)
            x = resnet50.layer2(x)
            x = resnet50.layer3(x)
            x = resnet50.layer4(x)

            x = resnet50.avgpool(x)

            x = torch.flatten(x, 1)

        batch_features = (
            x.cpu().numpy()
        )


        # ----------------------------------------------------
        # CHECK FEATURE DIMENSION
        # ----------------------------------------------------

        if batch_features.shape[1] != EXPECTED_FEATURE_DIM:

            raise RuntimeError(
                f"Unexpected feature dimension: "
                f"{batch_features.shape[1]}. "
                f"Expected {EXPECTED_FEATURE_DIM}."
            )


        # ----------------------------------------------------
        # STORE FEATURES
        # ----------------------------------------------------

        all_features.append(
            batch_features
        )


        # ----------------------------------------------------
        # STORE LABELS + METADATA
        # ----------------------------------------------------

        for row in batch_samples:

            all_labels.append(
                int(row["writer_id"])
            )

            all_metadata.append(
                {
                    "writer_id":
                        int(row["writer_id"]),

                    "writer":
                        str(row["writer"]),

                    "page":
                        str(row["page"]),

                    "split":
                        str(row["split"]),

                    "patch_path":
                        str(row["patch_path"])
                }
            )


        # ----------------------------------------------------
        # PROGRESS
        # ----------------------------------------------------

        processed = min(
            start + BATCH_SIZE,
            len(split_metadata)
        )

        print(
            f"Processed "
            f"{processed}/{len(split_metadata)} patches"
        )


    # ========================================================
    # COMBINE FEATURES
    # ========================================================

    X = np.concatenate(
        all_features,
        axis=0
    )

    y = np.array(
        all_labels,
        dtype=np.int64
    )


    print(
        f"\nPatch feature shape: {X.shape}"
    )

    print(
        f"Number of labels: {len(y)}"
    )


    # ========================================================
    # SAVE
    # ========================================================

    FEATURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    np.save(
        FEATURE_DIR /
        f"X_{split_name}_patches.npy",
        X
    )

    np.save(
        FEATURE_DIR /
        f"y_{split_name}_patches.npy",
        y
    )


    metadata_path = (
        FEATURE_DIR /
        f"{split_name}_patch_metadata.csv"
    )


    fieldnames = [
        "writer_id",
        "writer",
        "page",
        "split",
        "patch_path"
    ]


    with open(
        metadata_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            all_metadata
        )


    print("\nSaved:")

    print(
        FEATURE_DIR /
        f"X_{split_name}_patches.npy"
    )

    print(
        FEATURE_DIR /
        f"y_{split_name}_patches.npy"
    )

    print(
        metadata_path
    )


    return X, y, all_metadata


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # CHECK DATASET
    # --------------------------------------------------------

    if not PATCH_DATASET_DIR.exists():

        raise FileNotFoundError(
            f"patch_dataset does not exist:\n"
            f"{PATCH_DATASET_DIR}"
        )


    if not METADATA_PATH.exists():

        raise FileNotFoundError(
            f"metadata.csv does not exist:\n"
            f"{METADATA_PATH}"
        )


    # --------------------------------------------------------
    # LOAD METADATA
    # --------------------------------------------------------

    print("\nLoading metadata...")

    metadata = load_metadata()

    print(
        f"Total retained patches: "
        f"{len(metadata)}"
    )


    # --------------------------------------------------------
    # CREATE GLOBAL WRITER MAPPING
    # --------------------------------------------------------

    metadata, writer_to_id = (
        create_writer_mapping(metadata)
    )

    print(
        f"Number of writers: "
        f"{len(writer_to_id)}"
    )


    # --------------------------------------------------------
    # TRAIN FEATURES
    # --------------------------------------------------------

    X_train_patches, y_train_patches, train_metadata = (
        extract_features_for_split(
            metadata,
            "train"
        )
    )


    # --------------------------------------------------------
    # TEST FEATURES
    # --------------------------------------------------------

    X_test_patches, y_test_patches, test_metadata = (
        extract_features_for_split(
            metadata,
            "test"
        )
    )


    # ========================================================
    # FINAL CHECKS
    # ========================================================

    print("\n")
    print("=" * 60)
    print("FEATURE EXTRACTION COMPLETE")
    print("=" * 60)


    print(
        "\nTrain patch features:",
        X_train_patches.shape
    )

    print(
        "Test patch features:",
        X_test_patches.shape
    )


    # --------------------------------------------------------
    # EXPECTED SHAPES
    # --------------------------------------------------------

    if X_train_patches.shape[1] != 2048:
        raise RuntimeError(
            "Train feature dimension is not 2048."
        )

    if X_test_patches.shape[1] != 2048:
        raise RuntimeError(
            "Test feature dimension is not 2048."
        )


    # --------------------------------------------------------
    # PAGE COUNTS
    # --------------------------------------------------------

    train_pages = set(
        (
            str(row["writer"]),
            str(row["page"])
        )
        for row in train_metadata
    )

    test_pages = set(
        (
            str(row["writer"]),
            str(row["page"])
        )
        for row in test_metadata
    )


    print(
        "\nUnique train pages:",
        len(train_pages)
    )

    print(
        "Unique test pages:",
        len(test_pages)
    )


    # --------------------------------------------------------
    # FINAL MESSAGE
    # --------------------------------------------------------

    print(
        "\nResNet50 was used ONLY for feature extraction."
    )

    print(
        "ResNet50 weights were NOT trained or modified."
    )

    print(
        "\nExpected:"
    )

    print(
        "  Train: 2324 patches × 2048 features"
    )

    print(
        "  Test :  572 patches × 2048 features"
    )

    print(
        "  Train pages: 160"
    )

    print(
        "  Test pages : 40"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()