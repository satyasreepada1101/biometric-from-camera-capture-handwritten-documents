# 02_extract_efficientnet_b0_features.py
#
# Purpose:
#   Use PRETRAINED EfficientNet-B0 as a feature extractor.
#
# IMPORTANT:
#   EfficientNet-B0 is NOT trained.
#   No optimizer.
#   No loss.
#   No backward().
#   No modification of EfficientNet-B0 weights.
#
# Input:
#   project_root/patch_dataset/metadata.csv
#   project_root/patch_dataset/train/...
#   project_root/patch_dataset/test/...
#
# Output:
#   features/X_train_patches.npy
#   features/y_train_patches.npy
#   features/X_test_patches.npy
#   features/y_test_patches.npy
#   features/train_patch_metadata.csv
#   features/test_patch_metadata.csv
#
# Feature size:
#   EfficientNet-B0 -> 1280 dimensions


from pathlib import Path
import csv

import numpy as np
import pandas as pd

from PIL import Image

import torch

from torchvision import models


# ============================================================
# CONFIGURATION
# ============================================================

# This script is inside:
# project_root/02_DL_feature_extraction/efficientnet/
#
# Therefore ../../ points to the project root.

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


print("=" * 60)
print("EFFICIENTNET-B0 FEATURE EXTRACTION")
print("=" * 60)

print(
    f"\nUsing device: {DEVICE}"
)


# ============================================================
# LOAD PRETRAINED EFFICIENTNET-B0
# ============================================================

print(
    "\nLoading pretrained EfficientNet-B0..."
)

weights = models.EfficientNet_B0_Weights.DEFAULT

efficientnet_b0 = models.efficientnet_b0(
    weights=weights
)

efficientnet_b0 = efficientnet_b0.to(DEVICE)

# IMPORTANT:
# We are only extracting features.
efficientnet_b0.eval()


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

# Use the preprocessing associated with the
# pretrained EfficientNet-B0 weights.

transform = weights.transforms()


# ============================================================
# LOAD DATASET METADATA
# ============================================================

def load_metadata():

    if not METADATA_PATH.exists():

        raise FileNotFoundError(
            f"\nMetadata file not found:\n"
            f"{METADATA_PATH}\n\n"
            f"Make sure patch_dataset/metadata.csv exists."
        )

    metadata = pd.read_csv(
        METADATA_PATH
    )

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
            "\nMissing required columns in metadata.csv:\n"
            f"{missing_columns}"
        )

    return metadata


# ============================================================
# PREPARE SPLIT
# ============================================================

def prepare_split(
    metadata,
    split_name
):

    split_metadata = metadata[
        (metadata["split"] == split_name)
        &
        (metadata["kept"] == 1)
    ].copy()

    split_metadata = split_metadata.reset_index(
        drop=True
    )

    if len(split_metadata) == 0:

        raise RuntimeError(
            f"\nNo retained patches found for "
            f"split='{split_name}'."
        )

    # --------------------------------------------------------
    # Create writer IDs
    #
    # The writer mapping is created from the complete
    # dataset so train/test use the same writer IDs.
    # --------------------------------------------------------

    return split_metadata


# ============================================================
# EXTRACT FEATURES FROM ONE BATCH
# ============================================================

def extract_batch_features(images):

    """
    Input:
        Tensor [batch, 3, 224, 224]

    Output:
        Tensor [batch, 1280]
    """

    images = images.to(DEVICE)

    with torch.no_grad():

        # EfficientNet convolutional feature extractor
        x = efficientnet_b0.features(images)

        # Adaptive average pooling
        x = efficientnet_b0.avgpool(x)

        # Flatten
        x = torch.flatten(
            x,
            start_dim=1
        )

    return x.cpu()


# ============================================================
# EXTRACT FEATURES FOR ONE SPLIT
# ============================================================

def extract_features_for_split(
    metadata,
    split_name,
    writer_to_id
):

    split_metadata = prepare_split(
        metadata,
        split_name
    )

    print("\n")
    print("=" * 60)
    print(
        f"PROCESSING {split_name.upper()}"
    )
    print("=" * 60)

    print(
        f"\nNumber of retained patches: "
        f"{len(split_metadata)}"
    )

    all_features = []

    all_labels = []

    all_metadata = []


    # ========================================================
    # PROCESS PATCHES IN BATCHES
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

        # ----------------------------------------------------
        # Load images
        # ----------------------------------------------------

        for _, row in batch_metadata.iterrows():

            patch_path = Path(
                row["patch_path"]
            )

            # Metadata paths are relative to project root.
            if not patch_path.is_absolute():

                patch_path = (
                    PROJECT_ROOT /
                    patch_path
                )

            if not patch_path.exists():

                raise FileNotFoundError(
                    f"\nPatch file not found:\n"
                    f"{patch_path}"
                )

            image = Image.open(
                patch_path
            ).convert("RGB")

            image = transform(
                image
            )

            batch_images.append(
                image
            )

        # ----------------------------------------------------
        # Stack images
        # ----------------------------------------------------

        batch_tensor = torch.stack(
            batch_images
        )

        # ----------------------------------------------------
        # Extract features
        # ----------------------------------------------------

        batch_features = (
            extract_batch_features(
                batch_tensor
            )
        )

        batch_features = (
            batch_features.numpy()
        )

        # ----------------------------------------------------
        # Store features and labels
        # ----------------------------------------------------

        all_features.append(
            batch_features
        )

        for _, row in batch_metadata.iterrows():

            writer = row["writer"]

            writer_id = writer_to_id[
                writer
            ]

            all_labels.append(
                writer_id
            )

            all_metadata.append(
                {
                    "writer_id":
                        writer_id,

                    "writer":
                        writer,

                    "page":
                        row["page"],

                    "split":
                        row["split"],

                    "patch_path":
                        row["patch_path"]
                }
            )

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        processed = min(
            start + BATCH_SIZE,
            len(split_metadata)
        )

        print(
            f"Processed "
            f"{processed}/"
            f"{len(split_metadata)} patches"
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

    metadata_df = pd.DataFrame(
        all_metadata
    )

    print(
        f"\nRaw patch feature shape: "
        f"{X.shape}"
    )

    print(
        f"Expected feature dimension: "
        f"{EXPECTED_FEATURE_DIM}"
    )


    # ========================================================
    # SANITY CHECKS
    # ========================================================

    if X.shape[0] != len(y):

        raise ValueError(
            "Feature count and label count do not match."
        )

    if X.shape[0] != len(metadata_df):

        raise ValueError(
            "Feature count and metadata count do not match."
        )

    if X.shape[1] != EXPECTED_FEATURE_DIM:

        raise ValueError(
            f"\nUnexpected feature dimension: "
            f"{X.shape[1]}\n"
            f"Expected: {EXPECTED_FEATURE_DIM}"
        )


    # ========================================================
    # SAVE FEATURES
    # ========================================================

    FEATURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    X_path = (
        FEATURE_DIR /
        f"X_{split_name}_patches.npy"
    )

    np.save(
        X_path,
        X
    )


    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    y_path = (
        FEATURE_DIR /
        f"y_{split_name}_patches.npy"
    )

    np.save(
        y_path,
        y
    )


    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata_path = (
        FEATURE_DIR /
        f"{split_name}_patch_metadata.csv"
    )

    metadata_df.to_csv(
        metadata_path,
        index=False
    )


    # ========================================================
    # PRINT SAVED FILES
    # ========================================================

    print("\nSaved:")

    print(
        X_path
    )

    print(
        y_path
    )

    print(
        metadata_path
    )


    return (
        X,
        y,
        metadata_df
    )


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Check dataset
    # --------------------------------------------------------

    if not PATCH_DATASET_DIR.exists():

        raise FileNotFoundError(
            "\npatch_dataset does not exist.\n"
            f"Expected location:\n"
            f"{PATCH_DATASET_DIR}"
        )


    # --------------------------------------------------------
    # Load metadata
    # --------------------------------------------------------

    print(
        "\nLoading dataset metadata..."
    )

    metadata = load_metadata()


    # --------------------------------------------------------
    # Keep only retained patches
    # --------------------------------------------------------

    metadata = metadata[
        metadata["kept"] == 1
    ].copy()


    print(
        f"Total retained patches: "
        f"{len(metadata)}"
    )


    # --------------------------------------------------------
    # Create one consistent writer mapping
    # --------------------------------------------------------

    writers = sorted(
        metadata["writer"].unique()
    )

    writer_to_id = {
        writer: index
        for index, writer
        in enumerate(writers)
    }


    print(
        f"Number of writers: "
        f"{len(writers)}"
    )


    if len(writers) != 40:

        raise ValueError(
            f"Expected 40 writers, "
            f"found {len(writers)}."
        )


    # ========================================================
    # TRAIN
    # ========================================================

    (
        X_train_patches,
        y_train_patches,
        train_metadata
    ) = extract_features_for_split(
        metadata,
        "train",
        writer_to_id
    )


    # ========================================================
    # TEST
    # ========================================================

    (
        X_test_patches,
        y_test_patches,
        test_metadata
    ) = extract_features_for_split(
        metadata,
        "test",
        writer_to_id
    )


    # ========================================================
    # FINAL SANITY CHECKS
    # ========================================================

    print("\n")
    print("=" * 60)
    print("FINAL SANITY CHECKS")
    print("=" * 60)


    print(
        "\nTrain patch features:",
        X_train_patches.shape
    )

    print(
        "Train labels:",
        y_train_patches.shape
    )

    print(
        "Train metadata:",
        train_metadata.shape
    )


    print(
        "\nTest patch features:",
        X_test_patches.shape
    )

    print(
        "Test labels:",
        y_test_patches.shape
    )

    print(
        "Test metadata:",
        test_metadata.shape
    )


    # --------------------------------------------------------
    # Expected patch counts
    # --------------------------------------------------------

    if X_train_patches.shape[0] != 2324:

        print(
            "\nWARNING:"
            f" Expected 2324 train patches, "
            f"found {X_train_patches.shape[0]}"
        )


    if X_test_patches.shape[0] != 572:

        print(
            "\nWARNING:"
            f" Expected 572 test patches, "
            f"found {X_test_patches.shape[0]}"
        )


    # --------------------------------------------------------
    # Expected feature dimension
    # --------------------------------------------------------

    if X_train_patches.shape[1] != 1280:

        raise ValueError(
            "Train feature dimension is not 1280."
        )

    if X_test_patches.shape[1] != 1280:

        raise ValueError(
            "Test feature dimension is not 1280."
        )


    # --------------------------------------------------------
    # Expected page counts
    # --------------------------------------------------------

    train_page_count = (
        train_metadata[
            ["writer_id", "page"]
        ]
        .drop_duplicates()
        .shape[0]
    )

    test_page_count = (
        test_metadata[
            ["writer_id", "page"]
        ]
        .drop_duplicates()
        .shape[0]
    )


    print(
        "\nUnique training pages:",
        train_page_count
    )

    print(
        "Unique testing pages:",
        test_page_count
    )


    if train_page_count != 160:

        print(
            "\nWARNING:"
            f" Expected 160 training pages, "
            f"found {train_page_count}"
        )


    if test_page_count != 40:

        print(
            "\nWARNING:"
            f" Expected 40 testing pages, "
            f"found {test_page_count}"
        )


    # ========================================================
    # COMPLETE
    # ========================================================

    print("\n")
    print("=" * 60)
    print("EFFICIENTNET-B0 FEATURE EXTRACTION COMPLETE")
    print("=" * 60)

    print(
        "\nEfficientNet-B0 was used ONLY "
        "for feature extraction."
    )

    print(
        "EfficientNet-B0 weights were "
        "NOT trained or modified."
    )

    print(
        "\nFeature dimension: 1280"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()