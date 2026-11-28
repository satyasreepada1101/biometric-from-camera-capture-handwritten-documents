# 02_extract_alexnet_features.py
#
# Purpose:
#   Use PRETRAINED AlexNet as a feature extractor.
#
# IMPORTANT:
#   AlexNet is NOT trained.
#   No optimizer.
#   No loss.
#   No backward().
#   No modification of AlexNet weights.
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
import pandas as pd

from PIL import Image

import torch
from torchvision import models, transforms


# ============================================================
# CONFIGURATION
# ============================================================

# Project root:
# .../biometric-from-camera-capture-handwritten-documents
PROJECT_ROOT = Path("../../")

PATCH_DATASET_DIR = PROJECT_ROOT / "patch_dataset"

FEATURE_DIR = Path("features")

IMAGE_SIZE = 224

BATCH_SIZE = 32


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print("ALEXNET FEATURE EXTRACTION")
print("=" * 60)

print(
    f"\nUsing device: {DEVICE}"
)


# ============================================================
# LOAD PRETRAINED ALEXNET
# ============================================================

print(
    "\nLoading pretrained AlexNet..."
)

weights = models.AlexNet_Weights.DEFAULT

alexnet = models.alexnet(
    weights=weights
)

alexnet = alexnet.to(DEVICE)

# AlexNet is ONLY being used as a feature extractor.
alexnet.eval()


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# LOAD DATASET METADATA
# ============================================================

METADATA_PATH = (
    PATCH_DATASET_DIR /
    "metadata.csv"
)

if not METADATA_PATH.exists():

    raise FileNotFoundError(
        f"Metadata file not found:\n"
        f"{METADATA_PATH.resolve()}"
    )

metadata_df = pd.read_csv(
    METADATA_PATH
)


# Keep only patches that were actually saved.
metadata_df = metadata_df[
    metadata_df["kept"] == 1
].copy()


# ============================================================
# CREATE FULL IMAGE PATH
# ============================================================

def get_full_image_path(patch_path):

    """
    Convert the patch_path stored in metadata.csv
    into the actual path of the image file.
    """

    path = Path(str(patch_path))

    # If the path is already absolute
    if path.is_absolute():
        return path

    # metadata.csv stores paths such as:
    #
    # patch_dataset/train/A/page_4_patch_01.jpg
    #
    # Therefore resolve them from PROJECT_ROOT.
    return PROJECT_ROOT / path


metadata_df["filepath"] = (
    metadata_df["patch_path"]
    .apply(get_full_image_path)
)


# ============================================================
# CHECK FILES
# ============================================================

metadata_df = metadata_df[
    metadata_df["filepath"].apply(
        lambda p: p.is_file()
    )
].copy()


print(
    "\nTotal saved patches:",
    len(metadata_df)
)


if len(metadata_df) == 0:

    raise RuntimeError(
        "No patch image files were found."
    )


# ============================================================
# WRITER MAPPING
# ============================================================

writers = sorted(
    metadata_df["writer"].unique()
)

writer_to_idx = {
    writer: idx
    for idx, writer in enumerate(writers)
}

metadata_df["writer_id"] = (
    metadata_df["writer"]
    .map(writer_to_idx)
)


print(
    "Number of writers:",
    len(writers)
)


# ============================================================
# EXTRACT FEATURES FROM ONE BATCH
# ============================================================

def extract_batch_features(images):

    """
    Input:
        Tensor [batch, 3, 224, 224]

    Output:
        Tensor [batch, 4096]
    """

    images = images.to(DEVICE)

    with torch.no_grad():

        # --------------------------------------------
        # AlexNet convolutional layers
        # --------------------------------------------

        x = alexnet.features(images)

        # --------------------------------------------
        # Adaptive average pooling
        # --------------------------------------------

        x = alexnet.avgpool(x)

        # --------------------------------------------
        # Flatten
        # --------------------------------------------

        x = torch.flatten(
            x,
            start_dim=1
        )

        # --------------------------------------------
        # AlexNet classifier except final layer
        #
        # Gives the 4096-D representation.
        # --------------------------------------------

        x = alexnet.classifier[:-1](x)

    return x.cpu()


# ============================================================
# EXTRACT FEATURES FOR ONE SPLIT
# ============================================================

def extract_features_for_split(
    split_name
):

    print("\n")
    print("=" * 60)

    print(
        f"Processing {split_name.upper()}"
    )

    print("=" * 60)


    split_df = metadata_df[
        metadata_df["split"] == split_name
    ].copy()

    split_df = split_df.reset_index(
        drop=True
    )


    print(
        "\nNumber of patches:",
        len(split_df)
    )


    if len(split_df) == 0:

        raise RuntimeError(
            f"No patches found for "
            f"split: {split_name}"
        )


    all_features = []

    all_labels = []

    all_metadata = []


    # ========================================================
    # PROCESS BATCHES
    # ========================================================

    for start in range(
        0,
        len(split_df),
        BATCH_SIZE
    ):

        batch_df = split_df.iloc[
            start:start + BATCH_SIZE
        ]


        batch_images = []


        for _, row in batch_df.iterrows():

            image = Image.open(
                row["filepath"]
            ).convert("RGB")

            image = transform(
                image
            )

            batch_images.append(
                image
            )


        # Stack images

        batch_tensor = torch.stack(
            batch_images
        )


        # Extract 4096-D features

        batch_features = (
            extract_batch_features(
                batch_tensor
            )
        )


        batch_features = (
            batch_features.numpy()
        )


        # Store features

        all_features.append(
            batch_features
        )


        # Store metadata

        for _, row in batch_df.iterrows():

            all_labels.append(
                int(row["writer_id"])
            )

            all_metadata.append({

                "writer_id":
                    int(row["writer_id"]),

                "writer":
                    row["writer"],

                "page":
                    row["page"],

                "split":
                    row["split"],

                "patch_path":
                    str(row["patch_path"])

            })


        processed = min(
            start + BATCH_SIZE,
            len(split_df)
        )


        print(
            f"Processed "
            f"{processed}/{len(split_df)} "
            f"patches"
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
        "\nFeature shape:",
        X.shape
    )


    if X.shape[1] != 4096:

        raise ValueError(
            "Expected 4096-dimensional "
            "AlexNet features."
        )


    # ========================================================
    # SAVE FEATURES
    # ========================================================

    FEATURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    feature_path = (
        FEATURE_DIR /
        f"X_{split_name}_patches.npy"
    )


    label_path = (
        FEATURE_DIR /
        f"y_{split_name}_patches.npy"
    )


    metadata_path = (
        FEATURE_DIR /
        f"{split_name}_patch_metadata.csv"
    )


    np.save(
        feature_path,
        X
    )


    np.save(
        label_path,
        y
    )


    with open(
        metadata_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        fieldnames = [
            "writer_id",
            "writer",
            "page",
            "split",
            "patch_path"
        ]


        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )


        writer.writeheader()


        writer.writerows(
            all_metadata
        )


    print(
        "\nSaved:"
    )

    print(
        feature_path
    )

    print(
        label_path
    )

    print(
        metadata_path
    )


    return (
        X,
        y,
        all_metadata
    )


# ============================================================
# MAIN
# ============================================================

def main():

    if not PATCH_DATASET_DIR.exists():

        raise FileNotFoundError(
            "patch_dataset does not exist:\n"
            f"{PATCH_DATASET_DIR.resolve()}"
        )


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    X_train, y_train, train_metadata = (
        extract_features_for_split(
            "train"
        )
    )


    # --------------------------------------------------------
    # TEST
    # --------------------------------------------------------

    X_test, y_test, test_metadata = (
        extract_features_for_split(
            "test"
        )
    )


    # ========================================================
    # FINAL CHECK
    # ========================================================

    print("\n")
    print("=" * 60)
    print("FEATURE EXTRACTION COMPLETE")
    print("=" * 60)


    print(
        "\nTrain features:",
        X_train.shape
    )


    print(
        "Test features:",
        X_test.shape
    )


    print(
        "\nAlexNet was used ONLY "
        "for feature extraction."
    )


    print(
        "AlexNet weights were NOT "
        "trained or modified."
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()