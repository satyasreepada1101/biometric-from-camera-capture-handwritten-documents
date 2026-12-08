# ============================================================
# IMAGE LIME ERROR ANALYSIS FOR EFFICIENTNET-B0
# ============================================================
#
# Purpose:
#   1. Load finalized EfficientNet-B0 page-level features
#   2. Train the SAME BEST CLASSIFIER used by the
#      EfficientNet-B0 classical ML pipeline
#   3. Verify the expected 77.5% test accuracy
#   4. Identify misclassified test pages
#   5. Recreate patches using the EXACT geometry from
#      01_create_patches.py
#   6. Use only retained patches from test_patch_metadata.csv
#   7. Extract EfficientNet-B0 1280-D features
#   8. Mean-pool patch features into page-level features
#   9. Run Image LIME on each misclassified page
#  10. Generate:
#
#        - original_page.png
#        - lime_positive_green.png
#        - lime_negative_red.png
#        - lime_red_green_explanation.png
#        - image_lime_error_analysis.txt
#        - overall_image_lime_summary.txt
#
# IMPORTANT:
#   The number of patches is NOT assumed to be 16.
#
#   Different pages can have different numbers of geometric
#   patches and different numbers of retained patches.
#
# EfficientNet-B0:
#   Pretrained weights are frozen.
#   Feature dimension = 1280.
#
# Classifier:
#   Logistic Regression
#   StandardScaler + LogisticRegression
#
# Expected:
#   Train accuracy = 100%
#   Test accuracy  = 77.50%
#   Incorrect pages = 9 / 40
#
# ============================================================


# ============================================================
# IMPORTS
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image, ImageDraw

import torch
import torch.nn as nn
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from lime import lime_image

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

LIME_NUM_SAMPLES = 1000

MIN_INK_RATIO = 0.015

EXPECTED_FEATURE_DIM = 1280

EXPECTED_TEST_ACCURACY = 0.775


# ============================================================
# PATHS
# ============================================================

# Current file:
#
# efficientnet_b0/
# └── ml_pipeline_lime/
#     └── image_lime_efficientnet.py
#
# Therefore:
#
# SCRIPT_DIR
#     = efficientnet_b0/ml_pipeline_lime
#
# EFFICIENTNET_ROOT
#     = efficientnet_b0
#
# PROJECT_ROOT
#     = project root

SCRIPT_DIR = (
    Path(__file__).resolve().parent
)

EFFICIENTNET_ROOT = (
    SCRIPT_DIR.parent
)

PROJECT_ROOT = (
    EFFICIENTNET_ROOT.parents[1]
)


FEATURES_DIR = (
    EFFICIENTNET_ROOT
    / "features"
)


CLASSIFIER_RESULTS_DIR = (
    EFFICIENTNET_ROOT
    / "classifier_results"
)


ML_DATASET_DIR = (
    PROJECT_ROOT
    / "ML_dataset"
)


ML_PIPELINE_DIR = (
    EFFICIENTNET_ROOT
    / "ml_pipeline_lime"
)


RESULTS_DIR = (
    ML_PIPELINE_DIR
    / "results"
    / "image_lime"
)


RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)

print(
    "EFFICIENTNET-B0 IMAGE LIME ERROR ANALYSIS"
)

print("=" * 70)

print(
    f"\nDevice: {DEVICE}"
)

print(
    f"Project root:\n"
    f"{PROJECT_ROOT}"
)

print(
    f"\nEfficientNet-B0 directory:\n"
    f"{EFFICIENTNET_ROOT}"
)

print(
    f"\nFeatures directory:\n"
    f"{FEATURES_DIR}"
)

print(
    f"\nClassifier results directory:\n"
    f"{CLASSIFIER_RESULTS_DIR}"
)

print(
    f"\nML dataset directory:\n"
    f"{ML_DATASET_DIR}"
)

print(
    f"\nResults directory:\n"
    f"{RESULTS_DIR}"
)


# ============================================================
# RANDOM SEEDS
# ============================================================

np.random.seed(
    RANDOM_STATE
)

torch.manual_seed(
    RANDOM_STATE
)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(
        RANDOM_STATE
    )


# ============================================================
# LOAD PAGE-LEVEL FEATURES
# ============================================================

print("\n" + "=" * 70)

print(
    "LOADING FINALIZED PAGE-LEVEL FEATURES"
)

print("=" * 70)


X_train_path = (
    CLASSIFIER_RESULTS_DIR
    / "X_train_pages.npy"
)

y_train_path = (
    CLASSIFIER_RESULTS_DIR
    / "y_train_pages.npy"
)

X_test_path = (
    CLASSIFIER_RESULTS_DIR
    / "X_test_pages.npy"
)

y_test_path = (
    CLASSIFIER_RESULTS_DIR
    / "y_test_pages.npy"
)


required_page_feature_files = [
    X_train_path,
    y_train_path,
    X_test_path,
    y_test_path
]


for file_path in required_page_feature_files:

    if not file_path.exists():

        raise FileNotFoundError(
            f"\nRequired file not found:\n"
            f"{file_path}"
        )


X_train_pages = np.load(
    X_train_path
)

y_train_pages = np.load(
    y_train_path
)

X_test_pages = np.load(
    X_test_path
)

y_test_pages = np.load(
    y_test_path
)


print(
    f"\nX_train_pages shape: "
    f"{X_train_pages.shape}"
)

print(
    f"y_train_pages shape: "
    f"{y_train_pages.shape}"
)

print(
    f"X_test_pages shape: "
    f"{X_test_pages.shape}"
)

print(
    f"y_test_pages shape: "
    f"{y_test_pages.shape}"
)


# ============================================================
# VALIDATE PAGE-LEVEL FEATURES
# ============================================================

if X_train_pages.shape != (
    160,
    EXPECTED_FEATURE_DIM
):

    raise ValueError(
        "\nUnexpected X_train_pages shape.\n"
        f"Expected: (160, {EXPECTED_FEATURE_DIM})\n"
        f"Found: {X_train_pages.shape}"
    )


if X_test_pages.shape != (
    40,
    EXPECTED_FEATURE_DIM
):

    raise ValueError(
        "\nUnexpected X_test_pages shape.\n"
        f"Expected: (40, {EXPECTED_FEATURE_DIM})\n"
        f"Found: {X_test_pages.shape}"
    )


if len(y_train_pages) != 160:

    raise ValueError(
        "\nExpected 160 training labels."
    )


if len(y_test_pages) != 40:

    raise ValueError(
        "\nExpected 40 testing labels."
    )


# ============================================================
# LOAD PATCH METADATA
# ============================================================

print("\n" + "=" * 70)

print(
    "LOADING PATCH METADATA"
)

print("=" * 70)


train_metadata_path = (
    FEATURES_DIR
    / "train_patch_metadata.csv"
)

test_metadata_path = (
    FEATURES_DIR
    / "test_patch_metadata.csv"
)


if not train_metadata_path.exists():

    raise FileNotFoundError(
        f"\nTraining patch metadata not found:\n"
        f"{train_metadata_path}"
    )


if not test_metadata_path.exists():

    raise FileNotFoundError(
        f"\nTesting patch metadata not found:\n"
        f"{test_metadata_path}"
    )


train_metadata = pd.read_csv(
    train_metadata_path
)

test_metadata = pd.read_csv(
    test_metadata_path
)


print(
    f"\nTraining metadata shape: "
    f"{train_metadata.shape}"
)

print(
    f"Testing metadata shape: "
    f"{test_metadata.shape}"
)


print(
    "\nTraining metadata columns:"
)

print(
    train_metadata.columns.tolist()
)


print(
    "\nTesting metadata columns:"
)

print(
    test_metadata.columns.tolist()
)


# ============================================================
# VALIDATE PATCH METADATA
# ============================================================

required_metadata_columns = [
    "writer_id",
    "writer",
    "page",
    "split",
    "patch_path"
]


for column in required_metadata_columns:

    if column not in train_metadata.columns:

        raise ValueError(
            f"\nMissing column '{column}' "
            f"in training patch metadata."
        )


    if column not in test_metadata.columns:

        raise ValueError(
            f"\nMissing column '{column}' "
            f"in testing patch metadata."
        )


# ============================================================
# NORMALIZE PATCH METADATA
# ============================================================

def normalize_metadata(
    metadata
):

    metadata = (
        metadata
        .copy()
        .reset_index(drop=True)
    )


    metadata["writer"] = (
        metadata["writer"]
        .astype(str)
    )


    metadata["page"] = (
        metadata["page"]
        .astype(str)
        .apply(
            lambda x:
            Path(x).name
        )
    )


    metadata["patch_path"] = (
        metadata["patch_path"]
        .astype(str)
    )


    # --------------------------------------------------------
    # Extract patch number
    #
    # Example:
    #
    # page_5_patch_01.jpg
    #
    # -> 1
    # --------------------------------------------------------

    metadata["patch_number"] = (
        metadata["patch_path"]
        .str.extract(
            r"_patch_(\d+)\.",
            expand=False
        )
    )


    if metadata[
        "patch_number"
    ].isna().any():

        bad_paths = (
            metadata[
                metadata[
                    "patch_number"
                ].isna()
            ][
                "patch_path"
            ]
            .head(10)
            .tolist()
        )

        raise ValueError(
            "\nCould not extract patch "
            "numbers from patch_path.\n"
            f"Problematic paths: {bad_paths}"
        )


    metadata["patch_number"] = (
        metadata["patch_number"]
        .astype(int)
    )


    return metadata


train_metadata = normalize_metadata(
    train_metadata
)

test_metadata = normalize_metadata(
    test_metadata
)


# ============================================================
# RETAINED TEST PATCHES
# ============================================================

if "kept" in test_metadata.columns:

    test_retained_metadata = (
        test_metadata[
            test_metadata["kept"].astype(int)
            == 1
        ]
        .copy()
    )

else:

    # Feature-extraction metadata already contains
    # the retained patches.
    test_retained_metadata = (
        test_metadata.copy()
    )


print(
    f"\nRetained test patches: "
    f"{len(test_retained_metadata)}"
)


# ============================================================
# BUILD TEST PAGE GROUPS
# ============================================================

print("\n" + "=" * 70)

print(
    "BUILDING TEST PAGE GROUPS"
)

print("=" * 70)


def make_page_key(
    writer,
    page
):

    return (
        str(writer),
        Path(
            str(page)
        ).name
    )


test_page_groups = {}

ordered_page_keys = []


for _, row in (
    test_retained_metadata
    .iterrows()
):

    key = make_page_key(
        row["writer"],
        row["page"]
    )


    if key not in test_page_groups:

        test_page_groups[key] = []

        ordered_page_keys.append(
            key
        )


    test_page_groups[key].append(
        int(
            row["patch_number"]
        )
    )


# Remove duplicates and sort

for key in test_page_groups:

    test_page_groups[key] = sorted(
        set(
            test_page_groups[key]
        )
    )


print(
    f"\nReconstructed test pages: "
    f"{len(ordered_page_keys)}"
)


if len(ordered_page_keys) != len(
    y_test_pages
):

    raise ValueError(
        "\nNumber of reconstructed "
        "test pages does not match "
        "y_test_pages.\n"
        f"Reconstructed: "
        f"{len(ordered_page_keys)}\n"
        f"Expected: "
        f"{len(y_test_pages)}"
    )


# ============================================================
# LOAD EFFICIENTNET-B0
# ============================================================

print("\n" + "=" * 70)

print(
    "LOADING PRETRAINED EFFICIENTNET-B0"
)

print("=" * 70)


weights = (
    EfficientNet_B0_Weights.DEFAULT
)


efficientnet_model = (
    efficientnet_b0(
        weights=weights
    )
)


efficientnet_model = (
    efficientnet_model.to(
        DEVICE
    )
)


efficientnet_model.eval()


# Exact preprocessing associated
# with the pretrained weights.

transform = (
    weights.transforms()
)


# ============================================================
# EFFICIENTNET FEATURE EXTRACTOR
# ============================================================

class EfficientNetFeatureExtractor(
    nn.Module
):

    def __init__(
        self,
        model
    ):

        super().__init__()

        self.features = (
            model.features
        )

        self.avgpool = (
            model.avgpool
        )


    def forward(
        self,
        x
    ):

        # EfficientNet convolutional
        # feature extractor

        x = self.features(
            x
        )


        # Adaptive average pooling

        x = self.avgpool(
            x
        )


        # Flatten

        x = torch.flatten(
            x,
            1
        )


        return x


feature_extractor = (
    EfficientNetFeatureExtractor(
        efficientnet_model
    )
)


feature_extractor = (
    feature_extractor.to(
        DEVICE
    )
)


feature_extractor.eval()


print(
    "\nEfficientNet-B0 loaded."
)

print(
    "Feature dimension: 1280"
)


# ============================================================
# EXACT PATCH GEOMETRY
# ============================================================

def calculate_ink_ratio(
    image
):

    """
    Same ink-ratio calculation used
    during patch creation.

    Pixels below 180 are considered dark.
    """

    gray = image.convert(
        "L"
    )

    array = np.asarray(
        gray
    )

    dark_pixels = (
        array < 180
    )

    ratio = (
        dark_pixels.mean()
    )

    return float(
        ratio
    )


def create_source_patches(
    image
):

    """
    Exact 4 x 4 geometric patch
    generation used by the original
    patch-generation pipeline.

    IMPORTANT:
        Do NOT assume that every page
        produces 16 valid patches.
    """

    width, height = (
        image.size
    )


    row_height = (
        height // 4
    )


    standard_patch_width = (
        row_height
    )


    patches = []

    patch_number = 1


    for row in range(4):

        top = (
            row * row_height
        )


        if row < 3:

            bottom = (
                (row + 1)
                * row_height
            )

        else:

            bottom = height


        for col in range(4):

            left = (
                col
                * standard_patch_width
            )


            if col < 3:

                right = (
                    (col + 1)
                    * standard_patch_width
                )

            else:

                right = width


            # Exact geometry safety check

            if left >= width:

                continue


            # Clip to image

            if right > width:

                right = width


            if top >= height:

                continue


            if bottom > height:

                bottom = height


            patch = image.crop(
                (
                    left,
                    top,
                    right,
                    bottom
                )
            )


            ink_ratio = (
                calculate_ink_ratio(
                    patch
                )
            )


            patches.append(
                {
                    "patch_number":
                        patch_number,

                    "patch":
                        patch,

                    "ink_ratio":
                        ink_ratio,

                    "box":
                        (
                            left,
                            top,
                            right,
                            bottom
                        )
                }
            )


            patch_number += 1


    return patches


# ============================================================
# VALIDATE RETAINED PATCHES
# ============================================================

print("\n" + "=" * 70)

print(
    "VALIDATING PATCH STRUCTURE"
)

print("=" * 70)


validation_errors = []


for key, retained_patch_numbers in (
    test_page_groups.items()
):

    writer, page_name = key


    page_path = (
        ML_DATASET_DIR
        / writer
        / page_name
    )


    if not page_path.exists():

        validation_errors.append(
            f"Missing page: "
            f"{page_path}"
        )

        continue


    image = Image.open(
        page_path
    ).convert(
        "RGB"
    )


    source_patches = (
        create_source_patches(
            image
        )
    )


    geometric_patch_numbers = [
        patch["patch_number"]
        for patch in source_patches
    ]


    # Check metadata patch numbers

    for patch_number in (
        retained_patch_numbers
    ):

        if patch_number not in (
            geometric_patch_numbers
        ):

            validation_errors.append(
                f"{writer}/{page_name}: "
                f"patch {patch_number} "
                f"is present in metadata "
                f"but not in source geometry."
            )


    # Check ink-ratio retention

    expected_retained = [

        patch["patch_number"]

        for patch in source_patches

        if patch["ink_ratio"]
        >= MIN_INK_RATIO

    ]


    if set(
        expected_retained
    ) != set(
        retained_patch_numbers
    ):

        validation_errors.append(
            f"{writer}/{page_name}: "
            f"retained patch mismatch.\n"
            f"Metadata: "
            f"{retained_patch_numbers}\n"
            f"Calculated: "
            f"{expected_retained}"
        )


    print(
        f"{writer}/{page_name}: "
        f"{len(source_patches)} geometric, "
        f"{len(retained_patch_numbers)} retained"
    )


if validation_errors:

    print(
        "\nPATCH VALIDATION FAILED\n"
    )


    for error in validation_errors:

        print(
            error
        )


    raise ValueError(
        "\nPatch validation failed. "
        "Image LIME cannot continue."
    )


print(
    "\nPatch validation PASSED."
)


# ============================================================
# EXTRACT PATCH FEATURES
# ============================================================

def extract_patch_features(
    patches
):

    """
    Extract 1280-D EfficientNet-B0
    features for a list of PIL patches.
    """

    if len(patches) == 0:

        raise ValueError(
            "No patches supplied."
        )


    tensors = []


    for patch in patches:

        tensor = transform(
            patch
        )

        tensors.append(
            tensor
        )


    batch = torch.stack(
        tensors
    )


    batch = batch.to(
        DEVICE
    )


    with torch.no_grad():

        features = (
            feature_extractor(
                batch
            )
        )


    features = (
        features
        .cpu()
        .numpy()
    )


    if features.shape[1] != (
        EXPECTED_FEATURE_DIM
    ):

        raise ValueError(
            "\nUnexpected EfficientNet "
            "feature dimension.\n"
            f"Expected: "
            f"{EXPECTED_FEATURE_DIM}\n"
            f"Found: "
            f"{features.shape[1]}"
        )


    return features


# ============================================================
# CREATE PAGE FEATURE
# ============================================================

def create_page_feature_from_image(
    image,
    retained_patch_numbers
):

    """
    Recreate the exact page-level
    feature-generation process:

        page
          ↓
        patches
          ↓
        retained patches
          ↓
        EfficientNet-B0
          ↓
        1280-D patch features
          ↓
        mean pooling
          ↓
        1280-D page feature
    """

    source_patches = (
        create_source_patches(
            image
        )
    )


    patch_lookup = {

        patch["patch_number"]:
            patch["patch"]

        for patch
        in source_patches

    }


    retained_patches = []


    for patch_number in (
        retained_patch_numbers
    ):

        if patch_number not in (
            patch_lookup
        ):

            raise ValueError(
                f"Patch {patch_number} "
                f"not found in recreated page."
            )


        retained_patches.append(
            patch_lookup[
                patch_number
            ]
        )


    patch_features = (
        extract_patch_features(
            retained_patches
        )
    )


    page_feature = (
        patch_features.mean(
            axis=0
        )
    )


    return page_feature


# ============================================================
# TRAIN THE SAME BEST CLASSIFIER
# ============================================================
#
# EfficientNet's existing classification
# results show LogisticRegression as the
# best classifier.
#
# Exact configuration from the
# EfficientNet classifier pipeline:
#
# StandardScaler
# +
# LogisticRegression(
#     max_iter=3000,
#     random_state=42
# )
# ============================================================

print("\n" + "=" * 70)

print(
    "TRAINING BEST CLASSIFIER"
)

print("=" * 70)


classifier = Pipeline([

    (
        "scaler",
        StandardScaler()
    ),

    (
        "classifier",
        LogisticRegression(
            max_iter=3000,
            random_state=RANDOM_STATE
        )
    )

])


print(
    "\nClassifier: LogisticRegression"
)


classifier.fit(
    X_train_pages,
    y_train_pages
)


print(
    "Classifier fitted."
)


# ============================================================
# VERIFY CLASSIFIER
# ============================================================

train_predictions = (
    classifier.predict(
        X_train_pages
    )
)


test_predictions = (
    classifier.predict(
        X_test_pages
    )
)


train_accuracy = (
    accuracy_score(
        y_train_pages,
        train_predictions
    )
)


test_accuracy = (
    accuracy_score(
        y_test_pages,
        test_predictions
    )
)


correct_indices = np.where(
    test_predictions
    ==
    y_test_pages
)[0]


incorrect_indices = np.where(
    test_predictions
    !=
    y_test_pages
)[0]


print("\n" + "=" * 70)

print(
    "CLASSIFIER VERIFICATION"
)

print("=" * 70)


print(
    f"\nTrain Accuracy: "
    f"{train_accuracy * 100:.2f}%"
)


print(
    f"Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)


print(
    f"Correct predictions: "
    f"{len(correct_indices)} / "
    f"{len(y_test_pages)}"
)


print(
    f"Incorrect predictions: "
    f"{len(incorrect_indices)} / "
    f"{len(y_test_pages)}"
)


if not np.isclose(
    test_accuracy,
    EXPECTED_TEST_ACCURACY
):

    raise ValueError(
        "\nClassifier verification failed.\n"
        f"Expected test accuracy: "
        f"{EXPECTED_TEST_ACCURACY:.4f}\n"
        f"Actual test accuracy: "
        f"{test_accuracy:.4f}"
    )


# ============================================================
# LIME EXPLAINER
# ============================================================

explainer = (
    lime_image.LimeImageExplainer(
        verbose=False
    )
)


# ============================================================
# CREATE LIME SEGMENTATION
# ============================================================

def create_lime_segmentation(
    image,
    retained_patch_numbers
):

    """
    Create one LIME segment for every
    retained patch.

    Segment IDs:

        0 ... K-1
            retained patches

        K
            ignored/non-retained pixels

    This allows the number of LIME
    regions to vary from page to page.
    """

    source_patches = (
        create_source_patches(
            image
        )
    )


    height = image.height

    width = image.width


    ignored_segment = (
        len(retained_patch_numbers)
    )


    segmentation = np.full(
        (
            height,
            width
        ),
        ignored_segment,
        dtype=np.int32
    )


    patch_to_segment = {}


    for segment_id, patch_number in (
        enumerate(
            retained_patch_numbers
        )
    ):

        patch_to_segment[
            patch_number
        ] = segment_id


    for patch_info in (
        source_patches
    ):

        patch_number = (
            patch_info[
                "patch_number"
            ]
        )


        if patch_number not in (
            patch_to_segment
        ):

            continue


        segment_id = (
            patch_to_segment[
                patch_number
            ]
        )


        left, top, right, bottom = (
            patch_info["box"]
        )


        segmentation[
            top:bottom,
            left:right
        ] = segment_id


    return segmentation


# ============================================================
# CREATE PREDICTION FUNCTION
# ============================================================

def create_prediction_function(
    retained_patch_numbers
):

    """
    Prediction function used by LIME.

    Every perturbed page is:

        original image
            ↓
        exact retained patches
            ↓
        EfficientNet-B0 features
            ↓
        mean pooling
            ↓
        Logistic Regression
            ↓
        probabilities
    """

    retained_patch_numbers = list(
        retained_patch_numbers
    )


    def predict_images(
        images
    ):

        predictions = []


        for image_array in images:

            image = (
                Image.fromarray(
                    image_array.astype(
                        np.uint8
                    )
                )
                .convert(
                    "RGB"
                )
            )


            page_feature = (
                create_page_feature_from_image(
                    image,
                    retained_patch_numbers
                )
            )


            probabilities = (
                classifier.predict_proba(
                    page_feature.reshape(
                        1,
                        -1
                    )
                )[0]
            )


            predictions.append(
                probabilities
            )


        return np.asarray(
            predictions
        )


    return predict_images


# ============================================================
# CREATE POSITIVE / NEGATIVE OVERLAY
# ============================================================

def create_region_overlay(
    original_image,
    source_patches,
    retained_patch_numbers,
    local_exp,
    positive=True
):

    """
    Positive LIME weights:
        green

    Negative LIME weights:
        red
    """

    original = (
        original_image
        .convert("RGBA")
    )


    overlay = Image.new(
        "RGBA",
        original.size,
        (0, 0, 0, 0)
    )


    patch_to_segment = {

        patch_number:
            segment_id

        for segment_id,
        patch_number
        in enumerate(
            retained_patch_numbers
        )

    }


    weight_by_segment = {

        int(segment_id):
            float(weight)

        for segment_id,
        weight
        in local_exp

    }


    relevant_weights = [

        abs(weight)

        for segment_id,
        weight
        in local_exp

        if int(segment_id)
        <
        len(retained_patch_numbers)

    ]


    max_abs_weight = max(
        relevant_weights,
        default=1.0
    )


    if max_abs_weight == 0:

        max_abs_weight = 1.0


    draw = ImageDraw.Draw(
        overlay,
        "RGBA"
    )


    for patch_info in (
        source_patches
    ):

        patch_number = (
            patch_info[
                "patch_number"
            ]
        )


        if patch_number not in (
            patch_to_segment
        ):

            continue


        segment_id = (
            patch_to_segment[
                patch_number
            ]
        )


        weight = (
            weight_by_segment.get(
                segment_id,
                0.0
            )
        )


        if positive:

            if weight <= 0:

                continue

        else:

            if weight >= 0:

                continue


        strength = min(
            abs(weight)
            /
            max_abs_weight,
            1.0
        )


        alpha = int(
            60
            +
            150 * strength
        )


        if positive:

            fill = (
                0,
                255,
                0,
                alpha
            )

        else:

            fill = (
                255,
                0,
                0,
                alpha
            )


        left, top, right, bottom = (
            patch_info["box"]
        )


        draw.rectangle(

            [
                left,
                top,
                right - 1,
                bottom - 1
            ],

            fill=fill,

            outline=(
                255,
                255,
                255,
                180
            ),

            width=3

        )


    return Image.alpha_composite(
        original,
        overlay
    ).convert(
        "RGB"
    )


# ============================================================
# CREATE COMBINED OVERLAY
# ============================================================

def create_combined_overlay(
    original_image,
    source_patches,
    retained_patch_numbers,
    local_exp
):

    """
    Green = positive LIME weight
    Red   = negative LIME weight
    """

    original = (
        original_image
        .convert("RGBA")
    )


    overlay = Image.new(
        "RGBA",
        original.size,
        (0, 0, 0, 0)
    )


    patch_to_segment = {

        patch_number:
            segment_id

        for segment_id,
        patch_number
        in enumerate(
            retained_patch_numbers
        )

    }


    weight_by_segment = {

        int(segment_id):
            float(weight)

        for segment_id,
        weight
        in local_exp

    }


    relevant_weights = [

        abs(weight)

        for segment_id,
        weight
        in local_exp

        if int(segment_id)
        <
        len(retained_patch_numbers)

    ]


    max_abs_weight = max(
        relevant_weights,
        default=1.0
    )


    if max_abs_weight == 0:

        max_abs_weight = 1.0


    draw = ImageDraw.Draw(
        overlay,
        "RGBA"
    )


    for patch_info in (
        source_patches
    ):

        patch_number = (
            patch_info[
                "patch_number"
            ]
        )


        if patch_number not in (
            patch_to_segment
        ):

            continue


        segment_id = (
            patch_to_segment[
                patch_number
            ]
        )


        weight = (
            weight_by_segment.get(
                segment_id,
                0.0
            )
        )


        if weight == 0:

            continue


        strength = min(
            abs(weight)
            /
            max_abs_weight,
            1.0
        )


        alpha = int(
            60
            +
            150 * strength
        )


        if weight > 0:

            fill = (
                0,
                255,
                0,
                alpha
            )

        else:

            fill = (
                255,
                0,
                0,
                alpha
            )


        left, top, right, bottom = (
            patch_info["box"]
        )


        draw.rectangle(

            [
                left,
                top,
                right - 1,
                bottom - 1
            ],

            fill=fill,

            outline=(
                255,
                255,
                255,
                180
            ),

            width=3

        )


    return Image.alpha_composite(
        original,
        overlay
    ).convert(
        "RGB"
    )


# ============================================================
# PROCESS ONE MISCLASSIFIED PAGE
# ============================================================

def process_misclassified_page(
    test_index
):

    actual_label = int(
        y_test_pages[
            test_index
        ]
    )


    predicted_label = int(
        test_predictions[
            test_index
        ]
    )


    writer, page_name = (
        ordered_page_keys[
            test_index
        ]
    )


    page_path = (
        ML_DATASET_DIR
        / writer
        / page_name
    )


    print("\n" + "-" * 70)


    print(
        f"PROCESSING ERROR "
        f"{test_index + 1}/"
        f"{len(incorrect_indices)}"
    )


    print(
        f"Page: "
        f"{writer}/{page_name}"
    )


    print(
        f"Actual writer: "
        f"{actual_label}"
    )


    print(
        f"Predicted writer: "
        f"{predicted_label}"
    )


    print(
        f"Original page: "
        f"{page_path}"
    )


    # --------------------------------------------------------
    # Load original page
    # --------------------------------------------------------

    if not page_path.exists():

        raise FileNotFoundError(
            f"\nOriginal page not found:\n"
            f"{page_path}"
        )


    original_image = (
        Image.open(
            page_path
        )
        .convert("RGB")
    )


    print(
        f"Original image size: "
        f"{original_image.size}"
    )


    # --------------------------------------------------------
    # Retained patch numbers
    # --------------------------------------------------------

    key = make_page_key(
        writer,
        page_name
    )


    retained_patch_numbers = (
        test_page_groups[
            key
        ]
    )


    print(
        f"Retained patches: "
        f"{len(retained_patch_numbers)}"
    )


    print(
        f"Patch numbers: "
        f"{retained_patch_numbers}"
    )


    # --------------------------------------------------------
    # Recreate source patches
    # --------------------------------------------------------

    source_patches = (
        create_source_patches(
            original_image
        )
    )


    print(
        f"Geometric patches: "
        f"{len(source_patches)}"
    )


    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    page_stem = (
        Path(page_name)
        .stem
    )


    page_output_dir = (
        RESULTS_DIR
        /
        f"{writer}_{page_stem}"
    )


    page_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # --------------------------------------------------------
    # Save original page
    # --------------------------------------------------------

    original_image.save(
        page_output_dir
        /
        "original_page.png"
    )


    # --------------------------------------------------------
    # LIME segmentation
    # --------------------------------------------------------

    segmentation = (
        create_lime_segmentation(
            original_image,
            retained_patch_numbers
        )
    )


    # --------------------------------------------------------
    # Prediction function
    # --------------------------------------------------------

    predict_images = (
        create_prediction_function(
            retained_patch_numbers
        )
    )


    # --------------------------------------------------------
    # Convert image to NumPy
    # --------------------------------------------------------

    original_array = (
        np.asarray(
            original_image
        )
    )


    # --------------------------------------------------------
    # Run LIME
    # --------------------------------------------------------

    print(
        "\nRunning Image LIME..."
    )


    explanation = (
        explainer.explain_instance(

            original_array,

            predict_images,

            labels=(
                predicted_label,
            ),

            top_labels=None,

            hide_color=0,

            num_features=len(
                retained_patch_numbers
            ),

            num_samples=(
                LIME_NUM_SAMPLES
            ),

            segmentation_fn=(
                lambda image:
                segmentation
            ),

            random_seed=(
                RANDOM_STATE
            )

        )
    )


    # --------------------------------------------------------
    # Find LIME explanation
    # --------------------------------------------------------

    available_labels = list(
        explanation.local_exp.keys()
    )


    explanation_key = None


    for key_value in (
        available_labels
    ):

        if int(key_value) == int(
            predicted_label
        ):

            explanation_key = (
                key_value
            )

            break


    if explanation_key is None:

        raise ValueError(
            "\nCould not find LIME "
            "explanation for predicted "
            f"writer {predicted_label}.\n"
            f"Available labels: "
            f"{available_labels}"
        )


    local_exp = (
        explanation.local_exp[
            explanation_key
        ]
    )


    # --------------------------------------------------------
    # Remove ignored segment
    # --------------------------------------------------------

    number_of_retained = (
        len(
            retained_patch_numbers
        )
    )


    filtered_local_exp = [

        (
            int(segment_id),
            float(weight)
        )

        for segment_id,
        weight
        in local_exp

        if int(segment_id)
        <
        number_of_retained

    ]


    # Strongest effects first

    filtered_local_exp.sort(

        key=lambda x:
        abs(x[1]),

        reverse=True

    )


    # --------------------------------------------------------
    # Print LIME weights
    # --------------------------------------------------------

    print(
        "\nLIME weights:"
    )


    for segment_id, weight in (
        filtered_local_exp
    ):

        patch_number = (
            retained_patch_numbers[
                segment_id
            ]
        )


        print(
            f"  Patch "
            f"{patch_number:02d}: "
            f"{weight:+.6f}"
        )


    # --------------------------------------------------------
    # Create overlays
    # --------------------------------------------------------

    positive_image = (
        create_region_overlay(

            original_image,

            source_patches,

            retained_patch_numbers,

            filtered_local_exp,

            positive=True

        )
    )


    negative_image = (
        create_region_overlay(

            original_image,

            source_patches,

            retained_patch_numbers,

            filtered_local_exp,

            positive=False

        )
    )


    combined_image = (
        create_combined_overlay(

            original_image,

            source_patches,

            retained_patch_numbers,

            filtered_local_exp

        )
    )


    # --------------------------------------------------------
    # Save images
    # --------------------------------------------------------

    positive_image.save(
        page_output_dir
        /
        "lime_positive_green.png"
    )


    negative_image.save(
        page_output_dir
        /
        "lime_negative_red.png"
    )


    combined_image.save(
        page_output_dir
        /
        "lime_red_green_explanation.png"
    )


    # --------------------------------------------------------
    # Separate positive/negative patches
    # --------------------------------------------------------

    positive_patches = []

    negative_patches = []


    for segment_id, weight in (
        filtered_local_exp
    ):

        patch_number = (
            retained_patch_numbers[
                segment_id
            ]
        )


        if weight > 0:

            positive_patches.append(
                (
                    patch_number,
                    weight
                )
            )


        elif weight < 0:

            negative_patches.append(
                (
                    patch_number,
                    weight
                )
            )


    # --------------------------------------------------------
    # Save text analysis
    # --------------------------------------------------------

    explanation_file = (
        page_output_dir
        /
        "image_lime_error_analysis.txt"
    )


    with open(
        explanation_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "EFFICIENTNET-B0 IMAGE LIME "
            "ERROR ANALYSIS\n"
        )


        f.write(
            "=" * 60
            + "\n\n"
        )


        f.write(
            f"Page: "
            f"{writer}/{page_name}\n"
        )


        f.write(
            f"Actual writer: "
            f"{actual_label}\n"
        )


        f.write(
            f"Predicted writer: "
            f"{predicted_label}\n"
        )


        f.write(
            f"Classifier: "
            f"LogisticRegression\n"
        )


        f.write(
            f"Image size: "
            f"{original_image.size}\n"
        )


        f.write(
            f"Geometric patches: "
            f"{len(source_patches)}\n"
        )


        f.write(
            f"Retained patches: "
            f"{len(retained_patch_numbers)}\n"
        )


        f.write(
            f"Retained patch numbers: "
            f"{retained_patch_numbers}\n\n"
        )


        f.write(
            "POSITIVE PATCHES "
            "(support predicted writer)\n"
        )


        f.write(
            "-" * 60
            + "\n"
        )


        if positive_patches:

            for patch_number, weight in (
                positive_patches
            ):

                f.write(
                    f"Patch "
                    f"{patch_number:02d}: "
                    f"{weight:+.6f}\n"
                )

        else:

            f.write(
                "No positive patches.\n"
            )


        f.write(
            "\nNEGATIVE PATCHES "
            "(oppose predicted writer)\n"
        )


        f.write(
            "-" * 60
            + "\n"
        )


        if negative_patches:

            for patch_number, weight in (
                negative_patches
            ):

                f.write(
                    f"Patch "
                    f"{patch_number:02d}: "
                    f"{weight:+.6f}\n"
                )

        else:

            f.write(
                "No negative patches.\n"
            )


        f.write(
            "\nALL LIME WEIGHTS\n"
        )


        f.write(
            "-" * 60
            + "\n"
        )


        for segment_id, weight in (
            filtered_local_exp
        ):

            patch_number = (
                retained_patch_numbers[
                    segment_id
                ]
            )


            f.write(
                f"Patch "
                f"{patch_number:02d}: "
                f"{weight:+.6f}\n"
            )


    print(
        f"\nSaved results to:\n"
        f"{page_output_dir}"
    )


    return {

        "writer":
            writer,

        "page":
            page_name,

        "actual":
            actual_label,

        "predicted":
            predicted_label,

        "retained_patches":
            len(
                retained_patch_numbers
            ),

        "positive_count":
            len(
                positive_patches
            ),

        "negative_count":
            len(
                negative_patches
            ),

        "output_dir":
            str(
                page_output_dir
            )

    }


# ============================================================
# PROCESS ALL MISCLASSIFIED PAGES
# ============================================================

print("\n" + "=" * 70)

print(
    "STARTING IMAGE LIME ERROR ANALYSIS"
)

print("=" * 70)


print(
    f"\nPages to process: "
    f"{len(incorrect_indices)}"
)


all_results = []

processing_errors = []


for test_index in (
    incorrect_indices
):

    try:

        result = (
            process_misclassified_page(
                test_index
            )
        )


        all_results.append(
            result
        )


    except Exception as error:

        writer, page_name = (
            ordered_page_keys[
                test_index
            ]
        )


        print(
            "\nPROCESSING ERROR"
        )


        print(
            f"Page: "
            f"{writer}/{page_name}"
        )


        print(
            f"Error: "
            f"{error}"
        )


        processing_errors.append(
            {
                "page":
                    f"{writer}/{page_name}",

                "error":
                    str(error)
            }
        )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)

print(
    "IMAGE LIME COMPLETE"
)

print("=" * 70)


print(
    f"\nSuccessfully processed: "
    f"{len(all_results)} / "
    f"{len(incorrect_indices)}"
)


print(
    f"Processing errors: "
    f"{len(processing_errors)}"
)


# ============================================================
# SAVE OVERALL SUMMARY
# ============================================================

summary_path = (
    RESULTS_DIR
    /
    "overall_image_lime_summary.txt"
)


with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "EFFICIENTNET-B0 IMAGE LIME "
        "ERROR ANALYSIS\n"
    )


    f.write(
        "=" * 70
        + "\n\n"
    )


    f.write(
        f"Classifier: "
        f"LogisticRegression\n"
    )


    f.write(
        f"Train accuracy: "
        f"{train_accuracy * 100:.2f}%\n"
    )


    f.write(
        f"Test accuracy: "
        f"{test_accuracy * 100:.2f}%\n"
    )


    f.write(
        f"Correct test pages: "
        f"{len(correct_indices)} / "
        f"{len(y_test_pages)}\n"
    )


    f.write(
        f"Incorrect test pages: "
        f"{len(incorrect_indices)} / "
        f"{len(y_test_pages)}\n\n"
    )


    f.write(
        "SUCCESSFULLY PROCESSED PAGES\n"
    )


    f.write(
        "-" * 70
        + "\n"
    )


    for result in all_results:

        f.write(

            f"{result['writer']}/"
            f"{result['page']} | "
            f"Actual="
            f"{result['actual']} | "
            f"Predicted="
            f"{result['predicted']} | "
            f"Retained patches="
            f"{result['retained_patches']} | "
            f"Positive="
            f"{result['positive_count']} | "
            f"Negative="
            f"{result['negative_count']}\n"

        )


    f.write(
        "\nPROCESSING ERRORS\n"
    )


    f.write(
        "-" * 70
        + "\n"
    )


    if processing_errors:

        for error in (
            processing_errors
        ):

            f.write(
                f"{error['page']}\n"
            )

            f.write(
                f"Error: "
                f"{error['error']}\n\n"
            )

    else:

        f.write(
            "None\n"
        )


print(
    f"\nOverall summary saved to:\n"
    f"{summary_path}"
)


if processing_errors:

    print(
        "\nWARNING: Some pages failed."
    )

else:

    print(
        "\nALL MISCLASSIFIED PAGES "
        "PROCESSED SUCCESSFULLY."
    )