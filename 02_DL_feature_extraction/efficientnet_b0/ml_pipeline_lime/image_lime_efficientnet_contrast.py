# ============================================================
# CONTRASTIVE IMAGE LIME ERROR ANALYSIS
# EFFICIENTNET-B0 + LOGISTIC REGRESSION
# ============================================================
#
# Purpose:
#
#   1. Load finalized EfficientNet-B0 page-level features
#   2. Load existing EfficientNet classification results
#   3. Recreate the BEST existing classifier
#   4. Verify the expected 77.50% test accuracy
#   5. Identify the misclassified test pages
#   6. Recreate patches using the EXACT geometry from
#      the original patch-generation pipeline
#   7. Use only retained patches from test_patch_metadata.csv
#   8. Run LIME for BOTH:
#
#          - actual writer
#          - predicted writer
#
#   9. Compute contrastive patch importance:
#
#        contrastive_score =
#            predicted_writer_weight
#            - actual_writer_weight
#
#  10. Generate:
#
#        - original_page.png
#        - predicted_writer_green.png
#        - actual_writer_red.png
#        - contrastive_red_green_explanation.png
#        - contrastive_image_lime_analysis.txt
#
#
# IMPORTANT:
#
#   The number of patches is NOT assumed to be 16.
#
#   Different pages can have different numbers of geometric
#   patches and different numbers of retained patches.
#
# ============================================================


# ============================================================
# IMPORTS
# ============================================================

from pathlib import Path
import re

import numpy as np
import pandas as pd

from PIL import Image, ImageDraw

import torch
import torch.nn as nn
from torchvision import models

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from lime import lime_image

import matplotlib
matplotlib.use("Agg")


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

# Same LIME sample count used by the
# AlexNet contrastive pipeline.
LIME_NUM_SAMPLES = 1000

MIN_INK_RATIO = 0.015

EXPECTED_TEST_ACCURACY = 0.775

EXPECTED_INCORRECT = 9

EXPECTED_FEATURE_DIM = 1280


# ============================================================
# PROJECT PATHS
# ============================================================

# Current file:
#
# project_root/
# └── 02_DL_feature_extraction/
#     └── efficientnet_b0/
#         └── ml_pipeline_lime/
#             └── image_lime_efficientnet_contrast.py
#
# parents[0] = ml_pipeline_lime
# parents[1] = efficientnet_b0
# parents[2] = 02_DL_feature_extraction
# parents[3] = project root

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

RESULTS_DIR = (
    SCRIPT_DIR
    / "results"
    / "image_lime_contrast"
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
# PRINT HEADER
# ============================================================

print("=" * 70)

print(
    "CONTRASTIVE IMAGE LIME ERROR ANALYSIS"
)

print(
    "EFFICIENTNET-B0 + LOGISTIC REGRESSION"
)

print("=" * 70)

print(
    f"\nUsing device: {DEVICE}"
)

print(
    f"\nScript directory:"
)

print(
    SCRIPT_DIR
)

print(
    f"\nEfficientNet-B0 directory:"
)

print(
    EFFICIENTNET_ROOT
)

print(
    f"\nProject root:"
)

print(
    PROJECT_ROOT
)

print(
    f"\nFeature directory:"
)

print(
    FEATURES_DIR
)

print(
    f"\nClassifier results directory:"
)

print(
    CLASSIFIER_RESULTS_DIR
)

print(
    f"\nML dataset directory:"
)

print(
    ML_DATASET_DIR
)

print(
    f"\nResults directory:"
)

print(
    RESULTS_DIR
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
    "LOADING PAGE-LEVEL FEATURES"
)

print("=" * 70)


X_train_pages = np.load(
    CLASSIFIER_RESULTS_DIR
    / "X_train_pages.npy"
)

y_train_pages = np.load(
    CLASSIFIER_RESULTS_DIR
    / "y_train_pages.npy"
)

X_test_pages = np.load(
    CLASSIFIER_RESULTS_DIR
    / "X_test_pages.npy"
)

y_test_pages = np.load(
    CLASSIFIER_RESULTS_DIR
    / "y_test_pages.npy"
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
# FEATURE SHAPE VALIDATION
# ============================================================

if X_train_pages.shape != (
    160,
    EXPECTED_FEATURE_DIM
):

    raise ValueError(
        f"\nUnexpected X_train_pages shape.\n"
        f"Expected: "
        f"(160, {EXPECTED_FEATURE_DIM})\n"
        f"Found: "
        f"{X_train_pages.shape}"
    )


if X_test_pages.shape != (
    40,
    EXPECTED_FEATURE_DIM
):

    raise ValueError(
        f"\nUnexpected X_test_pages shape.\n"
        f"Expected: "
        f"(40, {EXPECTED_FEATURE_DIM})\n"
        f"Found: "
        f"{X_test_pages.shape}"
    )


if len(y_train_pages) != 160:

    raise ValueError(
        f"Expected 160 training labels, "
        f"found {len(y_train_pages)}"
    )


if len(y_test_pages) != 40:

    raise ValueError(
        f"Expected 40 testing labels, "
        f"found {len(y_test_pages)}"
    )


print(
    "\nPage-level feature validation PASSED."
)


# ============================================================
# LOAD PAGE METADATA
# ============================================================

print("\n" + "=" * 70)

print(
    "LOADING PAGE METADATA"
)

print("=" * 70)


test_page_metadata_path = (
    CLASSIFIER_RESULTS_DIR
    / "test_page_metadata.csv"
)


if not test_page_metadata_path.exists():

    raise FileNotFoundError(
        f"\nTest page metadata not found:\n"
        f"{test_page_metadata_path}"
    )


test_page_metadata = pd.read_csv(
    test_page_metadata_path
)


print(
    f"\nTest page metadata shape: "
    f"{test_page_metadata.shape}"
)

print(
    "Test page metadata columns:"
)

print(
    test_page_metadata.columns.tolist()
)


required_page_columns = [
    "page_name",
    "writer_id"
]


for column in required_page_columns:

    if column not in (
        test_page_metadata.columns
    ):

        raise ValueError(
            f"\nRequired page metadata "
            f"column '{column}' not found."
        )


if len(test_page_metadata) != 40:

    raise ValueError(
        f"Expected 40 test pages, "
        f"found {len(test_page_metadata)}"
    )


# ============================================================
# LOAD PATCH METADATA
# ============================================================

print("\n" + "=" * 70)

print(
    "LOADING PATCH METADATA"
)

print("=" * 70)


train_patch_metadata_path = (
    FEATURES_DIR
    / "train_patch_metadata.csv"
)

test_patch_metadata_path = (
    FEATURES_DIR
    / "test_patch_metadata.csv"
)


if not train_patch_metadata_path.exists():

    raise FileNotFoundError(
        f"\nTraining patch metadata not found:\n"
        f"{train_patch_metadata_path}"
    )


if not test_patch_metadata_path.exists():

    raise FileNotFoundError(
        f"\nTesting patch metadata not found:\n"
        f"{test_patch_metadata_path}"
    )


train_patch_metadata = pd.read_csv(
    train_patch_metadata_path
)

test_patch_metadata = pd.read_csv(
    test_patch_metadata_path
)


print(
    f"\nTraining patch metadata shape: "
    f"{train_patch_metadata.shape}"
)

print(
    f"Testing patch metadata shape: "
    f"{test_patch_metadata.shape}"
)

print(
    "\nTesting patch metadata columns:"
)

print(
    test_patch_metadata.columns.tolist()
)


# ============================================================
# NORMALIZE PATCH METADATA
# ============================================================

def normalize_patch_metadata(
    metadata
):

    metadata = metadata.copy()


    required_columns = [
        "writer_id",
        "writer",
        "page",
        "split",
        "patch_path"
    ]


    for column in required_columns:

        if column not in (
            metadata.columns
        ):

            raise ValueError(
                f"Patch metadata does not "
                f"contain '{column}'."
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
            "Could not extract patch "
            "numbers from:\n"
            f"{bad_paths}"
        )


    metadata["patch_number"] = (
        metadata["patch_number"]
        .astype(int)
    )


    return metadata


train_patch_metadata = (
    normalize_patch_metadata(
        train_patch_metadata
    )
)

test_patch_metadata = (
    normalize_patch_metadata(
        test_patch_metadata
    )
)


# ============================================================
# KEEP ONLY RETAINED TEST PATCHES
# ============================================================

if "kept" in (
    test_patch_metadata.columns
):

    test_retained_metadata = (
        test_patch_metadata[
            test_patch_metadata[
                "kept"
            ].astype(int) == 1
        ]
        .copy()
    )

else:

    # Final feature-extraction metadata
    # contains retained patches only.

    test_retained_metadata = (
        test_patch_metadata.copy()
    )


print(
    f"\nRetained test patches: "
    f"{len(test_retained_metadata)}"
)


# ============================================================
# PAGE KEY
# ============================================================

def page_key(
    writer,
    page
):

    return (
        str(writer),
        Path(str(page)).name
    )


# ============================================================
# RECONSTRUCT RETAINED PATCHES PER PAGE
# ============================================================

print("\n" + "=" * 70)

print(
    "RECONSTRUCTING RETAINED PATCHES"
)

print("=" * 70)


test_page_groups = {}


for _, row in (
    test_retained_metadata.iterrows()
):

    key = page_key(
        row["writer"],
        row["page"]
    )


    if key not in test_page_groups:

        test_page_groups[key] = []


    test_page_groups[key].append(
        int(row["patch_number"])
    )


for key in test_page_groups:

    test_page_groups[key] = sorted(
        set(
            test_page_groups[key]
        )
    )


print(
    f"Reconstructed pages from "
    f"patch metadata: "
    f"{len(test_page_groups)}"
)


# ============================================================
# MAP PAGE METADATA TO ACTUAL SOURCE PAGES
# ============================================================

def normalize_page_filename(
    page_name
):

    page_name = Path(
        str(page_name)
    ).name


    # The classifier code creates:
    #
    # writer/page_<page>
    #
    # where page may already be
    # page_1.jpg.
    #
    # This can therefore produce:
    #
    # page_page_1.jpg
    #
    # Correct it here.

    if page_name.startswith(
        "page_page_"
    ):

        page_name = page_name[
            len("page_"):
        ]


    return page_name


ordered_page_keys = []


for _, row in (
    test_page_metadata.iterrows()
):

    writer_id = int(
        row["writer_id"]
    )


    page_name = (
        normalize_page_filename(
            row["page_name"]
        )
    )


    # Find writer string from patch metadata.

    matching_rows = (
        test_patch_metadata[
            test_patch_metadata[
                "writer_id"
            ].astype(int)
            == writer_id
        ]
    )


    if matching_rows.empty:

        raise ValueError(
            f"Could not find writer "
            f"for writer_id={writer_id}"
        )


    writer = str(
        matching_rows.iloc[0][
            "writer"
        ]
    )


    key = page_key(
        writer,
        page_name
    )


    if key not in test_page_groups:

        raise ValueError(
            f"No retained patch metadata "
            f"found for page: "
            f"{writer}/{page_name}"
        )


    ordered_page_keys.append(
        key
    )


if len(ordered_page_keys) != 40:

    raise ValueError(
        "Could not reconstruct all "
        "40 test pages."
    )


print(
    "\nPage metadata order verified."
)


# ============================================================
# LOAD PRETRAINED EFFICIENTNET-B0
# ============================================================

print("\n" + "=" * 70)

print(
    "LOADING PRETRAINED EFFICIENTNET-B0"
)

print("=" * 70)


weights = (
    models.EfficientNet_B0_Weights.DEFAULT
)


efficientnet_model = (
    models.efficientnet_b0(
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

        x = self.features(
            x
        )


        x = self.avgpool(
            x
        )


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

    gray = image.convert(
        "L"
    )


    array = np.asarray(
        gray
    )


    dark_pixels = (
        array < 180
    )


    return float(
        dark_pixels.mean()
    )


def create_source_patches(
    image
):

    """
    EXACT geometry used by the
    original patch-generation pipeline.

    IMPORTANT:
        Do NOT assume 16 patches.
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
            row
            * row_height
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


            if left >= width:

                continue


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


            patches.append({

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

            })


            patch_number += 1


    return patches


# ============================================================
# VALIDATE PATCH STRUCTURE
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
    ).convert("RGB")


    geometric_patches = (
        create_source_patches(
            image
        )
    )


    geometric_patch_numbers = [

        p["patch_number"]

        for p in geometric_patches

    ]


    # --------------------------------------------------------
    # Verify geometric existence
    # --------------------------------------------------------

    for patch_number in (
        retained_patch_numbers
    ):


        if patch_number not in (
            geometric_patch_numbers
        ):

            validation_errors.append(

                f"{writer}/{page_name}: "
                f"metadata contains patch "
                f"{patch_number}, but source "
                f"geometry does not create it."

            )


    # --------------------------------------------------------
    # Verify ink-ratio retention
    # --------------------------------------------------------

    expected_retained = [

        p["patch_number"]

        for p in geometric_patches

        if p["ink_ratio"]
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

            f"Metadata retained: "
            f"{retained_patch_numbers}\n"

            f"Source retained: "
            f"{expected_retained}"

        )


    print(

        f"{writer}/{page_name}: "

        f"{len(geometric_patches)} "
        f"geometric, "

        f"{len(retained_patch_numbers)} "
        f"retained"

    )


if validation_errors:

    print(
        "\nPATCH VALIDATION FAILED\n"
    )


    for error in (
        validation_errors
    ):

        print(error)


    raise ValueError(
        "Patch validation failed."
    )


print(
    "\nPatch validation PASSED."
)


# ============================================================
# PATCH FEATURE EXTRACTION
# ============================================================

def extract_patch_features(
    patches
):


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
    ).to(DEVICE)


    with torch.no_grad():

        features = (
            feature_extractor(
                batch
            )
        )


    return (
        features
        .cpu()
        .numpy()
    )


# ============================================================
# CREATE PAGE FEATURE FROM IMAGE
# ============================================================

def create_page_feature_from_image(
    image,
    retained_patch_numbers
):


    source_patches = (
        create_source_patches(
            image
        )
    )


    patch_lookup = {

        p["patch_number"]:
            p["patch"]

        for p in source_patches

    }


    retained_patches = []


    for patch_number in (
        retained_patch_numbers
    ):


        if patch_number not in (
            patch_lookup
        ):

            raise ValueError(

                f"Patch "
                f"{patch_number} "
                f"not found."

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


    # EXACT same page-level operation
    # as the EfficientNet classifier:
    #
    # mean pooling over patch features.

    page_feature = (
        patch_features.mean(
            axis=0
        )
    )


    return page_feature


# ============================================================
# LOAD EXISTING CLASSIFICATION RESULTS
# ============================================================

print("\n" + "=" * 70)

print(
    "LOADING EXISTING CLASSIFICATION RESULTS"
)

print("=" * 70)


classification_results_path = (
    CLASSIFIER_RESULTS_DIR
    / "efficientnet_b0_classification_results.csv"
)


if not classification_results_path.exists():

    raise FileNotFoundError(

        f"\nClassification results not found:\n"
        f"{classification_results_path}"

    )


classification_results = pd.read_csv(
    classification_results_path
)


print(
    "\nClassification result columns:"
)

print(
    classification_results.columns.tolist()
)


required_result_columns = [
    "Model",
    "Classifier",
    "Train Accuracy",
    "Test Accuracy",
    "Test Precision",
    "Test Recall",
    "Test F1"
]


for column in (
    required_result_columns
):

    if column not in (
        classification_results.columns
    ):

        raise ValueError(

            f"Required classification "
            f"result column '{column}' "
            f"not found."

        )


# ============================================================
# SELECT BEST CLASSIFIER
# ============================================================

best_row = (
    classification_results
    .sort_values(
        by="Test Accuracy",
        ascending=False
    )
    .iloc[0]
)


best_classifier_name = (
    str(
        best_row["Classifier"]
    )
)


best_test_accuracy = float(
    best_row["Test Accuracy"]
)


print(
    "\nBest classifier:"
)

print(
    best_classifier_name
)


print(
    f"Best test accuracy: "
    f"{best_test_accuracy * 100:.2f}%"
)


if (
    best_classifier_name
    != "LogisticRegression"
):

    raise ValueError(

        "The current best EfficientNet "
        "classifier is not LogisticRegression.\n"

        f"Found: "
        f"{best_classifier_name}\n"

        "This script is specifically "
        "configured to reproduce the "
        "current EfficientNet-B0 "
        "LogisticRegression pipeline."

    )


if abs(
    best_test_accuracy
    - EXPECTED_TEST_ACCURACY
) > 1e-9:

    raise ValueError(

        "Unexpected LogisticRegression "
        "test accuracy.\n"

        f"Expected: "
        f"{EXPECTED_TEST_ACCURACY * 100:.2f}%\n"

        f"Found: "
        f"{best_test_accuracy * 100:.2f}%"

    )


# ============================================================
# RECREATE EXISTING CLASSIFIER
# ============================================================

print("\n" + "=" * 70)

print(
    "RECREATING EXISTING CLASSIFIER"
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
            random_state=42
        )
    )

])


print(
    "\nClassifier:"
)

print(
    "StandardScaler -> LogisticRegression"
)


classifier.fit(
    X_train_pages,
    y_train_pages
)


print(
    "Classifier fitted."
)


# ============================================================
# CLASSIFIER VERIFICATION
# ============================================================

print("\n" + "=" * 70)

print(
    "CLASSIFIER VERIFICATION"
)

print("=" * 70)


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


print(
    f"\nTrain accuracy: "
    f"{train_accuracy:.4f}"
)


print(
    f"Test accuracy: "
    f"{test_accuracy:.4f}"
)


correct_indices = np.where(
    test_predictions
    == y_test_pages
)[0]


incorrect_indices = np.where(
    test_predictions
    != y_test_pages
)[0]


print(
    f"Correct: "
    f"{len(correct_indices)} / "
    f"{len(y_test_pages)}"
)


print(
    f"Incorrect: "
    f"{len(incorrect_indices)} / "
    f"{len(y_test_pages)}"
)


# ============================================================
# STRICT VERIFICATION
# ============================================================

if abs(
    test_accuracy
    - EXPECTED_TEST_ACCURACY
) > 1e-9:

    raise ValueError(

        "Classifier test accuracy mismatch.\n"

        f"Expected: "
        f"{EXPECTED_TEST_ACCURACY * 100:.2f}%\n"

        f"Actual: "
        f"{test_accuracy * 100:.2f}%"

    )


if len(incorrect_indices) != (
    EXPECTED_INCORRECT
):

    raise ValueError(

        "Incorrect-page count mismatch.\n"

        f"Expected: "
        f"{EXPECTED_INCORRECT}\n"

        f"Actual: "
        f"{len(incorrect_indices)}"

    )


print(
    "\nClassifier verification PASSED."
)


# ============================================================
# MAP WRITER LABELS TO LIME CLASS INDICES
# ============================================================

#
# LIME labels refer to the COLUMN INDEX of
# predict_proba().
#
# LogisticRegression.classes_ gives the
# actual writer-label ordering.
#
# Therefore:
#
#     writer label -> probability column
#
# is explicitly mapped.
#

classifier_model = (
    classifier.named_steps[
        "classifier"
    ]
)


classifier_classes = (
    classifier_model.classes_
)


class_to_index = {

    label: index

    for index, label
    in enumerate(
        classifier_classes
    )

}


print(
    "\nClassifier classes:"
)

print(
    classifier_classes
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
# LIME SEGMENTATION
# ============================================================

def create_lime_segmentation(
    image,
    retained_patch_numbers
):


    source_patches = (
        create_source_patches(
            image
        )
    )


    width, height = (
        image.size
    )


    # One LIME segment per retained patch.
    #
    # All non-retained/background pixels
    # belong to one ignored segment.

    ignored_segment = (
        len(retained_patch_numbers)
    )


    segmentation = np.full(

        (
            height,
            width
        ),

        fill_value=ignored_segment,

        dtype=np.int32

    )


    patch_to_segment = {

        patch_number:
            segment_id

        for segment_id,
        patch_number in enumerate(
            retained_patch_numbers
        )

    }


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
# LIME PREDICTION FUNCTION
# ============================================================

def create_prediction_function(
    retained_patch_numbers
):


    retained_patch_numbers = list(
        retained_patch_numbers
    )


    def predict_images(
        images
    ):


        predictions = []


        for image_array in (
            images
        ):


            image = (
                Image.fromarray(
                    image_array.astype(
                        np.uint8
                    )
                )
                .convert("RGB")
            )


            page_feature = (
                create_page_feature_from_image(

                    image,

                    retained_patch_numbers

                )
            )


            probabilities = (
                classifier
                .predict_proba(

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
# CONTRASTIVE OVERLAY
# ============================================================

def create_contrastive_overlay(

    original_image,

    source_patches,

    retained_patch_numbers,

    contrastive_weights

):


    """
    Green:
        patch favors predicted writer.

    Red:
        patch favors actual writer.

    Contrastive score:

        predicted_weight
        -
        actual_weight
    """


    original = (
        original_image.convert(
            "RGBA"
        )
    )


    overlay = Image.new(

        "RGBA",

        original.size,

        (
            0,
            0,
            0,
            0
        )

    )


    patch_to_segment = {

        patch_number:
            segment_id

        for segment_id,
        patch_number in enumerate(
            retained_patch_numbers
        )

    }


    max_abs_weight = max(

        [

            abs(weight)

            for weight
            in contrastive_weights.values()

        ],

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
            contrastive_weights
            .get(
                segment_id,
                0.0
            )
        )


        if weight == 0:

            continue


        strength = min(

            abs(weight)
            / max_abs_weight,

            1.0

        )


        alpha = int(
            60 + 150 * strength
        )


        if weight > 0:

            # Predicted writer favored.

            fill = (
                0,
                255,
                0,
                alpha
            )

        else:

            # Actual writer favored.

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


    return (

        Image.alpha_composite(
            original,
            overlay
        )
        .convert("RGB")

    )


# ============================================================
# CLASS-SPECIFIC OVERLAY
# ============================================================

def create_class_overlay(

    original_image,

    source_patches,

    retained_patch_numbers,

    weights_by_segment,

    positive=True

):


    original = (
        original_image.convert(
            "RGBA"
        )
    )


    overlay = Image.new(

        "RGBA",

        original.size,

        (
            0,
            0,
            0,
            0
        )

    )


    patch_to_segment = {

        patch_number:
            segment_id

        for segment_id,
        patch_number in enumerate(
            retained_patch_numbers
        )

    }


    relevant_weights = [

        abs(weight)

        for weight
        in weights_by_segment.values()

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
            weights_by_segment
            .get(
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
            / max_abs_weight,

            1.0

        )


        alpha = int(
            60 + 150 * strength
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


    return (

        Image.alpha_composite(
            original,
            overlay
        )
        .convert("RGB")

    )


# ============================================================
# GET LIME WEIGHTS
# ============================================================

def get_lime_weights(

    explanation,

    class_index,

    number_of_retained

):


    available_labels = list(
        explanation.local_exp.keys()
    )


    if class_index not in (
        available_labels
    ):

        raise ValueError(

            f"LIME explanation for "
            f"class index {class_index} "
            f"not found.\n"

            f"Available labels: "
            f"{available_labels}"

        )


    local_exp = (
        explanation.local_exp[
            class_index
        ]
    )


    filtered = [

        (
            int(segment_id),
            float(weight)
        )

        for segment_id, weight
        in local_exp

        if int(segment_id)
        < number_of_retained

    ]


    return filtered


# ============================================================
# PROCESS ONE MISCLASSIFIED PAGE
# ============================================================

def process_misclassified_page(
    test_index
):


    actual_label = (
        y_test_pages[
            test_index
        ]
    )


    predicted_label = (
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


    print(
        "\n" + "-" * 70
    )


    print(
        f"Processing test index: "
        f"{test_index}"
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


    # --------------------------------------------------------
    # LIME probability-column indices
    # --------------------------------------------------------

    actual_class_index = (
        class_to_index[
            actual_label
        ]
    )


    predicted_class_index = (
        class_to_index[
            predicted_label
        ]
    )


    print(
        f"Actual LIME class index: "
        f"{actual_class_index}"
    )


    print(
        f"Predicted LIME class index: "
        f"{predicted_class_index}"
    )


    # --------------------------------------------------------
    # Load original page
    # --------------------------------------------------------

    if not page_path.exists():

        raise FileNotFoundError(
            f"Page image not found:\n"
            f"{page_path}"
        )


    original_image = (
        Image.open(
            page_path
        )
        .convert("RGB")
    )


    print(
        f"Image size: "
        f"{original_image.size}"
    )


    # --------------------------------------------------------
    # Retained patches
    # --------------------------------------------------------

    key = page_key(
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
    # Source patches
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
        Path(
            page_name
        ).stem
    )


    page_output_dir = (

        RESULTS_DIR
        / f"{writer}_{page_stem}"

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
        / "original_page.png"

    )


    # --------------------------------------------------------
    # Segmentation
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


    original_array = np.asarray(
        original_image
    )


    # --------------------------------------------------------
    # RUN CONTRASTIVE LIME
    # --------------------------------------------------------

    print(
        "\nRunning Contrastive Image LIME..."
    )


    explanation = (
        explainer.explain_instance(

            original_array,

            predict_images,

            labels=(

                actual_class_index,

                predicted_class_index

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

            random_seed=RANDOM_STATE

        )
    )


    # --------------------------------------------------------
    # Actual-writer explanation
    # --------------------------------------------------------

    actual_exp = (
        get_lime_weights(

            explanation,

            actual_class_index,

            len(
                retained_patch_numbers
            )

        )
    )


    # --------------------------------------------------------
    # Predicted-writer explanation
    # --------------------------------------------------------

    predicted_exp = (
        get_lime_weights(

            explanation,

            predicted_class_index,

            len(
                retained_patch_numbers
            )

        )
    )


    # --------------------------------------------------------
    # Convert to dictionaries
    # --------------------------------------------------------

    actual_weights = {

        int(segment_id):
            float(weight)

        for segment_id, weight
        in actual_exp

    }


    predicted_weights = {

        int(segment_id):
            float(weight)

        for segment_id, weight
        in predicted_exp

    }


    # --------------------------------------------------------
    # CONTRASTIVE SCORES
    # --------------------------------------------------------

    contrastive_weights = {}


    for segment_id in range(

        len(
            retained_patch_numbers
        )

    ):


        actual_weight = (
            actual_weights.get(

                segment_id,

                0.0

            )
        )


        predicted_weight = (
            predicted_weights.get(

                segment_id,

                0.0

            )
        )


        contrastive_weights[
            segment_id
        ] = (

            predicted_weight
            -
            actual_weight

        )


    # --------------------------------------------------------
    # Sort strongest effects
    # --------------------------------------------------------

    sorted_contrastive = sorted(

        contrastive_weights.items(),

        key=lambda x:
            abs(x[1]),

        reverse=True

    )


    # --------------------------------------------------------
    # Print patch results
    # --------------------------------------------------------

    print(
        "\nCONTRASTIVE PATCH WEIGHTS:"
    )


    for segment_id, contrast in (
        sorted_contrastive
    ):


        patch_number = (
            retained_patch_numbers[
                segment_id
            ]
        )


        actual_weight = (
            actual_weights.get(

                segment_id,

                0.0

            )
        )


        predicted_weight = (
            predicted_weights.get(

                segment_id,

                0.0

            )
        )


        print(

            f"Patch "
            f"{patch_number:02d}: "

            f"Actual="
            f"{actual_weight:+.6f} | "

            f"Predicted="
            f"{predicted_weight:+.6f} | "

            f"Contrast="
            f"{contrast:+.6f}"

        )


    # --------------------------------------------------------
    # Predicted writer green overlay
    # --------------------------------------------------------

    predicted_green = (
        create_class_overlay(

            original_image,

            source_patches,

            retained_patch_numbers,

            predicted_weights,

            positive=True

        )
    )


    # --------------------------------------------------------
    # Actual writer red overlay
    # --------------------------------------------------------

    actual_red = (
        create_class_overlay(

            original_image,

            source_patches,

            retained_patch_numbers,

            actual_weights,

            positive=True

        )
    )


    # --------------------------------------------------------
    # Contrastive overlay
    # --------------------------------------------------------

    contrastive_image = (
        create_contrastive_overlay(

            original_image,

            source_patches,

            retained_patch_numbers,

            contrastive_weights

        )
    )


    # --------------------------------------------------------
    # Save images
    # --------------------------------------------------------

    predicted_green.save(

        page_output_dir
        / "predicted_writer_green.png"

    )


    actual_red.save(

        page_output_dir
        / "actual_writer_red.png"

    )


    contrastive_image.save(

        page_output_dir
        / "contrastive_red_green_explanation.png"

    )


    # --------------------------------------------------------
    # Build patch summary
    # --------------------------------------------------------

    predicted_favored = []

    actual_favored = []


    for segment_id, contrast in (
        sorted_contrastive
    ):


        patch_number = (
            retained_patch_numbers[
                segment_id
            ]
        )


        if contrast > 0:

            predicted_favored.append(

                (
                    patch_number,
                    contrast
                )

            )

        elif contrast < 0:

            actual_favored.append(

                (
                    patch_number,
                    contrast
                )

            )


    # --------------------------------------------------------
    # Save text analysis
    # --------------------------------------------------------

    explanation_path = (

        page_output_dir
        / "contrastive_image_lime_analysis.txt"

    )


    with open(

        explanation_path,

        "w",

        encoding="utf-8"

    ) as f:


        f.write(
            "CONTRASTIVE IMAGE LIME ANALYSIS\n"
        )


        f.write(
            "=" * 70 + "\n\n"
        )


        f.write(

            f"Model: "
            f"EfficientNet-B0\n"

        )


        f.write(

            f"Classifier: "
            f"LogisticRegression\n"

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

            f"Actual LIME class index: "
            f"{actual_class_index}\n"

        )


        f.write(

            f"Predicted LIME class index: "
            f"{predicted_class_index}\n"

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


        # ----------------------------------------------------
        # Contrastive definition
        # ----------------------------------------------------

        f.write(
            "CONTRASTIVE DEFINITION\n"
        )


        f.write(
            "-" * 70 + "\n"
        )


        f.write(

            "Contrastive score = "
            "Predicted-writer LIME weight "
            "- Actual-writer LIME weight\n\n"

        )


        f.write(

            "Positive score: patch favors "
            "the predicted writer.\n"

        )


        f.write(

            "Negative score: patch favors "
            "the actual writer.\n\n"

        )


        # ----------------------------------------------------
        # Patch-wise results
        # ----------------------------------------------------

        f.write(
            "PATCH-WISE CONTRASTIVE RESULTS\n"
        )


        f.write(
            "-" * 70 + "\n"
        )


        for segment_id, contrast in (
            sorted_contrastive
        ):


            patch_number = (
                retained_patch_numbers[
                    segment_id
                ]
            )


            actual_weight = (
                actual_weights.get(

                    segment_id,

                    0.0

                )
            )


            predicted_weight = (
                predicted_weights.get(

                    segment_id,

                    0.0

                )
            )


            f.write(

                f"Patch "
                f"{patch_number:02d}: "

                f"Actual="
                f"{actual_weight:+.6f} | "

                f"Predicted="
                f"{predicted_weight:+.6f} | "

                f"Contrast="
                f"{contrast:+.6f}\n"

            )


        f.write("\n")


        # ----------------------------------------------------
        # Predicted favored
        # ----------------------------------------------------

        f.write(
            "PATCHES FAVORING PREDICTED WRITER\n"
        )


        f.write(
            "-" * 70 + "\n"
        )


        if predicted_favored:

            for patch_number, contrast in (
                predicted_favored
            ):

                f.write(

                    f"Patch "
                    f"{patch_number:02d}: "

                    f"Contrast="
                    f"{contrast:+.6f}\n"

                )

        else:

            f.write(

                "No patches favored "
                "the predicted writer.\n"

            )


        f.write("\n")


        # ----------------------------------------------------
        # Actual favored
        # ----------------------------------------------------

        f.write(
            "PATCHES FAVORING ACTUAL WRITER\n"
        )


        f.write(
            "-" * 70 + "\n"
        )


        if actual_favored:

            for patch_number, contrast in (
                actual_favored
            ):

                f.write(

                    f"Patch "
                    f"{patch_number:02d}: "

                    f"Contrast="
                    f"{contrast:+.6f}\n"

                )

        else:

            f.write(

                "No patches favored "
                "the actual writer.\n"

            )


        f.write("\n")


        # ----------------------------------------------------
        # Raw actual weights
        # ----------------------------------------------------

        f.write(
            "RAW ACTUAL-WRITER LIME WEIGHTS\n"
        )


        f.write(
            "-" * 70 + "\n"
        )


        for segment_id, weight in sorted(
            actual_weights.items()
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


        f.write("\n")


        # ----------------------------------------------------
        # Raw predicted weights
        # ----------------------------------------------------

        f.write(
            "RAW PREDICTED-WRITER LIME WEIGHTS\n"
        )


        f.write(
            "-" * 70 + "\n"
        )


        for segment_id, weight in sorted(
            predicted_weights.items()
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
        f"\nSaved results to:"
    )


    print(
        page_output_dir
    )


    return {

        "writer":
            writer,

        "page":
            page_name,

        "actual":
            int(actual_label),

        "predicted":
            int(predicted_label),

        "retained_patches":
            len(
                retained_patch_numbers
            ),

        "predicted_favored":
            len(
                predicted_favored
            ),

        "actual_favored":
            len(
                actual_favored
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
    "STARTING CONTRASTIVE IMAGE LIME"
)

print("=" * 70)


print(
    f"Pages to process: "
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


        processing_errors.append({

            "page":
                f"{writer}/{page_name}",

            "error":
                str(error)

        })


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)

print(
    "CONTRASTIVE IMAGE LIME COMPLETE"
)

print("=" * 70)


print(
    f"Successfully processed: "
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
    / "overall_contrastive_image_lime_summary.txt"

)


with open(

    summary_path,

    "w",

    encoding="utf-8"

) as f:


    f.write(

        "EFFICIENTNET-B0 CONTRASTIVE "
        "IMAGE LIME ERROR ANALYSIS\n"

    )


    f.write(
        "=" * 70 + "\n\n"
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
        "CONTRASTIVE DEFINITION\n"
    )


    f.write(
        "-" * 70 + "\n"
    )


    f.write(

        "Contrastive score = "
        "Predicted-writer LIME weight "
        "- Actual-writer LIME weight\n"

    )


    f.write(
        "Positive = favors predicted writer\n"
    )


    f.write(
        "Negative = favors actual writer\n\n"
    )


    # --------------------------------------------------------
    # Successful pages
    # --------------------------------------------------------

    f.write(
        "SUCCESSFULLY PROCESSED PAGES\n"
    )


    f.write(
        "-" * 70 + "\n"
    )


    for result in all_results:


        f.write(

            f"{result['writer']}/"
            f"{result['page']} | "

            f"Actual="
            f"{result['actual']} | "

            f"Predicted="
            f"{result['predicted']} | "

            f"Retained="
            f"{result['retained_patches']} | "

            f"Predicted-favored="
            f"{result['predicted_favored']} | "

            f"Actual-favored="
            f"{result['actual_favored']}\n"

        )


    f.write(
        "\nPROCESSING ERRORS\n"
    )


    f.write(
        "-" * 70 + "\n"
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
    f"\nOverall summary saved to:"
)

print(
    summary_path
)


if processing_errors:

    print(
        "\nWARNING: Some pages failed."
    )

else:

    print(
        f"\nALL {len(incorrect_indices)} "
        "MISCLASSIFIED PAGES PROCESSED "
        "SUCCESSFULLY."
    )