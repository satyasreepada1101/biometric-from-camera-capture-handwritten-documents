# ============================================================
# IMAGE LIME ERROR ANALYSIS FOR ALEXNET + RANDOM FOREST
# ============================================================
#
# Purpose:
#   1. Load finalized AlexNet page-level features
#   2. Train the same Random Forest classifier
#   3. Verify the expected 70% test accuracy
#   4. Identify the 12 misclassified test pages
#   5. Recreate patches using the EXACT geometry from
#      01_create_patches.py
#   6. Use only patches retained in test_patch_metadata.csv
#   7. Run Image LIME on each misclassified page
#   8. Generate:
#        - original_page.png
#        - lime_positive_green.png
#        - lime_negative_red.png
#        - lime_red_green_explanation.png
#        - image_lime_error_analysis.txt
#
# IMPORTANT:
#   The number of patches is NOT assumed to be 16.
#   Different pages can have different numbers of geometric
#   patches and different numbers of retained patches.
# ============================================================


# ============================================================
# IMPORTS
# ============================================================

import os
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image

import torch
import torch.nn as nn
from torchvision.models import alexnet, AlexNet_Weights

from sklearn.ensemble import RandomForestClassifier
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

EXPECTED_TEST_ACCURACY = 0.70
EXPECTED_INCORRECT = 12


# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

ALEXNET_ROOT = PROJECT_ROOT / "02_DL_feature_extraction" / "alexnet"

FEATURES_DIR = ALEXNET_ROOT / "features"
CLASSIFIER_RESULTS_DIR = ALEXNET_ROOT / "classifier_results"

ML_DATASET_DIR = PROJECT_ROOT / "ML_dataset"

ML_PIPELINE_DIR = ALEXNET_ROOT / "ml_pipeline_lime"
RESULTS_DIR = ML_PIPELINE_DIR / "results" / "image_lime"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("IMAGE LIME ERROR ANALYSIS")
print("=" * 70)

print(f"Device: {DEVICE}")
print(f"Project root: {PROJECT_ROOT}")
print(f"Results directory: {RESULTS_DIR}")


# ============================================================
# RANDOM SEEDS
# ============================================================

np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)


# ============================================================
# LOAD PAGE-LEVEL FEATURES
# ============================================================

print("\n" + "=" * 70)
print("LOADING PAGE-LEVEL FEATURES")
print("=" * 70)


X_train_pages = np.load(
    CLASSIFIER_RESULTS_DIR / "X_train_pages.npy"
)

y_train_pages = np.load(
    CLASSIFIER_RESULTS_DIR / "y_train_pages.npy"
)

X_test_pages = np.load(
    CLASSIFIER_RESULTS_DIR / "X_test_pages.npy"
)

y_test_pages = np.load(
    CLASSIFIER_RESULTS_DIR / "y_test_pages.npy"
)


print(f"X_train_pages shape: {X_train_pages.shape}")
print(f"y_train_pages shape: {y_train_pages.shape}")
print(f"X_test_pages shape: {X_test_pages.shape}")
print(f"y_test_pages shape: {y_test_pages.shape}")


# ============================================================
# LOAD PATCH METADATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING PATCH METADATA")
print("=" * 70)


train_metadata_path = (
    FEATURES_DIR / "train_patch_metadata.csv"
)

test_metadata_path = (
    FEATURES_DIR / "test_patch_metadata.csv"
)


if not train_metadata_path.exists():
    raise FileNotFoundError(
        f"Training metadata not found:\n{train_metadata_path}"
    )

if not test_metadata_path.exists():
    raise FileNotFoundError(
        f"Testing metadata not found:\n{test_metadata_path}"
    )


train_metadata = pd.read_csv(
    train_metadata_path
)

test_metadata = pd.read_csv(
    test_metadata_path
)


print(
    f"Training metadata shape: "
    f"{train_metadata.shape}"
)

print(
    f"Testing metadata shape: "
    f"{test_metadata.shape}"
)
print("\nTraining metadata columns:")
print(train_metadata.columns.tolist())

print("\nTesting metadata columns:")
print(test_metadata.columns.tolist())


# ============================================================
# NORMALIZE METADATA
# ============================================================

def normalize_metadata(df):
    """
    Normalize the finalized 5-column feature-extraction metadata.

    Expected columns:
        writer_id
        writer
        page
        split
        patch_path

    The patch number is extracted from patch_path.
    """

    df = df.copy()

    required_columns = [
        "writer_id",
        "writer",
        "page",
        "split",
        "patch_path"
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Metadata does not contain "
                f"'{column}' column."
            )

    df["writer"] = (
        df["writer"]
        .astype(str)
    )

    df["page"] = (
        df["page"]
        .astype(str)
        .apply(
            lambda x: Path(x).name
        )
    )

    df["patch_path"] = (
        df["patch_path"]
        .astype(str)
    )

    # --------------------------------------------------------
    # Extract patch number from patch filename.
    #
    # Example:
    #   page_5_patch_01.jpg
    #
    # becomes:
    #   1
    # --------------------------------------------------------

    df["patch"] = (
        df["patch_path"]
        .str.extract(
            r"_patch_(\d+)\.",
            expand=False
        )
    )

    if df["patch"].isna().any():

        bad_rows = df[
            df["patch"].isna()
        ]["patch_path"].head(10).tolist()

        raise ValueError(
            "\nCould not extract patch numbers "
            "from patch_path.\n"
            f"Example problematic paths: {bad_rows}"
        )

    df["patch"] = (
        df["patch"]
        .astype(int)
    )

    return df


train_metadata = normalize_metadata(
    train_metadata
)

test_metadata = normalize_metadata(
    test_metadata
)


# ============================================================
# KEEP ONLY RETAINED PATCHES
# ============================================================

if "kept" in test_metadata.columns:

    test_retained_metadata = test_metadata[
        test_metadata["kept"].astype(int) == 1
    ].copy()

else:

    # The feature-extraction metadata normally contains only
    # retained patches. Therefore, if "kept" is absent,
    # treat all rows as retained.
    test_retained_metadata = test_metadata.copy()


print(
    f"Retained test-patch metadata rows: "
    f"{len(test_retained_metadata)}"
)


# ============================================================
# BUILD PAGE GROUPS
# ============================================================

print("\n" + "=" * 70)
print("RECONSTRUCTING TEST PAGES")
print("=" * 70)


def page_key(writer, page):
    """
    Unique page identifier.

    Page names repeat across writers, so both writer and
    page filename are required.
    """

    return (
        str(writer),
        Path(str(page)).name
    )


test_page_groups = {}

for _, row in test_retained_metadata.iterrows():

    key = page_key(
        row["writer"],
        row["page"]
    )

    if key not in test_page_groups:
        test_page_groups[key] = []

    test_page_groups[key].append(
        int(row["patch"])
    )


# Remove duplicate patch numbers and sort them

for key in test_page_groups:

    test_page_groups[key] = sorted(
        set(test_page_groups[key])
    )


print(
    f"Number of reconstructed test pages: "
    f"{len(test_page_groups)}"
)


if len(test_page_groups) != len(y_test_pages):

    raise ValueError(
        "\nMismatch between reconstructed test pages "
        "and y_test_pages.\n"
        f"Reconstructed pages: {len(test_page_groups)}\n"
        f"y_test_pages: {len(y_test_pages)}"
    )


# ============================================================
# CHECK PAGE ORDER
# ============================================================

# Build the page order from metadata.
#
# Each page is identified by writer + page filename.
#
# The metadata ordering should correspond to the page-level
# feature arrays generated previously.

ordered_page_keys = []

for (writer, page), group in (
    test_retained_metadata.groupby(
        ["writer", "page"],
        sort=False
    )
):

    key = page_key(
        writer,
        page
    )

    if key not in ordered_page_keys:
        ordered_page_keys.append(key)


# In case groupby/order behavior differs, use the unique
# first-occurrence order directly.

ordered_page_keys = []

for _, row in test_retained_metadata.iterrows():

    key = page_key(
        row["writer"],
        row["page"]
    )

    if key not in ordered_page_keys:
        ordered_page_keys.append(key)


if len(ordered_page_keys) != len(y_test_pages):

    raise ValueError(
        "Could not reconstruct the same number of "
        "test pages as y_test_pages."
    )


print("Page metadata order reconstructed successfully.")


# ============================================================
# ALEXNET MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING ALEXNET")
print("=" * 70)


weights = AlexNet_Weights.DEFAULT

alexnet_model = alexnet(
    weights=weights
)

alexnet_model = alexnet_model.to(
    DEVICE
)

alexnet_model.eval()


# Exact preprocessing associated with the pretrained
# AlexNet weights.

transform = weights.transforms()


# ------------------------------------------------------------
# Build the same 4096-dimensional feature extractor
# used during feature extraction.
# ------------------------------------------------------------

class AlexNetFeatureExtractor(nn.Module):

    def __init__(self, model):

        super().__init__()

        self.features = model.features

        self.avgpool = model.avgpool

        self.classifier = nn.Sequential(
            *list(model.classifier)[:-1]
        )

    def forward(self, x):

        x = self.features(x)

        x = self.avgpool(x)

        x = torch.flatten(
            x,
            1
        )

        x = self.classifier(x)

        return x


feature_extractor = AlexNetFeatureExtractor(
    alexnet_model
)

feature_extractor = feature_extractor.to(
    DEVICE
)

feature_extractor.eval()


print("AlexNet loaded successfully.")
print("Feature dimension: 4096")


# ============================================================
# EXACT PATCH LOGIC FROM 01_create_patches.py
# ============================================================

def calculate_ink_ratio(image):
    """
    EXACTLY matches calculate_ink_ratio() from
    01_create_patches.py.

    Pixels below 180 are considered dark.
    """

    gray = image.convert("L")

    array = np.asarray(gray)

    dark_pixels = array < 180

    ratio = dark_pixels.mean()

    return float(ratio)


def create_source_patches(image):
    """
    EXACT patch geometry from 01_create_patches.py.

    IMPORTANT:
        Do NOT assume 16 patches.

    Patch numbering is assigned only when a geometrically
    valid patch is created.
    """

    width, height = image.size

    row_height = height // 4

    standard_patch_width = row_height

    patches = []

    patch_number = 1

    for row in range(4):

        top = row * row_height

        if row < 3:

            bottom = (
                (row + 1) * row_height
            )

        else:

            bottom = height

        for col in range(4):

            left = (
                col * standard_patch_width
            )

            if col < 3:

                right = (
                    (col + 1)
                    * standard_patch_width
                )

            else:

                right = width

            # Exact safety check from source code.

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

            ink_ratio = calculate_ink_ratio(
                patch
            )

            patches.append(
                {
                    "patch_number": patch_number,
                    "patch": patch,
                    "ink_ratio": ink_ratio,
                    "box": (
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
# VALIDATE PAGE PATCHES
# ============================================================

print("\n" + "=" * 70)
print("VALIDATING PATCH STRUCTURE")
print("=" * 70)


validation_errors = []


for key, retained_patch_numbers in test_page_groups.items():

    writer, page_name = key

    page_path = (
        ML_DATASET_DIR
        / writer
        / page_name
    )

    if not page_path.exists():

        validation_errors.append(
            f"Missing page: {page_path}"
        )

        continue

    image = Image.open(
        page_path
    ).convert("RGB")

    geometric_patches = create_source_patches(
        image
    )

    geometric_patch_numbers = [
        p["patch_number"]
        for p in geometric_patches
    ]

    # Check that all metadata retained patches actually
    # exist in the geometrically generated patch set.

    for patch_number in retained_patch_numbers:

        if patch_number not in geometric_patch_numbers:

            validation_errors.append(
                f"{writer}/{page_name}: "
                f"metadata contains patch "
                f"{patch_number}, but source geometry "
                f"does not create it."
            )

    # Check the source ink-ratio decision.

    expected_retained = [
        p["patch_number"]
        for p in geometric_patches
        if p["ink_ratio"] >= MIN_INK_RATIO
    ]

    if set(expected_retained) != set(
        retained_patch_numbers
    ):

        validation_errors.append(
            f"{writer}/{page_name}: "
            f"retained patch mismatch.\n"
            f"Metadata retained: "
            f"{retained_patch_numbers}\n"
            f"Source ink-ratio retained: "
            f"{expected_retained}"
        )

    print(
        f"{writer}/{page_name}: "
        f"{len(geometric_patches)} geometric patches, "
        f"{len(retained_patch_numbers)} retained"
    )


if validation_errors:

    print("\nPATCH VALIDATION FAILED\n")

    for error in validation_errors:
        print(error)

    raise ValueError(
        "\nPatch validation failed. "
        "Fix the mismatch before running LIME."
    )


print(
    "\nPatch validation PASSED for all test pages."
)


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_patch_features(patches):
    """
    Extract 4096-D AlexNet features from the supplied
    retained PIL patches.

    Returns:
        numpy array of shape (number_of_patches, 4096)
    """

    if len(patches) == 0:

        raise ValueError(
            "No patches were supplied for feature extraction."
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

        features = feature_extractor(
            batch
        )

    features = features.cpu().numpy()

    return features


def create_page_feature_from_image(
    image,
    retained_patch_numbers
):
    """
    Recreate the page-level feature exactly as the
    original feature-extraction pipeline:

        page
          ↓
        patches
          ↓
        retained patches
          ↓
        AlexNet 4096-D features
          ↓
        mean pooling
          ↓
        page-level 4096-D feature
    """

    source_patches = create_source_patches(
        image
    )

    patch_lookup = {
        p["patch_number"]: p["patch"]
        for p in source_patches
    }

    retained_patches = []

    for patch_number in retained_patch_numbers:

        if patch_number not in patch_lookup:

            raise ValueError(
                f"Patch {patch_number} not found "
                f"in recreated page."
            )

        retained_patches.append(
            patch_lookup[patch_number]
        )

    patch_features = extract_patch_features(
        retained_patches
    )

    page_feature = patch_features.mean(
        axis=0
    )

    return page_feature


# ============================================================
# RANDOM FOREST
# ============================================================

print("\n" + "=" * 70)
print("TRAINING RANDOM FOREST")
print("=" * 70)


rf_classifier = RandomForestClassifier(
    n_estimators=200,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

rf_classifier.fit(
    X_train_pages,
    y_train_pages
)


# ============================================================
# VERIFY RANDOM FOREST
# ============================================================

train_predictions = rf_classifier.predict(
    X_train_pages
)

test_predictions = rf_classifier.predict(
    X_test_pages
)


train_accuracy = accuracy_score(
    y_train_pages,
    train_predictions
)

test_accuracy = accuracy_score(
    y_test_pages,
    test_predictions
)


correct_indices = np.where(
    test_predictions == y_test_pages
)[0]

incorrect_indices = np.where(
    test_predictions != y_test_pages
)[0]


print(
    f"\nRandom Forest Train Accuracy: "
    f"{train_accuracy * 100:.2f}%"
)

print(
    f"Random Forest Test Accuracy: "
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


# Strict verification

if abs(
    test_accuracy - EXPECTED_TEST_ACCURACY
) > 1e-9:

    raise ValueError(
        "\nRandom Forest verification FAILED.\n"
        f"Expected test accuracy: "
        f"{EXPECTED_TEST_ACCURACY * 100:.2f}%\n"
        f"Actual test accuracy: "
        f"{test_accuracy * 100:.2f}%"
    )


if len(incorrect_indices) != EXPECTED_INCORRECT:

    raise ValueError(
        "\nIncorrect-page count verification FAILED.\n"
        f"Expected: {EXPECTED_INCORRECT}\n"
        f"Actual: {len(incorrect_indices)}"
    )


print(
    "\nRandom Forest verification PASSED."
)


# ============================================================
# LIME EXPLAINER
# ============================================================

explainer = lime_image.LimeImageExplainer(
    verbose=False
)


# ============================================================
# CREATE LIME SEGMENTATION
# ============================================================

def create_lime_segmentation(
    image,
    retained_patch_numbers
):
    """
    Create a segmentation map where each RETAINED patch
    receives one LIME segment.

    Pixels belonging to non-retained regions receive a
    separate ignored segment.

    Segment IDs:
        0 ... K-1 = retained patches
        K         = ignored/non-retained pixels

    This allows the number of LIME regions to vary by page.
    """

    source_patches = create_source_patches(
        image
    )

    width, height = image.size

    segmentation = np.full(
        (height, width),
        fill_value=len(retained_patch_numbers),
        dtype=np.int32
    )

    retained_patch_numbers = list(
        retained_patch_numbers
    )

    patch_to_segment = {}

    for segment_id, patch_number in enumerate(
        retained_patch_numbers
    ):

        patch_to_segment[
            patch_number
        ] = segment_id

    for patch_info in source_patches:

        patch_number = patch_info[
            "patch_number"
        ]

        if patch_number not in patch_to_segment:
            continue

        segment_id = patch_to_segment[
            patch_number
        ]

        left, top, right, bottom = (
            patch_info["box"]
        )

        segmentation[
            top:bottom,
            left:right
        ] = segment_id

    return segmentation


# ============================================================
# CREATE PREDICTION FUNCTION FOR ONE PAGE
# ============================================================

def create_prediction_function(
    retained_patch_numbers
):
    """
    Create a LIME prediction function for one page.

    The same retained patch numbers are used for every
    perturbed version of that page.
    """

    retained_patch_numbers = list(
        retained_patch_numbers
    )

    def predict_images(images):

        predictions = []

        for image_array in images:

            image = Image.fromarray(
                image_array.astype(
                    np.uint8
                )
            ).convert("RGB")

            page_feature = (
                create_page_feature_from_image(
                    image,
                    retained_patch_numbers
                )
            )

            probabilities = (
                rf_classifier.predict_proba(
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
# VISUALIZATION HELPERS
# ============================================================

def create_region_overlay(
    original_image,
    source_patches,
    retained_patch_numbers,
    local_exp,
    positive=True
):
    """
    Create a colored overlay.

    Positive LIME weights:
        green

    Negative LIME weights:
        red
    """

    original = original_image.convert(
        "RGBA"
    )

    overlay = Image.new(
        "RGBA",
        original.size,
        (0, 0, 0, 0)
    )

    # Map patch number -> LIME segment ID

    patch_to_segment = {
        patch_number: segment_id
        for segment_id, patch_number
        in enumerate(
            retained_patch_numbers
        )
    }

    # Convert LIME output into a dictionary

    weight_by_segment = {
        int(segment_id): float(weight)
        for segment_id, weight
        in local_exp
    }

    max_abs_weight = max(
        [
            abs(weight)
            for segment_id, weight
            in local_exp
            if int(segment_id)
            < len(retained_patch_numbers)
        ],
        default=1.0
    )

    if max_abs_weight == 0:
        max_abs_weight = 1.0

    from PIL import ImageDraw

    draw = ImageDraw.Draw(
        overlay,
        "RGBA"
    )

    for patch_info in source_patches:

        patch_number = patch_info[
            "patch_number"
        ]

        if patch_number not in patch_to_segment:
            continue

        segment_id = patch_to_segment[
            patch_number
        ]

        weight = weight_by_segment.get(
            segment_id,
            0.0
        )

        if positive and weight <= 0:
            continue

        if not positive and weight >= 0:
            continue

        strength = min(
            abs(weight) / max_abs_weight,
            1.0
        )

        # Keep the overlay visible but not completely opaque.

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

    return Image.alpha_composite(
        original,
        overlay
    ).convert("RGB")


def create_combined_overlay(
    original_image,
    source_patches,
    retained_patch_numbers,
    local_exp
):
    """
    Create a single image showing:
        green = positive
        red   = negative
    """

    original = original_image.convert(
        "RGBA"
    )

    overlay = Image.new(
        "RGBA",
        original.size,
        (0, 0, 0, 0)
    )

    patch_to_segment = {
        patch_number: segment_id
        for segment_id, patch_number
        in enumerate(
            retained_patch_numbers
        )
    }

    weight_by_segment = {
        int(segment_id): float(weight)
        for segment_id, weight
        in local_exp
    }

    relevant_weights = [
        abs(weight)
        for segment_id, weight
        in local_exp
        if int(segment_id)
        < len(retained_patch_numbers)
    ]

    max_abs_weight = max(
        relevant_weights,
        default=1.0
    )

    if max_abs_weight == 0:
        max_abs_weight = 1.0

    from PIL import ImageDraw

    draw = ImageDraw.Draw(
        overlay,
        "RGBA"
    )

    for patch_info in source_patches:

        patch_number = patch_info[
            "patch_number"
        ]

        if patch_number not in patch_to_segment:
            continue

        segment_id = patch_to_segment[
            patch_number
        ]

        weight = weight_by_segment.get(
            segment_id,
            0.0
        )

        if weight == 0:
            continue

        strength = min(
            abs(weight) / max_abs_weight,
            1.0
        )

        alpha = int(
            60 + 150 * strength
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
    ).convert("RGB")


# ============================================================
# PROCESS ONE MISCLASSIFIED PAGE
# ============================================================

def process_misclassified_page(
    test_index
):

    actual_label = int(
        y_test_pages[test_index]
    )

    predicted_label = int(
        test_predictions[test_index]
    )

    writer, page_name = (
        ordered_page_keys[test_index]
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
        f"Page: {writer}/{page_name}"
    )

    print(
        f"Actual writer: {actual_label}"
    )

    print(
        f"Predicted writer: {predicted_label}"
    )

    print(
        f"Original page: {page_path}"
    )


    # --------------------------------------------------------
    # Load original page
    # --------------------------------------------------------

    original_image = Image.open(
        page_path
    ).convert("RGB")


    print(
        f"Original image size: "
        f"{original_image.size}"
    )


    # --------------------------------------------------------
    # Get exact retained patch numbers
    # --------------------------------------------------------

    key = page_key(
        writer,
        page_name
    )

    retained_patch_numbers = (
        test_page_groups[key]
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
    # Recreate exact source patches
    # --------------------------------------------------------

    source_patches = create_source_patches(
        original_image
    )

    print(
        f"Geometric patches: "
        f"{len(source_patches)}"
    )


    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    page_stem = Path(
        page_name
    ).stem

    page_output_dir = (
        RESULTS_DIR
        / f"{writer}_{page_stem}"
    )

    page_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # --------------------------------------------------------
    # Save original image
    # --------------------------------------------------------

    original_image.save(
        page_output_dir
        / "original_page.png"
    )


    # --------------------------------------------------------
    # Create LIME segmentation
    # --------------------------------------------------------

    segmentation = create_lime_segmentation(
        original_image,
        retained_patch_numbers
    )


    # --------------------------------------------------------
    # Create prediction function
    # --------------------------------------------------------

    predict_images = (
        create_prediction_function(
            retained_patch_numbers
        )
    )


    # --------------------------------------------------------
    # Convert image to NumPy
    # --------------------------------------------------------

    original_array = np.asarray(
        original_image
    )


    # --------------------------------------------------------
    # Run LIME
    # --------------------------------------------------------

    print(
        "Running Image LIME..."
    )

    explanation = (
        explainer.explain_instance(
            original_array,
            predict_images,
            labels=(predicted_label,),
            top_labels=None,
            hide_color=0,
            num_features=len(
                retained_patch_numbers
            ),
            num_samples=LIME_NUM_SAMPLES,
            segmentation_fn=lambda image: segmentation,
            random_seed=RANDOM_STATE
        )
    )


    # --------------------------------------------------------
    # Find correct local explanation key
    # --------------------------------------------------------

    available_labels = list(
        explanation.local_exp.keys()
    )

    explanation_key = None

    for key_value in available_labels:

        if int(key_value) == int(
            predicted_label
        ):

            explanation_key = key_value

            break


    if explanation_key is None:

        raise ValueError(
            "\nCould not find LIME explanation "
            f"for predicted label "
            f"{predicted_label}.\n"
            f"Available labels: "
            f"{available_labels}"
        )


    local_exp = (
        explanation.local_exp[
            explanation_key
        ]
    )


    # --------------------------------------------------------
    # Remove ignored/background segment
    # --------------------------------------------------------

    number_of_retained = len(
        retained_patch_numbers
    )

    filtered_local_exp = [
        (
            int(segment_id),
            float(weight)
        )
        for segment_id, weight
        in local_exp
        if int(segment_id)
        < number_of_retained
    ]


    # Sort strongest absolute effects first

    filtered_local_exp.sort(
        key=lambda x: abs(x[1]),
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
            f"  Patch {patch_number:02d}: "
            f"{weight:+.6f}"
        )


    # --------------------------------------------------------
    # Create positive / negative images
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
        / "lime_positive_green.png"
    )

    negative_image.save(
        page_output_dir
        / "lime_negative_red.png"
    )

    combined_image.save(
        page_output_dir
        / "lime_red_green_explanation.png"
    )


    # --------------------------------------------------------
    # Calculate summary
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
    # Save text explanation
    # --------------------------------------------------------

    explanation_file = (
        page_output_dir
        / "image_lime_error_analysis.txt"
    )


    with open(
        explanation_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "IMAGE LIME ERROR ANALYSIS\n"
        )

        f.write(
            "=" * 60 + "\n\n"
        )

        f.write(
            f"Page: {writer}/{page_name}\n"
        )

        f.write(
            f"Actual writer: {actual_label}\n"
        )

        f.write(
            f"Predicted writer: {predicted_label}\n"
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
            "-" * 60 + "\n"
        )

        if positive_patches:

            for patch_number, weight in (
                positive_patches
            ):

                f.write(
                    f"Patch {patch_number:02d}: "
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
            "-" * 60 + "\n"
        )

        if negative_patches:

            for patch_number, weight in (
                negative_patches
            ):

                f.write(
                    f"Patch {patch_number:02d}: "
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
            "-" * 60 + "\n"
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
                f"Patch {patch_number:02d}: "
                f"{weight:+.6f}\n"
            )


    print(
        f"\nSaved results to:\n"
        f"{page_output_dir}"
    )

    return {
        "writer": writer,
        "page": page_name,
        "actual": actual_label,
        "predicted": predicted_label,
        "retained_patches": len(
            retained_patch_numbers
        ),
        "positive_count": len(
            positive_patches
        ),
        "negative_count": len(
            negative_patches
        ),
        "output_dir": str(
            page_output_dir
        )
    }


# ============================================================
# PROCESS ALL MISCLASSIFIED PAGES
# ============================================================

print("\n" + "=" * 70)
print("STARTING LIME ERROR ANALYSIS")
print("=" * 70)

print(
    f"Pages to process: "
    f"{len(incorrect_indices)}"
)


all_results = []

processing_errors = []


for counter, test_index in enumerate(
    incorrect_indices,
    start=1
):

    try:

        result = process_misclassified_page(
            test_index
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
            f"Page: {writer}/{page_name}"
        )

        print(
            f"Error: {error}"
        )

        processing_errors.append(
            {
                "page": f"{writer}/{page_name}",
                "error": str(error)
            }
        )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("IMAGE LIME COMPLETE")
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


# ------------------------------------------------------------
# Save overall summary
# ------------------------------------------------------------

summary_path = (
    RESULTS_DIR
    / "overall_image_lime_summary.txt"
)


with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "ALEXNET IMAGE LIME ERROR ANALYSIS\n"
    )

    f.write(
        "=" * 70 + "\n\n"
    )

    f.write(
        f"Random Forest train accuracy: "
        f"{train_accuracy * 100:.2f}%\n"
    )

    f.write(
        f"Random Forest test accuracy: "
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
        "-" * 70 + "\n"
    )

    for result in all_results:

        f.write(
            f"{result['writer']}/"
            f"{result['page']} | "
            f"Actual={result['actual']} | "
            f"Predicted={result['predicted']} | "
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
        "-" * 70 + "\n"
    )

    if processing_errors:

        for error in processing_errors:

            f.write(
                f"{error['page']}\n"
            )

            f.write(
                f"Error: {error['error']}\n\n"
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
        "\nALL 12 MISCLASSIFIED PAGES "
        "PROCESSED SUCCESSFULLY."
    )