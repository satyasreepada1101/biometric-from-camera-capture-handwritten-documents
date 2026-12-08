# ============================================================
# CONTRASTIVE IMAGE LIME ERROR ANALYSIS
# ALEXNET + RANDOM FOREST
# ============================================================
#
# Purpose:
#   1. Load finalized AlexNet page-level features
#   2. Train the same Random Forest classifier
#   3. Verify the expected 70% test accuracy
#   4. Identify the 12 misclassified test pages
#   5. Recreate patches using the EXACT geometry from
#      01_create_patches.py
#   6. Use only retained patches from test_patch_metadata.csv
#   7. Run LIME for BOTH:
#          - actual writer
#          - predicted writer
#   8. Compute contrastive patch importance:
#
#        contrastive_score =
#            predicted_writer_weight
#            - actual_writer_weight
#
#   9. Generate:
#        - original_page.png
#        - predicted_writer_green.png
#        - actual_writer_red.png
#        - contrastive_red_green_explanation.png
#        - contrastive_image_lime_analysis.txt
#
# IMPORTANT:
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

import numpy as np
import pandas as pd

from PIL import Image, ImageDraw

import torch
import torch.nn as nn
from torchvision.models import alexnet, AlexNet_Weights

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from lime import lime_image

import matplotlib
matplotlib.use("Agg")


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

LIME_NUM_SAMPLES = 1000

MIN_INK_RATIO = 0.015

EXPECTED_TEST_ACCURACY = 0.70
EXPECTED_INCORRECT = 12


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

ALEXNET_ROOT = (
    PROJECT_ROOT
    / "02_DL_feature_extraction"
    / "alexnet"
)

FEATURES_DIR = (
    ALEXNET_ROOT / "features"
)

CLASSIFIER_RESULTS_DIR = (
    ALEXNET_ROOT / "classifier_results"
)

ML_DATASET_DIR = (
    PROJECT_ROOT / "ML_dataset"
)

ML_PIPELINE_DIR = (
    ALEXNET_ROOT / "ml_pipeline_lime"
)

# IMPORTANT:
# This is DIFFERENT from regular Image LIME.

RESULTS_DIR = (
    ML_PIPELINE_DIR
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

print("=" * 70)
print("CONTRASTIVE IMAGE LIME ERROR ANALYSIS")
print("=" * 70)

print(f"Device: {DEVICE}")
print(f"Project root: {PROJECT_ROOT}")
print(f"Results directory: {RESULTS_DIR}")


# ============================================================
# RANDOM SEEDS
# ============================================================

np.random.seed(RANDOM_STATE)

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
print("LOADING PAGE-LEVEL FEATURES")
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
    f"X_train_pages shape: "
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
# LOAD PATCH METADATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING PATCH METADATA")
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
        f"Training metadata not found:\n"
        f"{train_metadata_path}"
    )


if not test_metadata_path.exists():

    raise FileNotFoundError(
        f"Testing metadata not found:\n"
        f"{test_metadata_path}"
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

print(
    "\nTesting metadata columns:"
)

print(
    test_metadata.columns.tolist()
)


# ============================================================
# NORMALIZE METADATA
# ============================================================

def normalize_metadata(df):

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

    # Example:
    #
    # page_5_patch_01.jpg
    #
    # becomes:
    #
    # patch = 1

    df["patch"] = (
        df["patch_path"]
        .str.extract(
            r"_patch_(\d+)\.",
            expand=False
        )
    )

    if df["patch"].isna().any():

        bad_paths = (
            df[
                df["patch"].isna()
            ]["patch_path"]
            .head(10)
            .tolist()
        )

        raise ValueError(
            "Could not extract patch numbers.\n"
            f"Problematic paths: {bad_paths}"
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
# RETAINED TEST PATCHES
# ============================================================

if "kept" in test_metadata.columns:

    test_retained_metadata = (
        test_metadata[
            test_metadata["kept"].astype(int) == 1
        ]
        .copy()
    )

else:

    # Final feature-extraction metadata contains
    # retained patches only.

    test_retained_metadata = (
        test_metadata.copy()
    )


print(
    f"Retained test patches: "
    f"{len(test_retained_metadata)}"
)


# ============================================================
# PAGE GROUPING
# ============================================================

print("\n" + "=" * 70)
print("RECONSTRUCTING TEST PAGES")
print("=" * 70)


def page_key(writer, page):

    return (
        str(writer),
        Path(str(page)).name
    )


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
        int(row["patch"])
    )


# Remove duplicates and sort

for key in test_page_groups:

    test_page_groups[key] = sorted(
        set(test_page_groups[key])
    )


print(
    f"Reconstructed test pages: "
    f"{len(test_page_groups)}"
)


if len(test_page_groups) != len(
    y_test_pages
):

    raise ValueError(
        "Mismatch between reconstructed "
        "test pages and y_test_pages.\n"
        f"Reconstructed: "
        f"{len(test_page_groups)}\n"
        f"Expected: "
        f"{len(y_test_pages)}"
    )


# ============================================================
# PRESERVE PAGE ORDER
# ============================================================

ordered_page_keys = []


for _, row in (
    test_retained_metadata.iterrows()
):

    key = page_key(
        row["writer"],
        row["page"]
    )

    if key not in ordered_page_keys:

        ordered_page_keys.append(
            key
        )


if len(ordered_page_keys) != len(
    y_test_pages
):

    raise ValueError(
        "Could not reconstruct the same "
        "number of test pages."
    )


print(
    "Page metadata order reconstructed successfully."
)


# ============================================================
# LOAD ALEXNET
# ============================================================

print("\n" + "=" * 70)
print("LOADING ALEXNET")
print("=" * 70)


weights = AlexNet_Weights.DEFAULT

alexnet_model = alexnet(
    weights=weights
)

alexnet_model = (
    alexnet_model.to(DEVICE)
)

alexnet_model.eval()


# Exact preprocessing used by
# pretrained AlexNet.

transform = weights.transforms()


# ============================================================
# ALEXNET FEATURE EXTRACTOR
# ============================================================

class AlexNetFeatureExtractor(
    nn.Module
):

    def __init__(self, model):

        super().__init__()

        self.features = (
            model.features
        )

        self.avgpool = (
            model.avgpool
        )

        self.classifier = (
            nn.Sequential(
                *list(
                    model.classifier
                )[:-1]
            )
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


feature_extractor = (
    AlexNetFeatureExtractor(
        alexnet_model
    )
)

feature_extractor = (
    feature_extractor.to(DEVICE)
)

feature_extractor.eval()


print(
    "AlexNet loaded successfully."
)

print(
    "Feature dimension: 4096"
)


# ============================================================
# EXACT PATCH FUNCTIONS
# ============================================================

def calculate_ink_ratio(image):

    gray = image.convert("L")

    array = np.asarray(
        gray
    )

    dark_pixels = (
        array < 180
    )

    return float(
        dark_pixels.mean()
    )


def create_source_patches(image):
    """
    EXACT geometry used by the original
    patch-generation pipeline.

    The number of patches is NOT assumed
    to be 16.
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
# VALIDATE PATCH STRUCTURE
# ============================================================

print("\n" + "=" * 70)
print("VALIDATING PATCH STRUCTURE")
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
            f"Missing page: {page_path}"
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


    # Verify metadata patches exist
    # geometrically.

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


    # Verify retained-patch decision.

    expected_retained = [

        p["patch_number"]

        for p in geometric_patches

        if p["ink_ratio"]
        >= MIN_INK_RATIO

    ]


    if set(expected_retained) != set(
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

    for error in validation_errors:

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
# PAGE FEATURE RECREATION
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
                f"Patch {patch_number} "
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


    # EXACT same page-level operation:
    # mean pooling over patch features.

    page_feature = (
        patch_features.mean(
            axis=0
        )
    )


    return page_feature


# ============================================================
# RANDOM FOREST
# ============================================================

print("\n" + "=" * 70)
print("TRAINING RANDOM FOREST")
print("=" * 70)


rf_classifier = (
    RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
)


rf_classifier.fit(
    X_train_pages,
    y_train_pages
)


# ============================================================
# RANDOM FOREST PREDICTIONS
# ============================================================

train_predictions = (
    rf_classifier.predict(
        X_train_pages
    )
)

test_predictions = (
    rf_classifier.predict(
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
    == y_test_pages
)[0]


incorrect_indices = np.where(
    test_predictions
    != y_test_pages
)[0]


print(
    f"Train accuracy: "
    f"{train_accuracy * 100:.2f}%"
)

print(
    f"Test accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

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
        "Random Forest accuracy mismatch.\n"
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
    "\nRandom Forest verification PASSED."
)


# ============================================================
# IMPORTANT:
# MAP WRITER LABELS TO CLASS INDICES
# ============================================================
#
# LIME's labels refer to the COLUMN INDEX of the
# classifier probability output.
#
# Random Forest predict_proba() returns probabilities
# in the order of rf_classifier.classes_.
#
# Therefore we explicitly map:
#
#     writer label -> probability column index
#
# This makes the contrastive explanation robust even if
# writer IDs are 1-based rather than 0-based.
# ============================================================

rf_classes = (
    rf_classifier.classes_
)


class_to_index = {

    label: index

    for index, label
    in enumerate(rf_classes)

}


print(
    "\nRandom Forest classes:"
)

print(
    rf_classes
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


    # One segment per retained patch.
    #
    # Last segment is ignored/background.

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


        for image_array in images:

            image = (
                Image.fromarray(
                    image_array.astype(
                        np.uint8
                    )
                ).convert("RGB")
            )


            page_feature = (
                create_page_feature_from_image(
                    image,
                    retained_patch_numbers
                )
            )


            probabilities = (
                rf_classifier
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

        predicted_weight - actual_weight
    """


    original = (
        original_image.convert(
            "RGBA"
        )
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

            # Positive contrastive score:
            # predicted writer is favored.

            fill = (
                0,
                255,
                0,
                alpha
            )

        else:

            # Negative contrastive score:
            # actual writer is favored.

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
# PREDICTED-WRITER OVERLAY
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
        (0, 0, 0, 0)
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
# FIND LIME EXPLANATION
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


    print("\n" + "-" * 70)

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
    # Get probability-column indices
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

    original_image = (
        Image.open(
            page_path
        ).convert("RGB")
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
        Path(page_name).stem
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
    # Save original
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
    #
    # IMPORTANT:
    #
    # Both actual and predicted class indices
    # are requested in the SAME LIME explanation.
    #
    # Therefore the same perturbed images are used
    # for both class explanations.
    #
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
    # Get actual-writer LIME weights
    # --------------------------------------------------------

    actual_exp = (
        get_lime_weights(
            explanation,
            actual_class_index,
            len(retained_patch_numbers)
        )
    )


    # --------------------------------------------------------
    # Get predicted-writer LIME weights
    # --------------------------------------------------------

    predicted_exp = (
        get_lime_weights(
            explanation,
            predicted_class_index,
            len(retained_patch_numbers)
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
    #
    # Positive:
    #     predicted writer favored
    #
    # Negative:
    #     actual writer favored
    #
    # --------------------------------------------------------

    contrastive_weights = {}


    for segment_id in range(
        len(retained_patch_numbers)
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
            - actual_weight
        )


    # --------------------------------------------------------
    # Sort strongest contrastive effects
    # --------------------------------------------------------

    sorted_contrastive = sorted(

        contrastive_weights.items(),

        key=lambda x:
            abs(x[1]),

        reverse=True

    )


    # --------------------------------------------------------
    # Print results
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

            f"Patch {patch_number:02d}: "

            f"Actual={actual_weight:+.6f} | "

            f"Predicted="
            f"{predicted_weight:+.6f} | "

            f"Contrast="
            f"{contrast:+.6f}"

        )


    # --------------------------------------------------------
    # Create predicted-writer positive overlay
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
    # Create actual-writer positive overlay
    #
    # We display actual-writer supporting regions in RED
    # because red represents evidence favoring the actual
    # writer in the contrastive visualization.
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
    # Create contrastive overlay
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
    # Save text explanation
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


        f.write(
            "\n"
        )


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


        f.write(
            "\n"
        )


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


        f.write(
            "\n"
        )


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


        f.write(
            "\n"
        )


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
        f"\nSaved results to:\n"
        f"{page_output_dir}"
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
            len(retained_patch_numbers),

        "predicted_favored":
            len(predicted_favored),

        "actual_favored":
            len(actual_favored),

        "output_dir":
            str(page_output_dir)

    }


# ============================================================
# PROCESS ALL MISCLASSIFIED PAGES
# ============================================================

print("\n" + "=" * 70)
print("STARTING CONTRASTIVE IMAGE LIME")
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
            f"Error: {error}"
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
print("CONTRASTIVE IMAGE LIME COMPLETE")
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
        "ALEXNET CONTRASTIVE IMAGE LIME "
        "ERROR ANALYSIS\n"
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