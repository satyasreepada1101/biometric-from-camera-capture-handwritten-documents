# ============================================================
# IMAGE LIME ERROR ANALYSIS FOR RESNET50
# ============================================================
#
# Pipeline:
#
# Original Page
#      ↓
# Exact 4 x 4 Patch Geometry
#      ↓
# Retained Patches
#      ↓
# ResNet50 Feature Extraction (2048-D)
#      ↓
# Mean Pooling
#      ↓
# Best Existing Classical ML Classifier
#      ↓
# Prediction
#      ↓
# Image LIME
#
# This script:
#   1. Loads finalized ResNet50 page-level features
#   2. Loads the EXISTING classifier results
#   3. Selects the best classifier
#   4. Re-fits that classifier using the finalized features
#   5. Verifies predictions
#   6. Identifies misclassified pages
#   7. Recreates exact patch geometry
#   8. Recreates retained patches
#   9. Runs Image LIME on every misclassified page
#
# IMPORTANT:
#   - No CNN training is performed.
#   - ResNet50 weights are frozen.
#   - Number of patches is NOT assumed to be 16.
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
from torchvision import models

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score

from lime import lime_image


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

LIME_NUM_SAMPLES = 1000

MIN_INK_RATIO = 0.015

EXPECTED_FEATURE_DIM = 2048


# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

RESNET50_ROOT = SCRIPT_DIR.parent

PROJECT_ROOT = RESNET50_ROOT.parents[1]

FEATURES_DIR = RESNET50_ROOT / "features"

CLASSIFIER_RESULTS_DIR = (
    RESNET50_ROOT / "classifier_results"
)

ML_DATASET_DIR = PROJECT_ROOT / "ML_dataset"

RESULTS_DIR = (
    SCRIPT_DIR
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
# PRINT HEADER
# ============================================================

print("=" * 70)
print("RESNET50 IMAGE LIME ERROR ANALYSIS")
print("=" * 70)

print(
    f"\nScript directory:\n"
    f"{SCRIPT_DIR}"
)

print(
    f"\nResNet50 directory:\n"
    f"{RESNET50_ROOT}"
)

print(
    f"\nProject root:\n"
    f"{PROJECT_ROOT}"
)

print(
    f"\nFeature directory:\n"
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

print(
    f"\nDevice:\n"
    f"{DEVICE}"
)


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
print("LOADING FINALIZED PAGE-LEVEL FEATURES")
print("=" * 70)


X_train_path = (
    CLASSIFIER_RESULTS_DIR
    / "X_train_page.npy"
)

y_train_path = (
    CLASSIFIER_RESULTS_DIR
    / "y_train_page.npy"
)

X_test_path = (
    CLASSIFIER_RESULTS_DIR
    / "X_test_page.npy"
)

y_test_path = (
    CLASSIFIER_RESULTS_DIR
    / "y_test_page.npy"
)


required_files = [
    X_train_path,
    y_train_path,
    X_test_path,
    y_test_path
]


for file_path in required_files:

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
    "\nTraining feature shape:",
    X_train_pages.shape
)

print(
    "Training label shape:",
    y_train_pages.shape
)

print(
    "Testing feature shape:",
    X_test_pages.shape
)

print(
    "Testing label shape:",
    y_test_pages.shape
)


# ============================================================
# VALIDATE FEATURE DIMENSION
# ============================================================

if X_train_pages.shape[1] != EXPECTED_FEATURE_DIM:

    raise ValueError(
        f"\nExpected {EXPECTED_FEATURE_DIM} "
        f"features but found "
        f"{X_train_pages.shape[1]}"
    )


if X_test_pages.shape[1] != EXPECTED_FEATURE_DIM:

    raise ValueError(
        f"\nExpected {EXPECTED_FEATURE_DIM} "
        f"features but found "
        f"{X_test_pages.shape[1]}"
    )


# ============================================================
# LOAD PAGE METADATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING PAGE METADATA")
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
    "\nTest page metadata shape:",
    test_page_metadata.shape
)

print(
    "Metadata columns:",
    test_page_metadata.columns.tolist()
)


if len(test_page_metadata) != len(
    y_test_pages
):

    raise ValueError(
        "\nTest page metadata count does "
        "not match test features."
    )


# ============================================================
# LOAD PATCH METADATA
# ============================================================

test_patch_metadata_path = (
    FEATURES_DIR
    / "test_patch_metadata.csv"
)


if not test_patch_metadata_path.exists():

    raise FileNotFoundError(
        f"\nTest patch metadata not found:\n"
        f"{test_patch_metadata_path}"
    )


test_patch_metadata = pd.read_csv(
    test_patch_metadata_path
)


print(
    "\nTest patch metadata shape:",
    test_patch_metadata.shape
)

print(
    "Patch metadata columns:",
    test_patch_metadata.columns.tolist()
)


# ============================================================
# VALIDATE PATCH METADATA
# ============================================================

required_patch_columns = [
    "writer_id",
    "writer",
    "page",
    "split",
    "patch_path"
]


for column in required_patch_columns:

    if column not in test_patch_metadata.columns:

        raise ValueError(
            f"\nMissing required patch metadata "
            f"column: {column}"
        )


# ============================================================
# EXTRACT PATCH NUMBER
# ============================================================

test_patch_metadata = (
    test_patch_metadata.copy()
)


test_patch_metadata["writer"] = (
    test_patch_metadata["writer"]
    .astype(str)
)


test_patch_metadata["page"] = (
    test_patch_metadata["page"]
    .astype(str)
    .apply(
        lambda x: Path(x).name
    )
)


test_patch_metadata["patch"] = (
    test_patch_metadata["patch_path"]
    .astype(str)
    .str.extract(
        r"_patch_(\d+)\.",
        expand=False
    )
)


if test_patch_metadata["patch"].isna().any():

    raise ValueError(
        "\nCould not extract patch numbers "
        "from patch metadata."
    )


test_patch_metadata["patch"] = (
    test_patch_metadata["patch"]
    .astype(int)
)


# ============================================================
# KEEP RETAINED PATCHES
# ============================================================

if "kept" in test_patch_metadata.columns:

    test_patch_metadata = (
        test_patch_metadata[
            test_patch_metadata["kept"].astype(int)
            == 1
        ].copy()
    )


print(
    "\nRetained test patch rows:",
    len(test_patch_metadata)
)


# ============================================================
# BUILD PAGE → PATCH MAPPING
# ============================================================

test_page_groups = {}

page_to_writer = {}

page_to_original_name = {}


for _, row in test_patch_metadata.iterrows():

    writer = str(
        row["writer"]
    )

    page = Path(
        str(row["page"])
    ).name

    page_id = (
        writer
        + "_page_"
        + page
    )

    if page_id not in test_page_groups:

        test_page_groups[page_id] = []

    test_page_groups[page_id].append(
        int(row["patch"])
    )

    page_to_writer[page_id] = writer

    page_to_original_name[page_id] = page


for page_id in test_page_groups:

    test_page_groups[page_id] = sorted(
        set(
            test_page_groups[page_id]
        )
    )


print(
    "\nReconstructed test pages:",
    len(test_page_groups)
)


if len(test_page_groups) != len(
    y_test_pages
):

    raise ValueError(
        "\nNumber of reconstructed pages "
        "does not match y_test_pages."
    )


# ============================================================
# RECONSTRUCT PAGE ORDER
# ============================================================

ordered_page_ids = []

for _, row in test_patch_metadata.iterrows():

    writer = str(
        row["writer"]
    )

    page = Path(
        str(row["page"])
    ).name

    page_id = (
        writer
        + "_page_"
        + page
    )

    if page_id not in ordered_page_ids:

        ordered_page_ids.append(
            page_id
        )


if len(ordered_page_ids) != len(
    y_test_pages
):

    raise ValueError(
        "\nPage order reconstruction failed."
    )


print(
    "Page metadata order reconstructed."
)


# ============================================================
# ORIGINAL IMAGE LOOKUP
# ============================================================

def find_page_image(
    writer,
    page_name
):

    writer = str(
        writer
    ).strip()

    page_name = Path(
        str(page_name).strip()
    ).name

    writer_dir = (
        ML_DATASET_DIR
        / writer
    )

    # --------------------------------------------------------
    # Direct expected path
    # --------------------------------------------------------

    direct_path = (
        writer_dir
        / page_name
    )

    if direct_path.is_file():

        return direct_path

    # --------------------------------------------------------
    # Case-insensitive search
    # --------------------------------------------------------

    if writer_dir.exists():

        target_name = (
            page_name.lower()
        )

        for candidate in writer_dir.rglob("*"):

            if (
                candidate.is_file()
                and
                candidate.name.lower()
                == target_name
            ):

                return candidate

    # --------------------------------------------------------
    # Search whole ML_dataset
    # --------------------------------------------------------

    if ML_DATASET_DIR.exists():

        target_writer = (
            writer.lower()
        )

        target_page = (
            page_name.lower()
        )

        for candidate in ML_DATASET_DIR.rglob("*"):

            if not candidate.is_file():
                continue

            if (
                candidate.name.lower()
                != target_page
            ):
                continue

            if (
                candidate.parent.name.lower()
                == target_writer
            ):

                return candidate

    # --------------------------------------------------------
    # Handle page_page_ duplication
    # --------------------------------------------------------

    if page_name.lower().startswith(
        "page_page_"
    ):

        cleaned_name = (
            "page_"
            + page_name[len("page_page_"):]
        )

        cleaned_path = (
            writer_dir
            / cleaned_name
        )

        if cleaned_path.is_file():

            return cleaned_path

    raise FileNotFoundError(
        "\nCould not find original page image.\n"
        f"Writer: {writer}\n"
        f"Page: {page_name}\n"
        f"Dataset: {ML_DATASET_DIR}"
    )


# ============================================================
# LOAD PRETRAINED RESNET50
# ============================================================

print("\n" + "=" * 70)
print("LOADING PRETRAINED RESNET50")
print("=" * 70)


weights = (
    models.ResNet50_Weights.DEFAULT
)


resnet50 = models.resnet50(
    weights=weights
)


resnet50 = resnet50.to(
    DEVICE
)

resnet50.eval()


transform = (
    weights.transforms()
)


# ============================================================
# RESNET50 FEATURE EXTRACTOR
# ============================================================

class ResNet50FeatureExtractor(
    nn.Module
):

    def __init__(
        self,
        model
    ):

        super().__init__()

        self.conv1 = model.conv1

        self.bn1 = model.bn1

        self.relu = model.relu

        self.maxpool = model.maxpool

        self.layer1 = model.layer1

        self.layer2 = model.layer2

        self.layer3 = model.layer3

        self.layer4 = model.layer4

        self.avgpool = model.avgpool


    def forward(
        self,
        x
    ):

        x = self.conv1(x)

        x = self.bn1(x)

        x = self.relu(x)

        x = self.maxpool(x)

        x = self.layer1(x)

        x = self.layer2(x)

        x = self.layer3(x)

        x = self.layer4(x)

        x = self.avgpool(x)

        x = torch.flatten(
            x,
            1
        )

        return x


feature_extractor = (
    ResNet50FeatureExtractor(
        resnet50
    )
)


feature_extractor = (
    feature_extractor.to(
        DEVICE
    )
)

feature_extractor.eval()


print(
    "ResNet50 loaded successfully."
)

print(
    "Feature dimension: 2048"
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
# EXTRACT RESNET FEATURES FROM PATCHES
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

        tensors.append(
            transform(
                patch
            )
        )

    batch = torch.stack(
        tensors
    ).to(
        DEVICE
    )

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
# PAGE FEATURE FROM IMAGE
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
        item["patch_number"]:
            item["patch"]
        for item in source_patches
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
                "not found."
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
# CLASSIFIERS
# ============================================================

def build_classifiers():

    classifiers = {

        "SVM_RBF":
            Pipeline([
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        C=10,
                        gamma="scale",
                        probability=True
                    )
                )
            ]),

        "SVM_LINEAR":
            Pipeline([
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "classifier",
                    SVC(
                        kernel="linear",
                        C=1,
                        probability=True
                    )
                )
            ]),

        "KNN_3":
            Pipeline([
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "classifier",
                    KNeighborsClassifier(
                        n_neighbors=3
                    )
                )
            ]),

        "KNN_5":
            Pipeline([
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "classifier",
                    KNeighborsClassifier(
                        n_neighbors=5
                    )
                )
            ]),

        "RANDOM_FOREST":
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=-1
            ),

        "LOGISTIC_REGRESSION":
            Pipeline([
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
            ]),

        "NAIVE_BAYES":
            GaussianNB(),

        "DECISION_TREE":
            DecisionTreeClassifier(
                max_depth=20,
                random_state=42
            ),

        "MLP":
            Pipeline([
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "classifier",
                    MLPClassifier(
                        hidden_layer_sizes=(128,),
                        max_iter=1000,
                        random_state=42
                    )
                )
            ]),

        "ADABOOST":
            AdaBoostClassifier(
                n_estimators=200,
                learning_rate=0.5,
                random_state=42
            ),

        "XGBOOST":
            XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                eval_metric="mlogloss"
            )
    }

    return classifiers


# ============================================================
# LOAD EXISTING CLASSIFICATION RESULTS
# ============================================================

print("\n" + "=" * 70)
print("LOADING EXISTING CLASSIFICATION RESULTS")
print("=" * 70)


classification_results_path = (
    CLASSIFIER_RESULTS_DIR
    / "classifier_results.csv"
)


if not classification_results_path.exists():

    raise FileNotFoundError(
        "\nClassification results not found:\n"
        f"{classification_results_path}"
    )


classification_results = (
    pd.read_csv(
        classification_results_path
    )
)


print(
    "\nClassification result columns:",
    classification_results.columns.tolist()
)


if "Classifier" not in (
    classification_results.columns
):

    raise ValueError(
        "Classification results do not "
        "contain 'Classifier'."
    )


if "Test Accuracy" not in (
    classification_results.columns
):

    raise ValueError(
        "Classification results do not "
        "contain 'Test Accuracy'."
    )


best_row = (
    classification_results
    .sort_values(
        "Test Accuracy",
        ascending=False
    )
    .iloc[0]
)


best_classifier_name = str(
    best_row["Classifier"]
)


best_accuracy = float(
    best_row["Test Accuracy"]
)


print(
    "\nBest classifier:",
    best_classifier_name
)

print(
    f"Test accuracy: "
    f"{best_accuracy:.4f}"
)


# ============================================================
# FIT BEST CLASSIFIER
# ============================================================

classifiers = (
    build_classifiers()
)


if best_classifier_name not in (
    classifiers
):

    raise ValueError(
        f"Unsupported classifier "
        f"from results file: "
        f"{best_classifier_name}"
    )


classifier = classifiers[
    best_classifier_name
]


print(
    "\nFitting best classifier..."
)


classifier.fit(
    X_train_pages,
    y_train_pages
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


print("\n" + "=" * 70)
print("CLASSIFIER VERIFICATION")
print("=" * 70)

print(
    f"\nTrain accuracy: "
    f"{train_accuracy:.4f}"
)

print(
    f"Test accuracy: "
    f"{test_accuracy:.4f}"
)

print(
    f"Correct: "
    f"{np.sum(test_predictions == y_test_pages)} "
    f"/ {len(y_test_pages)}"
)

print(
    f"Incorrect: "
    f"{np.sum(test_predictions != y_test_pages)} "
    f"/ {len(y_test_pages)}"
)


# ============================================================
# FIND MISCLASSIFIED PAGES
# ============================================================

incorrect_indices = np.where(
    test_predictions
    != y_test_pages
)[0]


print(
    "\nNumber of misclassified pages:",
    len(incorrect_indices)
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

    patch_to_segment = {
        patch_number:
            segment_id
        for segment_id, patch_number
        in enumerate(
            retained_patch_numbers
        )
    }

    for patch_info in source_patches:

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
# PROCESS ONE PAGE
# ============================================================

def process_page(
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

    page_id = (
        ordered_page_ids[
            test_index
        ]
    )

    writer = (
        page_to_writer[
            page_id
        ]
    )

    page_name = (
        page_to_original_name[
            page_id
        ]
    )

    page_path = find_page_image(
        writer,
        page_name
    )

    print(
        "\n" + "-" * 70
    )

    print(
        f"PROCESSING PAGE "
        f"{test_index + 1}"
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
        f"Original image: "
        f"{page_path}"
    )

    original_image = (
        Image.open(
            page_path
        ).convert("RGB")
    )

    retained_patch_numbers = (
        test_page_groups[
            page_id
        ]
    )

    source_patches = (
        create_source_patches(
            original_image
        )
    )

    print(
        f"Image size: "
        f"{original_image.size}"
    )

    print(
        f"Geometric patches: "
        f"{len(source_patches)}"
    )

    print(
        f"Retained patches: "
        f"{len(retained_patch_numbers)}"
    )

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    page_output_dir = (
        RESULTS_DIR
        / f"{writer}_{Path(page_name).stem}"
    )

    page_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Original page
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

    # --------------------------------------------------------
    # Run LIME
    # --------------------------------------------------------

    print(
        "\nRunning Image LIME..."
    )

    original_array = np.asarray(
        original_image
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
            num_samples=LIME_NUM_SAMPLES,
            segmentation_fn=(
                lambda image:
                    segmentation
            ),
            random_seed=RANDOM_STATE
        )
    )

    # --------------------------------------------------------
    # Get correct local explanation
    # --------------------------------------------------------

    available_labels = list(
        explanation.local_exp.keys()
    )

    explanation_key = None

    for label in available_labels:

        if int(label) == int(
            predicted_label
        ):

            explanation_key = label

            break

    if explanation_key is None:

        raise ValueError(
            "\nCould not find LIME "
            "explanation for predicted "
            f"label {predicted_label}.\n"
            f"Available labels: "
            f"{available_labels}"
        )

    local_exp = (
        explanation.local_exp[
            explanation_key
        ]
    )

    # --------------------------------------------------------
    # Save overlays
    # --------------------------------------------------------

    weight_by_segment = {
        int(segment):
            float(weight)
        for segment, weight
        in local_exp
    }

    relevant_weights = [
        abs(weight)
        for segment, weight
        in local_exp
        if int(segment)
        < len(
            retained_patch_numbers
        )
    ]

    max_weight = max(
        relevant_weights,
        default=1.0
    )

    if max_weight == 0:
        max_weight = 1.0

    positive_overlay = (
        original_image
        .convert("RGBA")
    )

    negative_overlay = (
        original_image
        .convert("RGBA")
    )

    combined_overlay = (
        original_image
        .convert("RGBA")
    )

    positive_layer = Image.new(
        "RGBA",
        original_image.size,
        (0, 0, 0, 0)
    )

    negative_layer = Image.new(
        "RGBA",
        original_image.size,
        (0, 0, 0, 0)
    )

    combined_layer = Image.new(
        "RGBA",
        original_image.size,
        (0, 0, 0, 0)
    )

    positive_draw = ImageDraw.Draw(
        positive_layer
    )

    negative_draw = ImageDraw.Draw(
        negative_layer
    )

    combined_draw = ImageDraw.Draw(
        combined_layer
    )

    patch_to_segment = {
        patch_number:
            segment_id
        for segment_id, patch_number
        in enumerate(
            retained_patch_numbers
        )
    }

    for patch_info in source_patches:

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
            abs(weight) / max_weight,
            1.0
        )

        alpha = int(
            60 + 150 * strength
        )

        left, top, right, bottom = (
            patch_info["box"]
        )

        rectangle = [
            left,
            top,
            right - 1,
            bottom - 1
        ]

        if weight > 0:

            fill = (
                0,
                255,
                0,
                alpha
            )

            positive_draw.rectangle(
                rectangle,
                fill=fill,
                outline=(
                    255,
                    255,
                    255,
                    180
                ),
                width=3
            )

            combined_draw.rectangle(
                rectangle,
                fill=fill,
                outline=(
                    255,
                    255,
                    255,
                    180
                ),
                width=3
            )

        else:

            fill = (
                255,
                0,
                0,
                alpha
            )

            negative_draw.rectangle(
                rectangle,
                fill=fill,
                outline=(
                    255,
                    255,
                    255,
                    180
                ),
                width=3
            )

            combined_draw.rectangle(
                rectangle,
                fill=fill,
                outline=(
                    255,
                    255,
                    255,
                    180
                ),
                width=3
            )

    positive_overlay = (
        Image.alpha_composite(
            positive_overlay,
            positive_layer
        ).convert("RGB")
    )

    negative_overlay = (
        Image.alpha_composite(
            negative_overlay,
            negative_layer
        ).convert("RGB")
    )

    combined_overlay = (
        Image.alpha_composite(
            combined_overlay,
            combined_layer
        ).convert("RGB")
    )

    positive_overlay.save(
        page_output_dir
        / "lime_positive_green.png"
    )

    negative_overlay.save(
        page_output_dir
        / "lime_negative_red.png"
    )

    combined_overlay.save(
        page_output_dir
        / "lime_red_green_explanation.png"
    )

    # --------------------------------------------------------
    # Save text analysis
    # --------------------------------------------------------

    sorted_exp = sorted(
        local_exp,
        key=lambda x:
            abs(float(x[1])),
        reverse=True
    )

    text_path = (
        page_output_dir
        / "image_lime_error_analysis.txt"
    )

    with open(
        text_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "RESNET50 IMAGE LIME "
            "ERROR ANALYSIS\n"
        )

        f.write(
            "=" * 70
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
            f"{best_classifier_name}\n"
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
            "REGION CONTRIBUTIONS\n"
        )

        f.write(
            "-" * 70
            + "\n"
        )

        for segment_id, weight in (
            sorted_exp
        ):

            segment_id = int(
                segment_id
            )

            if segment_id >= len(
                retained_patch_numbers
            ):
                continue

            patch_number = (
                retained_patch_numbers[
                    segment_id
                ]
            )

            if weight > 0:

                interpretation = (
                    "Supports predicted writer"
                )

            else:

                interpretation = (
                    "Opposes predicted writer"
                )

            f.write(
                f"Patch "
                f"{patch_number:02d}: "
                f"{weight:+.6f} | "
                f"{interpretation}\n"
            )

    print(
        "\nSaved results to:"
    )

    print(
        page_output_dir
    )

    return {
        "page": (
            f"{writer}/{page_name}"
        ),
        "actual": actual_label,
        "predicted": predicted_label,
        "retained_patches":
            len(retained_patch_numbers)
    }


# ============================================================
# PROCESS ALL MISCLASSIFIED PAGES
# ============================================================

print("\n" + "=" * 70)
print("STARTING IMAGE LIME")
print("=" * 70)

print(
    f"Pages to process: "
    f"{len(incorrect_indices)}"
)


all_results = []

processing_errors = []


for test_index in incorrect_indices:

    try:

        result = process_page(
            test_index
        )

        all_results.append(
            result
        )

    except Exception as error:

        page_id = (
            ordered_page_ids[
                test_index
            ]
        )

        print(
            "\nPROCESSING ERROR"
        )

        print(
            f"Page: {page_id}"
        )

        print(
            f"Error: {error}"
        )

        processing_errors.append(
            {
                "page": page_id,
                "error": str(error)
            }
        )


# ============================================================
# OVERALL SUMMARY
# ============================================================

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
        "RESNET50 IMAGE LIME "
        "ERROR ANALYSIS\n"
    )

    f.write(
        "=" * 70
        + "\n\n"
    )

    f.write(
        f"Best classifier: "
        f"{best_classifier_name}\n"
    )

    f.write(
        f"Test accuracy: "
        f"{test_accuracy * 100:.2f}%\n"
    )

    f.write(
        f"Correct pages: "
        f"{len(y_test_pages) - len(incorrect_indices)} "
        f"/ {len(y_test_pages)}\n"
    )

    f.write(
        f"Incorrect pages: "
        f"{len(incorrect_indices)} "
        f"/ {len(y_test_pages)}\n\n"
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
            f"{result['page']} | "
            f"Actual={result['actual']} | "
            f"Predicted={result['predicted']} | "
            f"Retained={result['retained_patches']}\n"
        )

    f.write(
        "\nPROCESSING ERRORS\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )

    if processing_errors:

        for error in processing_errors:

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
    "\n" + "=" * 70
)

print(
    "IMAGE LIME COMPLETE"
)

print(
    "=" * 70
)

print(
    f"Successfully processed: "
    f"{len(all_results)} / "
    f"{len(incorrect_indices)}"
)

print(
    f"Processing errors: "
    f"{len(processing_errors)}"
)

print(
    f"\nOverall summary saved to:\n"
    f"{summary_path}"
)