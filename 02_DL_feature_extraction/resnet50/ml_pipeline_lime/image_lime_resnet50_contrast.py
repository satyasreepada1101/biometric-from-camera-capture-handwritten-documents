# ============================================================
# CONTRASTIVE IMAGE LIME ERROR ANALYSIS FOR RESNET50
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
# Actual Writer vs Predicted Writer
#      ↓
# Contrastive Image LIME
#
# Contrastive score:
#
#     Predicted-writer LIME weight
#     -
#     Actual-writer LIME weight
#
# Positive = favors predicted writer
# Negative = favors actual writer
#
# Only misclassified pages are processed.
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

FEATURES_DIR = (
    RESNET50_ROOT / "features"
)

CLASSIFIER_RESULTS_DIR = (
    RESNET50_ROOT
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
# HEADER
# ============================================================

print("=" * 70)
print(
    "RESNET50 CONTRASTIVE IMAGE LIME"
)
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
# SEEDS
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
# LOAD PAGE FEATURES
# ============================================================

print("\n" + "=" * 70)
print(
    "LOADING FINALIZED PAGE-LEVEL FEATURES"
)
print("=" * 70)


X_train_pages = np.load(
    CLASSIFIER_RESULTS_DIR
    / "X_train_page.npy"
)

y_train_pages = np.load(
    CLASSIFIER_RESULTS_DIR
    / "y_train_page.npy"
)

X_test_pages = np.load(
    CLASSIFIER_RESULTS_DIR
    / "X_test_page.npy"
)

y_test_pages = np.load(
    CLASSIFIER_RESULTS_DIR
    / "y_test_page.npy"
)


print(
    "\nTraining feature shape:",
    X_train_pages.shape
)

print(
    "Testing feature shape:",
    X_test_pages.shape
)


if X_train_pages.shape[1] != (
    EXPECTED_FEATURE_DIM
):

    raise ValueError(
        "Unexpected ResNet50 feature "
        "dimension."
    )


# ============================================================
# LOAD PATCH METADATA
# ============================================================

test_patch_metadata = pd.read_csv(
    FEATURES_DIR
    / "test_patch_metadata.csv"
)


required_columns = [
    "writer_id",
    "writer",
    "page",
    "split",
    "patch_path"
]


for column in required_columns:

    if column not in (
        test_patch_metadata.columns
    ):

        raise ValueError(
            f"Missing metadata column: "
            f"{column}"
        )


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
    test_patch_metadata[
        "patch_path"
    ]
    .astype(str)
    .str.extract(
        r"_patch_(\d+)\.",
        expand=False
    )
)


if test_patch_metadata["patch"].isna().any():

    raise ValueError(
        "Could not extract patch numbers."
    )


test_patch_metadata["patch"] = (
    test_patch_metadata["patch"]
    .astype(int)
)


if "kept" in (
    test_patch_metadata.columns
):

    test_patch_metadata = (
        test_patch_metadata[
            test_patch_metadata[
                "kept"
            ].astype(int) == 1
        ].copy()
    )


# ============================================================
# PAGE → PATCH MAPPING
# ============================================================

test_page_groups = {}

page_to_writer = {}

page_to_name = {}

ordered_page_ids = []


for _, row in (
    test_patch_metadata.iterrows()
):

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

    if page_id not in (
        test_page_groups
    ):

        test_page_groups[
            page_id
        ] = []

        ordered_page_ids.append(
            page_id
        )

    test_page_groups[
        page_id
    ].append(
        int(row["patch"])
    )

    page_to_writer[
        page_id
    ] = writer

    page_to_name[
        page_id
    ] = page


for page_id in test_page_groups:

    test_page_groups[
        page_id
    ] = sorted(
        set(
            test_page_groups[
                page_id
            ]
        )
    )


if len(ordered_page_ids) != (
    len(y_test_pages)
):

    raise ValueError(
        "Page metadata count does not "
        "match y_test_pages."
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

    direct_path = (
        writer_dir
        / page_name
    )

    if direct_path.is_file():

        return direct_path

    if writer_dir.exists():

        target = (
            page_name.lower()
        )

        for candidate in writer_dir.rglob("*"):

            if (
                candidate.is_file()
                and
                candidate.name.lower()
                == target
            ):

                return candidate

    if ML_DATASET_DIR.exists():

        target_writer = (
            writer.lower()
        )

        target_page = (
            page_name.lower()
        )

        for candidate in (
            ML_DATASET_DIR.rglob("*")
        ):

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

    if page_name.lower().startswith(
        "page_page_"
    ):

        cleaned_name = (
            "page_"
            + page_name[
                len("page_page_"):]
        )

        cleaned_path = (
            writer_dir
            / cleaned_name
        )

        if cleaned_path.is_file():

            return cleaned_path

    raise FileNotFoundError(
        "\nCould not find original page "
        "image.\n"
        f"Writer: {writer}\n"
        f"Page: {page_name}\n"
        f"Dataset: {ML_DATASET_DIR}"
    )


# ============================================================
# LOAD RESNET50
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
# FEATURE EXTRACTOR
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


# ============================================================
# PATCH GENERATION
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

    return float(
        (array < 180).mean()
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

        bottom = (
            (row + 1) * row_height
            if row < 3
            else height
        )

        for col in range(4):

            left = (
                col
                * standard_patch_width
            )

            right = (
                (col + 1)
                * standard_patch_width
                if col < 3
                else width
            )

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

            patches.append(
                {
                    "patch_number":
                        patch_number,

                    "patch":
                        patch,

                    "ink_ratio":
                        calculate_ink_ratio(
                            patch
                        ),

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
# FEATURE EXTRACTION
# ============================================================

def extract_patch_features(
    patches
):

    tensors = [
        transform(patch)
        for patch in patches
    ]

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


def create_page_feature_from_image(
    image,
    retained_patch_numbers
):

    source_patches = (
        create_source_patches(
            image
        )
    )

    lookup = {
        item["patch_number"]:
            item["patch"]
        for item in source_patches
    }

    retained_patches = [
        lookup[number]
        for number
        in retained_patch_numbers
    ]

    patch_features = (
        extract_patch_features(
            retained_patches
        )
    )

    return patch_features.mean(
        axis=0
    )


# ============================================================
# CLASSIFIERS
# ============================================================

def build_classifiers():

    return {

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


# ============================================================
# LOAD EXISTING RESULTS
# ============================================================

classification_results = pd.read_csv(
    CLASSIFIER_RESULTS_DIR
    / "classifier_results.csv"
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


print("\n" + "=" * 70)
print("BEST CLASSIFIER")
print("=" * 70)

print(
    f"\nBest classifier: "
    f"{best_classifier_name}"
)

print(
    f"Test accuracy: "
    f"{float(best_row['Test Accuracy']):.4f}"
)


# ============================================================
# FIT BEST CLASSIFIER
# ============================================================

classifiers = (
    build_classifiers()
)


classifier = classifiers[
    best_classifier_name
]


classifier.fit(
    X_train_pages,
    y_train_pages
)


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


incorrect_indices = np.where(
    test_predictions
    != y_test_pages
)[0]


print(
    f"\nTrain accuracy: "
    f"{train_accuracy:.4f}"
)

print(
    f"Test accuracy: "
    f"{test_accuracy:.4f}"
)

print(
    f"Misclassified pages: "
    f"{len(incorrect_indices)} / "
    f"{len(y_test_pages)}"
)


# ============================================================
# LIME
# ============================================================

explainer = (
    lime_image.LimeImageExplainer(
        verbose=False
    )
)


# ============================================================
# SEGMENTATION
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

    mapping = {
        patch_number:
            segment_id
        for segment_id, patch_number
        in enumerate(
            retained_patch_numbers
        )
    }

    for patch in source_patches:

        number = (
            patch["patch_number"]
        )

        if number not in mapping:
            continue

        segment_id = (
            mapping[number]
        )

        left, top, right, bottom = (
            patch["box"]
        )

        segmentation[
            top:bottom,
            left:right
        ] = segment_id

    return segmentation


# ============================================================
# PROCESS MISCLASSIFIED PAGE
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
        page_to_name[
            page_id
        ]
    )

    page_path = find_page_image(
        writer,
        page_name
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

    page_output_dir = (
        RESULTS_DIR
        / f"{writer}_{Path(page_name).stem}"
    )

    page_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    original_image.save(
        page_output_dir
        / "original_page.png"
    )

    segmentation = (
        create_lime_segmentation(
            original_image,
            retained_patch_numbers
        )
    )


    # ========================================================
    # LIME PREDICTION FUNCTION
    # ========================================================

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


    # ========================================================
    # RUN LIME FOR ACTUAL + PREDICTED
    # ========================================================

    print("\n" + "-" * 70)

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
        f"Retained patches: "
        f"{retained_patch_numbers}"
    )

    print(
        "\nRunning Contrastive Image LIME..."
    )


    original_array = np.asarray(
        original_image
    )


    explanation = (
        explainer.explain_instance(
            original_array,
            predict_images,

            labels=(
                actual_label,
                predicted_label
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


    # ========================================================
    # GET LIME CLASS INDICES
    # ========================================================

    class_to_index = {
        int(class_label): index
        for index, class_label
        in enumerate(
            classifier.classes_
        )
    }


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


    # ========================================================
    # GET ACTUAL / PREDICTED WEIGHTS
    # ========================================================

    actual_weights = dict(
        explanation.local_exp[
            actual_class_index
        ]
    )

    predicted_weights = dict(
        explanation.local_exp[
            predicted_class_index
        ]
    )


    # ========================================================
    # CONTRASTIVE SCORE
    # ========================================================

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


    # ========================================================
    # OVERLAYS
    # ========================================================

    predicted_layer = Image.new(
        "RGBA",
        original_image.size,
        (0, 0, 0, 0)
    )

    actual_layer = Image.new(
        "RGBA",
        original_image.size,
        (0, 0, 0, 0)
    )

    contrastive_layer = Image.new(
        "RGBA",
        original_image.size,
        (0, 0, 0, 0)
    )


    predicted_draw = ImageDraw.Draw(
        predicted_layer
    )

    actual_draw = ImageDraw.Draw(
        actual_layer
    )

    contrastive_draw = ImageDraw.Draw(
        contrastive_layer
    )


    max_abs_contrast = max(
        [
            abs(value)
            for value
            in contrastive_weights.values()
        ],
        default=1.0
    )


    if max_abs_contrast == 0:

        max_abs_contrast = 1.0


    patch_to_segment = {
        patch_number:
            segment_id
        for segment_id, patch_number
        in enumerate(
            retained_patch_numbers
        )
    }


    for patch in source_patches:

        patch_number = (
            patch["patch_number"]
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

        contrast = (
            contrastive_weights[
                segment_id
            ]
        )

        left, top, right, bottom = (
            patch["box"]
        )

        rectangle = [
            left,
            top,
            right - 1,
            bottom - 1
        ]


        # ----------------------------------------------------
        # Predicted writer
        # ----------------------------------------------------

        if predicted_weight > 0:

            strength = min(
                abs(predicted_weight)
                / max(
                    abs(
                        predicted_weight
                    ),
                    1e-12
                ),
                1.0
            )

            alpha = int(
                60 + 150 * strength
            )

            predicted_draw.rectangle(
                rectangle,
                fill=(
                    0,
                    255,
                    0,
                    alpha
                ),
                outline=(
                    255,
                    255,
                    255,
                    180
                ),
                width=3
            )


        # ----------------------------------------------------
        # Actual writer
        # ----------------------------------------------------

        if actual_weight > 0:

            strength = min(
                abs(actual_weight)
                / max(
                    abs(
                        actual_weight
                    ),
                    1e-12
                ),
                1.0
            )

            alpha = int(
                60 + 150 * strength
            )

            actual_draw.rectangle(
                rectangle,
                fill=(
                    255,
                    0,
                    0,
                    alpha
                ),
                outline=(
                    255,
                    255,
                    255,
                    180
                ),
                width=3
            )


        # ----------------------------------------------------
        # Contrastive overlay
        # ----------------------------------------------------

        if contrast == 0:

            continue

        strength = min(
            abs(contrast)
            / max_abs_contrast,
            1.0
        )

        alpha = int(
            60 + 150 * strength
        )

        if contrast > 0:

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

        contrastive_draw.rectangle(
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


    predicted_overlay = (
        Image.alpha_composite(
            original_image.convert(
                "RGBA"
            ),
            predicted_layer
        ).convert("RGB")
    )

    actual_overlay = (
        Image.alpha_composite(
            original_image.convert(
                "RGBA"
            ),
            actual_layer
        ).convert("RGB")
    )

    contrastive_overlay = (
        Image.alpha_composite(
            original_image.convert(
                "RGBA"
            ),
            contrastive_layer
        ).convert("RGB")
    )


    predicted_overlay.save(
        page_output_dir
        / "predicted_writer_green.png"
    )

    actual_overlay.save(
        page_output_dir
        / "actual_writer_red.png"
    )

    contrastive_overlay.save(
        page_output_dir
        / "contrastive_red_green_explanation.png"
    )


    # ========================================================
    # SAVE TEXT ANALYSIS
    # ========================================================

    sorted_contrastive = sorted(
        contrastive_weights.items(),
        key=lambda item:
            abs(item[1]),
        reverse=True
    )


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
            "RESNET50 CONTRASTIVE "
            "IMAGE LIME ANALYSIS\n"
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
            "CONTRASTIVE DEFINITION\n"
        )

        f.write(
            "-" * 70
            + "\n"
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
            "PATCH-WISE CONTRASTIVE RESULTS\n"
        )

        f.write(
            "-" * 70
            + "\n"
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
                f"Actual={actual_weight:+.6f} | "
                f"Predicted={predicted_weight:+.6f} | "
                f"Contrast={contrast:+.6f}\n"
            )

        f.write(
            "\nPATCHES FAVORING "
            "PREDICTED WRITER\n"
        )

        f.write(
            "-" * 70
            + "\n"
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
                "None\n"
            )

        f.write(
            "\nPATCHES FAVORING "
            "ACTUAL WRITER\n"
        )

        f.write(
            "-" * 70
            + "\n"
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
                "None\n"
            )


    print(
        f"\nSaved results to:\n"
        f"{page_output_dir}"
    )

    return {
        "page":
            f"{writer}/{page_name}",

        "actual":
            actual_label,

        "predicted":
            predicted_label,

        "retained_patches":
            len(retained_patch_numbers),

        "predicted_favored":
            len(predicted_favored),

        "actual_favored":
            len(actual_favored)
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
    / "overall_contrastive_image_lime_summary.txt"
)


with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "RESNET50 CONTRASTIVE "
        "IMAGE LIME ERROR ANALYSIS\n"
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
        "CONTRASTIVE DEFINITION\n"
    )

    f.write(
        "-" * 70
        + "\n"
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
        "-" * 70
        + "\n"
    )

    for result in all_results:

        f.write(
            f"{result['page']} | "
            f"Actual={result['actual']} | "
            f"Predicted={result['predicted']} | "
            f"Retained={result['retained_patches']} | "
            f"Predicted-favored="
            f"{result['predicted_favored']} | "
            f"Actual-favored="
            f"{result['actual_favored']}\n"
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
    "CONTRASTIVE IMAGE LIME COMPLETE"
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