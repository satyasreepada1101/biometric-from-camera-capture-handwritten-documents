# ============================================================
# IMAGE LIME FOR MOBILENETV2
# ============================================================
#
# Pipeline:
#
# Original Page
#      ↓
# 4 x 4 Image Regions
#      ↓
# MobileNetV2 Feature Extraction (1280-D)
#      ↓
# Mean Pooling
#      ↓
# Best Classical ML Classifier
#      ↓
# Prediction
#      ↓
# Image LIME
#
# This script uses the FINALIZED MobileNetV2 feature
# extraction and classification pipeline.
#
# IMPORTANT:
#   MobileNetV2 is NOT trained here.
#   Only the pretrained MobileNetV2 weights are used
#   to recreate the page features for LIME perturbations.
#
# ============================================================


from pathlib import Path
import re

import numpy as np
import pandas as pd

from PIL import Image

import torch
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

from lime.lime_image import LimeImageExplainer

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR = Path(
    __file__
).resolve().parent

MOBILENET_DIR = (
    SCRIPT_DIR.parent
)

PROJECT_ROOT = (
    MOBILENET_DIR.parents[1]
)

FEATURE_DIR = (
    MOBILENET_DIR /
    "features"
)

CLASSIFIER_RESULTS_DIR = (
    MOBILENET_DIR /
    "classifier_results"
)

ML_DATASET_DIR = (
    PROJECT_ROOT /
    "ML_dataset"
)

RESULTS_DIR = (
    SCRIPT_DIR /
    "results" /
    "image_lime"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "MobileNetV2"

EXPECTED_FEATURE_DIM = 1280

RANDOM_STATE = 42

IMAGE_SIZE = 224

LIME_NUM_SAMPLES = 100

# ------------------------------------------------------------
# Set this to None to process ALL test pages.
#
# Example:
#   LIME_SAMPLE_INDEX = 0
#
# will process only test page 0.
# ------------------------------------------------------------

LIME_SAMPLE_INDEX = None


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
    "MOBILENETV2 IMAGE LIME"
)

print("=" * 70)

print(
    "\nScript directory:"
)

print(
    SCRIPT_DIR
)

print(
    "\nMobileNetV2 directory:"
)

print(
    MOBILENET_DIR
)

print(
    "\nProject root:"
)

print(
    PROJECT_ROOT
)

print(
    "\nFeature directory:"
)

print(
    FEATURE_DIR
)

print(
    "\nClassifier results directory:"
)

print(
    CLASSIFIER_RESULTS_DIR
)

print(
    "\nML dataset directory:"
)

print(
    ML_DATASET_DIR
)

print(
    "\nResults directory:"
)

print(
    RESULTS_DIR
)

print(
    "\nUsing device:"
)

print(
    DEVICE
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
    CLASSIFIER_RESULTS_DIR /
    "X_train_pages.npy"
)

y_train_path = (
    CLASSIFIER_RESULTS_DIR /
    "y_train_pages.npy"
)

X_test_path = (
    CLASSIFIER_RESULTS_DIR /
    "X_test_pages.npy"
)

y_test_path = (
    CLASSIFIER_RESULTS_DIR /
    "y_test_pages.npy"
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


X_train = np.load(
    X_train_path
)

y_train = np.load(
    y_train_path
)

X_test = np.load(
    X_test_path
)

y_test = np.load(
    y_test_path
)


print(
    "\nTraining feature shape:",
    X_train.shape
)

print(
    "Training label shape:",
    y_train.shape
)

print(
    "Testing feature shape:",
    X_test.shape
)

print(
    "Testing label shape:",
    y_test.shape
)


if X_train.shape != (
    160,
    EXPECTED_FEATURE_DIM
):

    raise ValueError(
        f"Unexpected X_train shape: "
        f"{X_train.shape}"
    )


if X_test.shape != (
    40,
    EXPECTED_FEATURE_DIM
):

    raise ValueError(
        f"Unexpected X_test shape: "
        f"{X_test.shape}"
    )


# ============================================================
# LOAD PAGE METADATA
# ============================================================

print("\n" + "=" * 70)

print(
    "LOADING PAGE METADATA"
)

print("=" * 70)


train_page_metadata_path = (
    CLASSIFIER_RESULTS_DIR /
    "train_page_metadata.csv"
)

test_page_metadata_path = (
    CLASSIFIER_RESULTS_DIR /
    "test_page_metadata.csv"
)


if not train_page_metadata_path.exists():

    raise FileNotFoundError(
        f"Train page metadata not found:\n"
        f"{train_page_metadata_path}"
    )


if not test_page_metadata_path.exists():

    raise FileNotFoundError(
        f"Test page metadata not found:\n"
        f"{test_page_metadata_path}"
    )


train_page_metadata = pd.read_csv(
    train_page_metadata_path
)

test_page_metadata = pd.read_csv(
    test_page_metadata_path
)


print(
    "\nTraining page metadata shape:",
    train_page_metadata.shape
)

print(
    "Testing page metadata shape:",
    test_page_metadata.shape
)

print(
    "\nMetadata columns:",
    list(test_page_metadata.columns)
)


# ============================================================
# LOAD PATCH METADATA
# ============================================================

print("\n" + "=" * 70)

print(
    "LOADING PATCH METADATA"
)

print("=" * 70)


train_patch_metadata = pd.read_csv(
    FEATURE_DIR /
    "train_patch_metadata.csv"
)

test_patch_metadata = pd.read_csv(
    FEATURE_DIR /
    "test_patch_metadata.csv"
)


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
            f"Required patch metadata column "
            f"'{column}' not found."
        )


# ============================================================
# PREPARE PATCH METADATA
# ============================================================

def prepare_patch_metadata(
    metadata
):

    metadata = metadata.copy()

    # --------------------------------------------------------
    # Patch number
    # --------------------------------------------------------

    def extract_patch_number(
        path
    ):

        match = re.search(
            r"_patch_(\d+)",
            Path(path).name
        )

        if match is None:

            raise ValueError(
                f"Could not extract patch number "
                f"from:\n{path}"
            )

        return int(
            match.group(1)
        )


    metadata[
        "patch_number"
    ] = (
        metadata[
            "patch_path"
        ]
        .apply(
            extract_patch_number
        )
    )


    # --------------------------------------------------------
    # Original page filename
    #
    # Example:
    #
    # page_5_patch_01.jpg
    #
    # becomes:
    #
    # page_5
    # --------------------------------------------------------

    metadata[
        "page_key"
    ] = (
        metadata[
            "patch_path"
        ]
        .apply(
            lambda x:
            Path(x).name.rsplit(
                "_patch_",
                1
            )[0]
        )
    )


    return metadata


train_patch_metadata = (
    prepare_patch_metadata(
        train_patch_metadata
    )
)

test_patch_metadata = (
    prepare_patch_metadata(
        test_patch_metadata
    )
)


# ============================================================
# CREATE TEST PAGE INFORMATION
# ============================================================

grouped_test = (
    test_patch_metadata
    .groupby(
        [
            "writer_id",
            "writer",
            "page",
            "page_key"
        ],
        sort=False
    )
)


test_page_information = []


for (
    writer_id,
    writer,
    page,
    page_key
), group in grouped_test:

    test_page_information.append({

        "writer_id":
            int(writer_id),

        "writer":
            writer,

        "page":
            page,

        "page_key":
            page_key,

        "patch_numbers":
            sorted(
                group[
                    "patch_number"
                ]
                .tolist()
            )
    })


print(
    "\nNumber of test pages:",
    len(test_page_information)
)


if len(test_page_information) != 40:

    raise ValueError(
        "Expected 40 test pages, "
        f"found {len(test_page_information)}"
    )


# ============================================================
# LOAD PRETRAINED MOBILENETV2
# ============================================================

print("\n" + "=" * 70)

print(
    "LOADING PRETRAINED MOBILENETV2"
)

print("=" * 70)


weights = (
    models.MobileNet_V2_Weights.DEFAULT
)

mobilenetv2 = (
    models.mobilenet_v2(
        weights=weights
    )
)

mobilenetv2 = mobilenetv2.to(
    DEVICE
)

mobilenetv2.eval()


# ============================================================
# MOBILENET PREPROCESSING
# ============================================================

transform = (
    weights.transforms()
)


# ============================================================
# EXACT PATCH GEOMETRY
# ============================================================
#
# This reproduces the patch-generation logic:
#
# 4 rows
# 4 columns
# square patches based on row height
#
# Importantly:
#   We DO NOT assume that every page has 16 valid patches.
#
# The retained patch numbers from the actual metadata
# determine which regions are used.
# ============================================================

def create_patch_regions(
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

    regions = {}

    patch_number = 1


    for row in range(4):

        top = (
            row *
            row_height
        )

        if row < 3:

            bottom = (
                (row + 1) *
                row_height
            )

        else:

            bottom = height


        for col in range(4):

            left = (
                col *
                standard_patch_width
            )


            if col < 3:

                right = (
                    (col + 1) *
                    standard_patch_width
                )

            else:

                right = width


            if left >= width:

                continue


            right = min(
                right,
                width
            )

            bottom = min(
                bottom,
                height
            )


            if (
                right <= left
                or
                bottom <= top
            ):

                continue


            regions[
                patch_number
            ] = (
                left,
                top,
                right,
                bottom
            )


            patch_number += 1


    return regions


# ============================================================
# LOAD PAGE IMAGE
# ============================================================

def find_page_image(writer, page_name):
    """
    Locate the original page image directly from:

        ML_dataset/
            writer/
                page_name

    Example:
        writer = "A"
        page_name = "page_1.jpg"

        -> ML_dataset/A/page_1.jpg
    """

    writer = str(writer).strip()
    page_name = Path(str(page_name).strip()).name

    writer_dir = ML_DATASET_DIR / writer

    # --------------------------------------------------------
    # Direct expected path
    # --------------------------------------------------------

    direct_path = writer_dir / page_name

    if direct_path.exists() and direct_path.is_file():
        return direct_path

    # --------------------------------------------------------
    # Case-insensitive fallback
    # --------------------------------------------------------

    if writer_dir.exists():

        for candidate in writer_dir.iterdir():

            if (
                candidate.is_file()
                and candidate.name.lower() == page_name.lower()
            ):
                return candidate

    # --------------------------------------------------------
    # Try removing accidental "page_" duplication
    # --------------------------------------------------------

    cleaned_name = page_name

    if cleaned_name.startswith("page_page_"):
        cleaned_name = cleaned_name.replace(
            "page_page_",
            "page_",
            1
        )

        cleaned_path = writer_dir / cleaned_name

        if cleaned_path.exists() and cleaned_path.is_file():
            return cleaned_path

    # --------------------------------------------------------
    # Final error with directory contents
    # --------------------------------------------------------

    if writer_dir.exists():

        available_files = [
            p.name
            for p in writer_dir.iterdir()
            if p.is_file()
        ]

    else:

        available_files = [
            "WRITER DIRECTORY DOES NOT EXIST"
        ]

    raise FileNotFoundError(
        "\nCould not find original page image.\n"
        f"Writer: {writer}\n"
        f"Page: {page_name}\n"
        f"Writer directory: {writer_dir}\n"
        f"Available files: {available_files}"
    )


# ============================================================
# CLASSIFIER DEFINITIONS
# ============================================================
#
# These are copied from the actual MobileNetV2
# classifier-training code.
# ============================================================

def create_classifiers():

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
                        gamma="scale"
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
                        C=1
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


        "RandomForest":
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=-1
            ),


        "LogisticRegression":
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


        "GaussianNB":
            GaussianNB(),


        "DecisionTree":
            DecisionTreeClassifier(
                max_depth=20,
                random_state=42
            ),


        "XGBoost":
            XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                eval_metric="mlogloss"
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


        "AdaBoost":
            AdaBoostClassifier(
                n_estimators=200,
                learning_rate=0.5,
                random_state=42
            )
    }

    return classifiers


# ============================================================
# LOAD EXISTING CLASSIFICATION RESULTS
# ============================================================

classification_results_path = (
    CLASSIFIER_RESULTS_DIR /
    "classification_results.csv"
)


if not classification_results_path.exists():

    raise FileNotFoundError(
        "\nMobileNetV2 classification results "
        "not found:\n"
        f"{classification_results_path}"
    )


classification_results = pd.read_csv(
    classification_results_path
)


print("\n" + "=" * 70)

print(
    "EXISTING CLASSIFICATION RESULTS"
)

print("=" * 70)

print(
    classification_results.to_string(
        index=False
    )
)


# ============================================================
# FIND BEST CLASSIFIER
# ============================================================

best_row = (
    classification_results
    .sort_values(
        "Test Accuracy",
        ascending=False
    )
    .iloc[0]
)


best_classifier_name = (
    best_row["Classifier"]
)


best_accuracy = (
    float(
        best_row["Test Accuracy"]
    )
)


print("\n" + "=" * 70)

print(
    "BEST CLASSIFIER"
)

print("=" * 70)

print(
    f"\nBest classifier: "
    f"{best_classifier_name}"
)

print(
    f"Test accuracy: "
    f"{best_accuracy:.4f}"
)


# ============================================================
# FIT BEST CLASSIFIER
# ============================================================

classifiers = (
    create_classifiers()
)

if (
    best_classifier_name
    not in classifiers
):

    raise ValueError(
        "Best classifier from "
        "classification_results.csv "
        "is not present in the "
        "MobileNetV2 classifier definitions: "
        f"{best_classifier_name}"
    )


classifier = classifiers[
    best_classifier_name
]


print("\n" + "=" * 70)

print(
    "FITTING BEST CLASSIFIER"
)

print("=" * 70)


classifier.fit(
    X_train,
    y_train
)


train_accuracy = accuracy_score(
    y_train,
    classifier.predict(
        X_train
    )
)

test_predictions = (
    classifier.predict(
        X_test
    )
)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)


print(
    f"\nTrain accuracy: "
    f"{train_accuracy:.4f}"
)

print(
    f"Test accuracy : "
    f"{test_accuracy:.4f}"
)


# ============================================================
# PROBABILITY FUNCTION
# ============================================================
#
# LIME requires class probabilities.
#
# Most classifiers above provide predict_proba().
#
# SVC in the original training code does not.
#
# Therefore, if SVC is selected as the best classifier,
# its decision scores are converted to a normalized
# softmax distribution solely for LIME.
#
# The classifier prediction itself remains unchanged.
# ============================================================

def softmax(
    values
):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    values = (
        values -
        np.max(
            values,
            axis=1,
            keepdims=True
        )
    )

    exp_values = np.exp(
        values
    )

    return (
        exp_values /
        np.sum(
            exp_values,
            axis=1,
            keepdims=True
        )
    )


def classifier_probability_function(
    X
):

    if hasattr(
        classifier,
        "predict_proba"
    ):

        return classifier.predict_proba(
            X
        )


    if hasattr(
        classifier,
        "decision_function"
    ):

        decision_values = (
            classifier
            .decision_function(X)
        )

        if decision_values.ndim == 1:

            decision_values = np.column_stack([
                -decision_values,
                decision_values
            ])


        return softmax(
            decision_values
        )


    raise RuntimeError(
        "Classifier does not provide "
        "predict_proba() or "
        "decision_function()."
    )


# ============================================================
# MOBILE NET PAGE FEATURE FUNCTION
# ============================================================

def extract_mobilenet_page_feature(
    page_image,
    active_patch_numbers
):

    regions = create_patch_regions(
        page_image
    )


    patch_features = []


    for patch_number in (
        active_patch_numbers
    ):

        if patch_number not in regions:

            continue


        left, top, right, bottom = (
            regions[patch_number]
        )


        patch = (
            page_image
            .crop(
                (
                    left,
                    top,
                    right,
                    bottom
                )
            )
        )


        patch = patch.convert(
            "RGB"
        )


        patch_tensor = transform(
            patch
        )


        patch_tensor = (
            patch_tensor
            .unsqueeze(0)
            .to(DEVICE)
        )


        with torch.no_grad():

            features = (
                mobilenetv2
                .features(
                    patch_tensor
                )
            )


            features = (
                torch.nn.functional
                .adaptive_avg_pool2d(
                    features,
                    (1, 1)
                )
            )


            features = torch.flatten(
                features,
                1
            )


        patch_features.append(
            features
            .cpu()
            .numpy()
            .reshape(-1)
        )


    if len(patch_features) == 0:

        raise RuntimeError(
            "No valid patches were "
            "available for page feature "
            "generation."
        )


    page_feature = np.mean(
        np.vstack(
            patch_features
        ),
        axis=0
    )


    return page_feature


# ============================================================
# LIME PREDICTION FUNCTION
# ============================================================

def lime_predict(
    images
):

    page_features = []


    for image_array in images:

        image = Image.fromarray(
            image_array.astype(
                np.uint8
            )
        ).convert(
            "RGB"
        )


        regions = (
            create_patch_regions(
                image
            )
        )


        active_patch_numbers = (
            sorted(
                regions.keys()
            )
        )


        feature = (
            extract_mobilenet_page_feature(
                image,
                active_patch_numbers
            )
        )


        page_features.append(
            feature
        )


    page_features = np.vstack(
        page_features
    )


    return classifier_probability_function(
        page_features
    )


# ============================================================
# RUN IMAGE LIME
# ============================================================

print("\n" + "=" * 70)

print(
    "RUNNING IMAGE LIME"
)

print("=" * 70)


explainer = LimeImageExplainer(
    random_state=RANDOM_STATE
)


if LIME_SAMPLE_INDEX is None:

    sample_indices = range(
        len(X_test)
    )

else:

    if (
        LIME_SAMPLE_INDEX < 0
        or
        LIME_SAMPLE_INDEX >= len(X_test)
    ):

        raise IndexError(
            f"LIME_SAMPLE_INDEX must be "
            f"between 0 and "
            f"{len(X_test) - 1}"
        )

    sample_indices = [
        LIME_SAMPLE_INDEX
    ]


processed = 0


for sample_index in sample_indices:

    print("\n" + "=" * 70)

    print(
        f"LIME SAMPLE {sample_index}"
    )

    print("=" * 70)


    page_info = (
        test_page_information[
            sample_index
        ]
    )


    writer = (
        page_info["writer"]
    )

    writer_id = (
        page_info["writer_id"]
    )

    page = (
        page_info["page"]
    )

    page_key = (
        page_info["page_key"]
    )

    retained_patch_numbers = (
        page_info["patch_numbers"]
    )


    page_path = find_page_image(
        writer,
        page
    )


    print(
        "\nOriginal page:"
    )

    print(
        page_path
    )


    print(
        "Actual writer ID:",
        writer_id
    )

    print(
        "Page:",
        page
    )

    print(
        "Retained patches:",
        retained_patch_numbers
    )


    original_image = Image.open(
        page_path
    ).convert(
        "RGB"
    )


    original_array = np.array(
        original_image
    )


    # --------------------------------------------------------
    # Verify prediction using reconstructed page feature
    # --------------------------------------------------------

    original_feature = (
        extract_mobilenet_page_feature(
            original_image,
            retained_patch_numbers
        )
    )


    original_feature = (
        original_feature
        .reshape(
            1,
            -1
        )
    )


    prediction = (
        classifier.predict(
            original_feature
        )[0]
    )


    probabilities = (
        classifier_probability_function(
            original_feature
        )[0]
    )


    class_labels = (
        classifier.classes_
    )


    predicted_class_index = (
        int(
            np.where(
                class_labels ==
                prediction
            )[0][0]
        )
    )


    predicted_probability = (
        float(
            probabilities[
                predicted_class_index
            ]
        )
    )


    print(
        "Predicted writer ID:",
        prediction
    )

    print(
        "Predicted probability:",
        f"{predicted_probability:.6f}"
    )


    # --------------------------------------------------------
    # Segmentation
    #
    # Each valid patch is one LIME region.
    # --------------------------------------------------------

    regions = create_patch_regions(
        original_image
    )


    segmentation = np.zeros(
        (
            original_image.height,
            original_image.width
        ),
        dtype=np.int32
    )


    segment_id = 1


    for patch_number in (
        retained_patch_numbers
    ):

        if patch_number not in regions:

            continue


        left, top, right, bottom = (
            regions[patch_number]
        )


        segmentation[
            top:bottom,
            left:right
        ] = segment_id


        segment_id += 1


    # --------------------------------------------------------
    # LIME explanation
    # --------------------------------------------------------

    print(
        "\nGenerating LIME explanation..."
    )


    explanation = (
        explainer.explain_instance(
            original_array,
            lime_predict,
            labels=(
                predicted_class_index,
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
            )
        )
    )


    # --------------------------------------------------------
    # Get local explanation
    # --------------------------------------------------------

    if (
        predicted_class_index
        not in explanation.local_exp
    ):

        raise RuntimeError(
            f"Predicted class index "
            f"{predicted_class_index} "
            "was not found in LIME "
            "explanation.\n"
            f"Available labels: "
            f"{list(explanation.local_exp.keys())}"
        )


    local_weights = dict(
        explanation.local_exp[
            predicted_class_index
        ]
    )


    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    sample_dir = (
        RESULTS_DIR /
        f"sample_{sample_index}"
    )

    sample_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # --------------------------------------------------------
    # Save original page
    # --------------------------------------------------------

    original_output = (
        sample_dir /
        "original_page.png"
    )


    plt.figure(
        figsize=(10, 12)
    )

    plt.imshow(
        original_array
    )

    plt.axis(
        "off"
    )

    plt.title(
        f"Original Page\n"
        f"Actual: {writer_id} | "
        f"Predicted: {prediction}"
    )

    plt.tight_layout()

    plt.savefig(
        original_output,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


    # --------------------------------------------------------
    # Create LIME overlay
    # --------------------------------------------------------

    overlay = np.zeros(
        (
            original_image.height,
            original_image.width,
            4
        ),
        dtype=np.float32
    )


    max_weight = max(
        [
            abs(weight)
            for weight
            in local_weights.values()
        ]
        or [1.0]
    )


    for (
        segment,
        weight
    ) in local_weights.items():

        mask = (
            segmentation ==
            segment
        )


        alpha = (
            0.20 +
            0.55 *
            (
                abs(weight) /
                max_weight
            )
        )


        if weight > 0:

            overlay[
                mask
            ] = [
                0.0,
                1.0,
                0.0,
                alpha
            ]

        elif weight < 0:

            overlay[
                mask
            ] = [
                1.0,
                0.0,
                0.0,
                alpha
            ]


    # --------------------------------------------------------
    # Save LIME overlay
    # --------------------------------------------------------

    lime_output = (
        sample_dir /
        "lime_explanation.png"
    )


    plt.figure(
        figsize=(10, 12)
    )

    plt.imshow(
        original_array
    )

    plt.imshow(
        overlay
    )

    plt.axis(
        "off"
    )

    plt.title(
        "MobileNetV2 Image LIME\n"
        "Green = positive contribution | "
        "Red = negative contribution"
    )

    plt.tight_layout()

    plt.savefig(
        lime_output,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


    # --------------------------------------------------------
    # Save text explanation
    # --------------------------------------------------------

    text_output = (
        sample_dir /
        "image_lime_analysis.txt"
    )


    sorted_weights = sorted(
        local_weights.items(),
        key=lambda item:
        abs(item[1]),
        reverse=True
    )


    with open(
        text_output,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "MOBILENETV2 IMAGE LIME "
            "ANALYSIS\n"
        )

        f.write(
            "=" * 70 +
            "\n\n"
        )

        f.write(
            f"Test sample index: "
            f"{sample_index}\n"
        )

        f.write(
            f"Original page: "
            f"{page_path}\n"
        )

        f.write(
            f"Actual writer ID: "
            f"{writer_id}\n"
        )

        f.write(
            f"Predicted writer ID: "
            f"{prediction}\n"
        )

        f.write(
            f"Predicted probability: "
            f"{predicted_probability:.6f}\n"
        )

        f.write(
            f"Classifier: "
            f"{best_classifier_name}\n"
        )

        f.write(
            f"Number of retained patches: "
            f"{len(retained_patch_numbers)}\n"
        )

        f.write(
            f"Retained patch numbers: "
            f"{retained_patch_numbers}\n\n"
        )

        f.write(
            "LIME REGION CONTRIBUTIONS\n"
        )

        f.write(
            "-" * 70 +
            "\n"
        )

        f.write(
            "Positive weight = favors predicted class\n"
        )

        f.write(
            "Negative weight = opposes predicted class\n\n"
        )


        for rank, (
            segment,
            weight
        ) in enumerate(
            sorted_weights,
            start=1
        ):

            f.write(
                f"{rank:02d}. "
                f"Segment {segment}: "
                f"{weight:+.8f}\n"
            )


    print(
        "\nSaved:"
    )

    print(
        original_output
    )

    print(
        lime_output
    )

    print(
        text_output
    )


    processed += 1


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)

print(
    "MOBILENETV2 IMAGE LIME COMPLETED"
)

print("=" * 70)

print(
    f"\nProcessed pages: "
    f"{processed}"
)

print(
    "\nResults directory:"
)

print(
    RESULTS_DIR
)