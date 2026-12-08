# ============================================================
# CONTRASTIVE IMAGE LIME FOR MOBILENETV2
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
# LIME explanation for:
#       Actual writer
#       Predicted writer
#      ↓
# Contrastive Image LIME
#
# Green = favors actual writer
# Red   = favors predicted writer
#
# Contrastive score:
#
# actual-class LIME weight
#       -
# predicted-class LIME weight
#
# Positive → actual writer
# Negative → predicted writer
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
    "image_lime_contrast"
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

# None = process every misclassified page
#
# Set to an integer such as 0 if you want only one page.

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
# HEADER
# ============================================================

print("=" * 70)

print(
    "MOBILENETV2 CONTRASTIVE IMAGE LIME"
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
# LOAD PAGE FEATURES
# ============================================================

print("\n" + "=" * 70)

print(
    "LOADING FINALIZED PAGE-LEVEL FEATURES"
)

print("=" * 70)


X_train = np.load(
    CLASSIFIER_RESULTS_DIR /
    "X_train_pages.npy"
)

y_train = np.load(
    CLASSIFIER_RESULTS_DIR /
    "y_train_pages.npy"
)

X_test = np.load(
    CLASSIFIER_RESULTS_DIR /
    "X_test_pages.npy"
)

y_test = np.load(
    CLASSIFIER_RESULTS_DIR /
    "y_test_pages.npy"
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
# LOAD PATCH METADATA
# ============================================================

test_metadata = pd.read_csv(
    FEATURE_DIR /
    "test_patch_metadata.csv"
)

train_metadata = pd.read_csv(
    FEATURE_DIR /
    "train_patch_metadata.csv"
)


# ============================================================
# PREPARE PATCH METADATA
# ============================================================

def prepare_metadata(
    metadata
):

    metadata = metadata.copy()


    def extract_patch_number(
        path
    ):

        match = re.search(
            r"_patch_(\d+)",
            Path(path).name
        )

        if match is None:

            raise ValueError(
                f"Could not extract patch "
                f"number from {path}"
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


test_metadata = (
    prepare_metadata(
        test_metadata
    )
)

train_metadata = (
    prepare_metadata(
        train_metadata
    )
)


# ============================================================
# CREATE TEST PAGE INFORMATION
# ============================================================

grouped_test = (
    test_metadata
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


if len(
    test_page_information
) != 40:

    raise ValueError(
        "Expected 40 test pages, "
        f"found {len(test_page_information)}"
    )


# ============================================================
# LOAD PRETRAINED MOBILENETV2
# ============================================================

print(
    "\nLoading pretrained MobileNetV2..."
)


weights = (
    models.MobileNet_V2_Weights.DEFAULT
)

mobilenetv2 = (
    models.mobilenet_v2(
        weights=weights
    )
)

mobilenetv2 = (
    mobilenetv2.to(
        DEVICE
    )
)

mobilenetv2.eval()


# ============================================================
# MOBILENET TRANSFORM
# ============================================================

transform = (
    weights.transforms()
)


# ============================================================
# EXACT PATCH GEOMETRY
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
# FIND ORIGINAL PAGE IMAGE
# ============================================================

def find_page_image(writer, page_name):
    """
    Locate the original handwritten page image.

    Expected dataset structure:

        ML_dataset/
            A/
                page_1.jpg
                ...
            AB/
                page_5.jpg
                ...

    The function first checks the expected path and then
    performs a case-insensitive recursive search if needed.
    """

    writer = str(writer).strip()
    page_name = Path(str(page_name).strip()).name

    # ========================================================
    # 1. Expected writer directory
    # ========================================================

    writer_dir = ML_DATASET_DIR / writer

    # Direct path
    direct_path = writer_dir / page_name

    if direct_path.is_file():
        return direct_path

    # ========================================================
    # 2. Case-insensitive filename search inside writer folder
    # ========================================================

    if writer_dir.exists():

        target_name = page_name.lower()

        for candidate in writer_dir.rglob("*"):

            if (
                candidate.is_file()
                and candidate.name.lower() == target_name
            ):
                return candidate

    # ========================================================
    # 3. Case-insensitive writer-directory search
    # ========================================================

    if ML_DATASET_DIR.exists():

        target_writer = writer.lower()
        target_page = page_name.lower()

        for candidate in ML_DATASET_DIR.rglob("*"):

            if not candidate.is_file():
                continue

            if candidate.name.lower() != target_page:
                continue

            if candidate.parent.name.lower() == target_writer:
                return candidate

    # ========================================================
    # 4. Try removing accidental "page_page_" duplication
    # ========================================================

    cleaned_page_name = page_name

    if cleaned_page_name.lower().startswith("page_page_"):

        cleaned_page_name = (
            "page_" +
            cleaned_page_name[len("page_page_"):]
        )

        cleaned_path = writer_dir / cleaned_page_name

        if cleaned_path.is_file():
            return cleaned_path

        if writer_dir.exists():

            target_name = cleaned_page_name.lower()

            for candidate in writer_dir.rglob("*"):

                if (
                    candidate.is_file()
                    and candidate.name.lower() == target_name
                ):
                    return candidate

    # ========================================================
    # 5. If still not found, give useful error
    # ========================================================

    available_files = []

    if writer_dir.exists():

        available_files = [
            str(p.relative_to(writer_dir))
            for p in writer_dir.rglob("*")
            if p.is_file()
        ]

    raise FileNotFoundError(
        "\nCould not find original page image.\n"
        f"Writer: {writer}\n"
        f"Page: {page_name}\n"
        f"Expected writer directory: {writer_dir}\n"
        f"ML dataset directory: {ML_DATASET_DIR}\n"
        f"Files found in writer directory: {available_files[:20]}"
    )


# ============================================================
# CLASSIFIER DEFINITIONS
# ============================================================

def create_classifiers():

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


# ============================================================
# LOAD CLASSIFICATION RESULTS
# ============================================================

classification_results_path = (
    CLASSIFIER_RESULTS_DIR /
    "classification_results.csv"
)


if not classification_results_path.exists():

    raise FileNotFoundError(
        "\nClassification results not found:\n"
        f"{classification_results_path}"
    )


classification_results = pd.read_csv(
    classification_results_path
)


print("\n" + "=" * 70)

print(
    "CLASSIFICATION RESULTS"
)

print("=" * 70)

print(
    classification_results.to_string(
        index=False
    )
)


# ============================================================
# BEST CLASSIFIER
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
    f"{float(best_row['Test Accuracy']):.4f}"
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
        f"Unknown classifier: "
        f"{best_classifier_name}"
    )


classifier = classifiers[
    best_classifier_name
]


print(
    "\nFitting best classifier..."
)


classifier.fit(
    X_train,
    y_train
)


# ============================================================
# PROBABILITY FUNCTION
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
            .decision_function(
                X
            )
        )


        if decision_values.ndim == 1:

            decision_values = (
                np.column_stack([
                    -decision_values,
                    decision_values
                ])
            )


        return softmax(
            decision_values
        )


    raise RuntimeError(
        "Classifier has no probability "
        "or decision function."
    )


# ============================================================
# MOBILE NET PAGE FEATURE EXTRACTION
# ============================================================

def extract_page_feature(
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
            .convert("RGB")
        )


        tensor = transform(
            patch
        )


        tensor = (
            tensor
            .unsqueeze(0)
            .to(DEVICE)
        )


        with torch.no_grad():

            x = (
                mobilenetv2
                .features(
                    tensor
                )
            )


            x = (
                torch.nn.functional
                .adaptive_avg_pool2d(
                    x,
                    (1, 1)
                )
            )


            x = torch.flatten(
                x,
                1
            )


        patch_features.append(
            x.cpu()
            .numpy()
            .reshape(-1)
        )


    if len(patch_features) == 0:

        raise RuntimeError(
            "No valid patches found."
        )


    return np.mean(
        np.vstack(
            patch_features
        ),
        axis=0
    )


# ============================================================
# LIME PREDICTION FUNCTION
# ============================================================

def lime_predict(
    images
):

    features = []


    for image_array in images:

        image = Image.fromarray(
            image_array.astype(
                np.uint8
            )
        ).convert(
            "RGB"
        )


        regions = create_patch_regions(
            image
        )


        active_patches = sorted(
            regions.keys()
        )


        feature = extract_page_feature(
            image,
            active_patches
        )


        features.append(
            feature
        )


    features = np.vstack(
        features
    )


    return classifier_probability_function(
        features
    )


# ============================================================
# FIND MISCLASSIFIED PAGES
# ============================================================

test_predictions = (
    classifier.predict(
        X_test
    )
)


error_indices = np.where(
    test_predictions != y_test
)[0]


print("\n" + "=" * 70)

print(
    "MISCLASSIFIED TEST PAGES"
)

print("=" * 70)

print(
    f"\nNumber of errors: "
    f"{len(error_indices)} / {len(y_test)}"
)


# ============================================================
# SAMPLE SELECTION
# ============================================================

if LIME_SAMPLE_INDEX is None:

    selected_indices = (
        error_indices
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


    if (
        LIME_SAMPLE_INDEX
        not in error_indices
    ):

        print(
            f"\nWarning: sample "
            f"{LIME_SAMPLE_INDEX} "
            "is correctly classified."
        )


    selected_indices = [
        LIME_SAMPLE_INDEX
    ]


# ============================================================
# LIME EXPLAINER
# ============================================================

explainer = LimeImageExplainer(
    random_state=RANDOM_STATE
)


# ============================================================
# PROCESS ERRORS
# ============================================================

for error_number, sample_index in enumerate(
    selected_indices,
    start=1
):

    print("\n" + "=" * 70)

    print(
        f"CONTRASTIVE LIME ERROR "
        f"{error_number}"
    )

    print("=" * 70)


    page_info = (
        test_page_information[
            sample_index
        ]
    )


    actual_writer_id = (
        page_info["writer_id"]
    )

    writer = (
        page_info["writer"]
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
        "\nPage:",
        page_path
    )

    print(
        "Actual writer:",
        actual_writer_id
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
    # Recreate page feature
    # --------------------------------------------------------

    page_feature = (
        extract_page_feature(
            original_image,
            retained_patch_numbers
        )
    )


    page_feature = (
        page_feature.reshape(
            1,
            -1
        )
    )


    predicted_writer_id = (
        classifier.predict(
            page_feature
        )[0]
    )


    probabilities = (
        classifier_probability_function(
            page_feature
        )[0]
    )


    class_labels = (
        classifier.classes_
    )


    actual_class_index_array = np.where(
        class_labels ==
        actual_writer_id
    )[0]


    predicted_class_index_array = np.where(
        class_labels ==
        predicted_writer_id
    )[0]


    if len(
        actual_class_index_array
    ) == 0:

        raise RuntimeError(
            f"Actual writer "
            f"{actual_writer_id} "
            "not found in classifier classes."
        )


    if len(
        predicted_class_index_array
    ) == 0:

        raise RuntimeError(
            f"Predicted writer "
            f"{predicted_writer_id} "
            "not found in classifier classes."
        )


    actual_class_index = int(
        actual_class_index_array[0]
    )


    predicted_class_index = int(
        predicted_class_index_array[0]
    )


    actual_probability = float(
        probabilities[
            actual_class_index
        ]
    )


    predicted_probability = float(
        probabilities[
            predicted_class_index
        ]
    )


    print(
        "Predicted writer:",
        predicted_writer_id
    )

    print(
        "Actual probability:",
        f"{actual_probability:.6f}"
    )

    print(
        "Predicted probability:",
        f"{predicted_probability:.6f}"
    )


    # --------------------------------------------------------
    # Segmentation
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


    segment_to_patch = {}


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


        segment_to_patch[
            segment_id
        ] = patch_number


        segment_id += 1


    number_of_regions = (
        len(segment_to_patch)
    )


    # --------------------------------------------------------
    # Generate LIME explanation
    # --------------------------------------------------------

    print(
        "\nGenerating contrastive LIME..."
    )


    explanation = (
        explainer.explain_instance(

            original_array,

            lime_predict,

            labels=(

                actual_class_index,

                predicted_class_index
            ),

            top_labels=None,

            hide_color=0,

            num_features=
                number_of_regions,

            num_samples=
                LIME_NUM_SAMPLES,

            segmentation_fn=
                lambda image:
                segmentation
        )
    )


    # --------------------------------------------------------
    # Verify classes exist
    # --------------------------------------------------------

    if (
        actual_class_index
        not in explanation.local_exp
    ):

        raise RuntimeError(
            f"Actual class index "
            f"{actual_class_index} "
            "was not explained."
        )


    if (
        predicted_class_index
        not in explanation.local_exp
    ):

        raise RuntimeError(
            f"Predicted class index "
            f"{predicted_class_index} "
            "was not explained."
        )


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


    # --------------------------------------------------------
    # CONTRASTIVE SCORE
    #
    # actual - predicted
    # --------------------------------------------------------

    all_segment_ids = sorted(
        set(actual_weights)
        |
        set(predicted_weights)
    )


    contrastive_weights = {

        segment_id:
            actual_weights.get(
                segment_id,
                0.0
            )
            -
            predicted_weights.get(
                segment_id,
                0.0
            )

        for segment_id
        in all_segment_ids
    }


    # ========================================================
    # CREATE OUTPUT DIRECTORY
    # ========================================================

    error_dir = (
        RESULTS_DIR /
        f"error_{error_number:02d}_"
        f"sample_{sample_index}"
    )


    error_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # ========================================================
    # SAVE TEXT ANALYSIS
    # ========================================================

    text_path = (
        error_dir /
        "image_lime_error_analysis.txt"
    )


    sorted_contrastive = sorted(
        contrastive_weights.items(),
        key=lambda item:
        abs(item[1]),
        reverse=True
    )


    with open(
        text_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "MOBILENETV2 CONTRASTIVE "
            "IMAGE LIME ERROR ANALYSIS\n"
        )

        f.write(
            "=" * 70 +
            "\n\n"
        )

        f.write(
            f"Error number: "
            f"{error_number}\n"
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
            f"{actual_writer_id}\n"
        )

        f.write(
            f"Predicted writer ID: "
            f"{predicted_writer_id}\n"
        )

        f.write(
            f"Actual probability: "
            f"{actual_probability:.6f}\n"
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
            f"Number of LIME regions: "
            f"{number_of_regions}\n"
        )

        f.write(
            f"Used patch numbers: "
            f"{retained_patch_numbers}\n\n"
        )


        f.write(
            "CONTRASTIVE EXPLANATION\n"
        )

        f.write(
            "-" * 70 +
            "\n"
        )

        f.write(
            "GREEN = favors actual writer\n"
        )

        f.write(
            "RED = favors predicted writer\n"
        )

        f.write(
            "Contrastive score = "
            "actual LIME weight - "
            "predicted LIME weight\n\n"
        )


        f.write(
            "CONTRASTIVE REGION CONTRIBUTIONS\n"
        )

        f.write(
            "-" * 70 +
            "\n"
        )


        for rank, (
            segment_id,
            weight
        ) in enumerate(
            sorted_contrastive,
            start=1
        ):

            patch_number = (
                segment_to_patch.get(
                    segment_id,
                    "unknown"
                )
            )


            if weight > 0:

                interpretation = (
                    "favors actual writer"
                )

            elif weight < 0:

                interpretation = (
                    "favors predicted writer"
                )

            else:

                interpretation = (
                    "neutral"
                )


            patch_label = (
                f"{patch_number:02d}"
                if isinstance(
                    patch_number,
                    (int, np.integer)
                )
                else str(patch_number)
            )


            f.write(
                f"{rank:02d}. "
                f"Patch {patch_label} | "
                f"Contrastive score: "
                f"{weight:+.8f} | "
                f"{interpretation}\n"
            )


    # ========================================================
    # CREATE OVERLAYS
    # ========================================================

    positive_overlay = np.zeros(
        (
            original_image.height,
            original_image.width,
            4
        ),
        dtype=np.float32
    )


    negative_overlay = np.zeros(
        (
            original_image.height,
            original_image.width,
            4
        ),
        dtype=np.float32
    )


    combined_overlay = np.zeros(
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
            in contrastive_weights.values()
        ]
        or [1.0]
    )


    if max_weight == 0:

        max_weight = 1.0


    # ========================================================
    # APPLY GREEN / RED
    # ========================================================

    for (
        segment_id,
        weight
    ) in contrastive_weights.items():

        mask = (
            segmentation ==
            segment_id
        )


        alpha = (
            0.20 +
            0.55 *
            (
                abs(weight) /
                max_weight
            )
        )


        # ----------------------------------------------------
        # GREEN = favors actual writer
        # ----------------------------------------------------

        if weight > 0:

            positive_overlay[
                mask
            ] = [
                0.0,
                1.0,
                0.0,
                alpha
            ]


            combined_overlay[
                mask
            ] = [
                0.0,
                1.0,
                0.0,
                alpha
            ]


        # ----------------------------------------------------
        # RED = favors predicted writer
        # ----------------------------------------------------

        elif weight < 0:

            negative_overlay[
                mask
            ] = [
                1.0,
                0.0,
                0.0,
                alpha
            ]


            combined_overlay[
                mask
            ] = [
                1.0,
                0.0,
                0.0,
                alpha
            ]


    # ========================================================
    # SAVE ORIGINAL
    # ========================================================

    original_output = (
        error_dir /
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
        f"Actual: {actual_writer_id} | "
        f"Predicted: {predicted_writer_id}"
    )


    plt.tight_layout()


    plt.savefig(
        original_output,
        dpi=200,
        bbox_inches="tight"
    )


    plt.close()


    # ========================================================
    # SAVE COMBINED
    # ========================================================

    lime_output = (
        error_dir /
        "lime_contrastive_red_green.png"
    )


    plt.figure(
        figsize=(10, 12)
    )


    plt.imshow(
        original_array
    )


    plt.imshow(
        combined_overlay
    )


    plt.axis(
        "off"
    )


    plt.title(
        "Contrastive Image LIME\n"
        "Green = favors actual writer | "
        "Red = favors predicted writer"
    )


    plt.tight_layout()


    plt.savefig(
        lime_output,
        dpi=200,
        bbox_inches="tight"
    )


    plt.close()


    # ========================================================
    # SAVE GREEN REGIONS
    # ========================================================

    positive_output = (
        error_dir /
        "lime_actual_writer_green.png"
    )


    plt.figure(
        figsize=(10, 12)
    )


    plt.imshow(
        original_array
    )


    plt.imshow(
        positive_overlay
    )


    plt.axis(
        "off"
    )


    plt.title(
        "LIME Regions Favoring Actual Writer"
    )


    plt.tight_layout()


    plt.savefig(
        positive_output,
        dpi=200,
        bbox_inches="tight"
    )


    plt.close()


    # ========================================================
    # SAVE RED REGIONS
    # ========================================================

    negative_output = (
        error_dir /
        "lime_predicted_writer_red.png"
    )


    plt.figure(
        figsize=(10, 12)
    )


    plt.imshow(
        original_array
    )


    plt.imshow(
        negative_overlay
    )


    plt.axis(
        "off"
    )


    plt.title(
        "LIME Regions Favoring Predicted Writer"
    )


    plt.tight_layout()


    plt.savefig(
        negative_output,
        dpi=200,
        bbox_inches="tight"
    )


    plt.close()


    # ========================================================
    # PRINT
    # ========================================================

    print(
        "\nContrastive Image LIME complete."
    )

    print(
        "Results saved to:"
    )

    print(
        error_dir
    )


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)

print(
    "ALL MOBILENETV2 CONTRASTIVE IMAGE LIME "
    "ERROR ANALYSIS COMPLETE"
)

print("=" * 70)

print(
    f"\nProcessed "
    f"{len(selected_indices)} pages."
)

print(
    "\nResults directory:"
)

print(
    RESULTS_DIR
)

print(
    "\nEach error folder contains:"
)

print(
    "1. original_page.png"
)

print(
    "2. lime_contrastive_red_green.png"
)

print(
    "3. lime_actual_writer_green.png"
)

print(
    "4. lime_predicted_writer_red.png"
)

print(
    "5. image_lime_error_analysis.txt"
)