# ============================================================
# TABULAR LIME EXPLAINER - EFFICIENTNET-B0 FEATURES
# ============================================================
#
# Purpose:
#   1. Load finalized page-level EfficientNet-B0 features
#   2. Load existing classifier results
#   3. Select the best classifier
#   4. Recreate the best classifier
#   5. Apply Tabular LIME
#   6. Save LIME explanation
#
# IMPORTANT:
#   EfficientNet-B0 is NOT trained here.
#   EfficientNet-B0 was used only for feature extraction.
#
# Dataset:
#   200 pages
#   40 writers
#   160 train pages
#   40 test pages
#
# Page-level feature dimension:
#   1280
#
# No validation set is used.
#
# This is the EfficientNet-B0 version of the
# finalized AlexNet Tabular LIME pipeline.
# ============================================================


# ============================================================
# IMPORTS
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd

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

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from lime.lime_tabular import LimeTabularExplainer


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "EfficientNet-B0"

EXPECTED_FEATURE_DIM = 1280

# Same settings as the AlexNet Tabular LIME pipeline
LIME_SAMPLE_INDEX = 0
LIME_NUM_FEATURES = 10
LIME_NUM_SAMPLES = 5000

RANDOM_STATE = 42


# ============================================================
# PATHS
# ============================================================

# Current file:
#
# efficientnet_b0/
# └── ml_pipeline_lime/
#     └── tabular_lime_efficientnet.py
#
# Therefore:
#
# SCRIPT_DIR
#     = efficientnet_b0/ml_pipeline_lime
#
# EFFICIENTNET_DIR
#     = efficientnet_b0
#
# CLASSIFIER_RESULTS_DIR
#     = efficientnet_b0/classifier_results

SCRIPT_DIR = Path(
    __file__
).resolve().parent


EFFICIENTNET_DIR = (
    SCRIPT_DIR.parent
)


CLASSIFIER_RESULTS_DIR = (
    EFFICIENTNET_DIR
    / "classifier_results"
)


RESULTS_DIR = (
    SCRIPT_DIR
    / "results"
)


RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# PRINT HEADER
# ============================================================

print("=" * 70)

print(
    "EFFICIENTNET-B0 ML PIPELINE + TABULAR LIME"
)

print("=" * 70)

print(
    "\nScript directory:"
)

print(
    SCRIPT_DIR
)

print(
    "\nEfficientNet-B0 directory:"
)

print(
    EFFICIENTNET_DIR
)

print(
    "\nClassifier results directory:"
)

print(
    CLASSIFIER_RESULTS_DIR
)

print(
    "\nLIME results directory:"
)

print(
    RESULTS_DIR
)


# ============================================================
# LOAD FINALIZED PAGE-LEVEL FEATURES
# ============================================================

print(
    "\nLoading finalized page-level "
    "EfficientNet-B0 features..."
)


X_train = np.load(
    CLASSIFIER_RESULTS_DIR
    / "X_train_pages.npy"
)


y_train = np.load(
    CLASSIFIER_RESULTS_DIR
    / "y_train_pages.npy"
)


X_test = np.load(
    CLASSIFIER_RESULTS_DIR
    / "X_test_pages.npy"
)


y_test = np.load(
    CLASSIFIER_RESULTS_DIR
    / "y_test_pages.npy"
)


# ============================================================
# DATASET INFORMATION
# ============================================================

print(
    "\nDataset information:"
)

print(
    f"Training feature shape: "
    f"{X_train.shape}"
)

print(
    f"Training label shape:   "
    f"{y_train.shape}"
)

print(
    f"Testing feature shape:  "
    f"{X_test.shape}"
)

print(
    f"Testing label shape:    "
    f"{y_test.shape}"
)


# ============================================================
# BASIC CHECKS
# ============================================================

if X_train.shape != (
    160,
    EXPECTED_FEATURE_DIM
):

    raise ValueError(
        f"\nExpected training features "
        f"(160, {EXPECTED_FEATURE_DIM}), "
        f"got {X_train.shape}"
    )


if X_test.shape != (
    40,
    EXPECTED_FEATURE_DIM
):

    raise ValueError(
        f"\nExpected testing features "
        f"(40, {EXPECTED_FEATURE_DIM}), "
        f"got {X_test.shape}"
    )


if len(y_train) != 160:

    raise ValueError(
        f"\nExpected 160 training labels, "
        f"got {len(y_train)}"
    )


if len(y_test) != 40:

    raise ValueError(
        f"\nExpected 40 testing labels, "
        f"got {len(y_test)}"
    )


# ============================================================
# FEATURE NAMES
# ============================================================

feature_names = [

    f"EfficientNet_Feature_{i + 1}"

    for i in range(
        X_train.shape[1]
    )

]


# ============================================================
# LOAD TEST PAGE METADATA
# ============================================================
#
# Your actual metadata contains:
#
#   page_name
#   writer_id
#
# No page_id or writer column is assumed.
# ============================================================

test_metadata_path = (
    CLASSIFIER_RESULTS_DIR
    / "test_page_metadata.csv"
)


if not test_metadata_path.exists():

    raise FileNotFoundError(
        "\nTest page metadata not found:\n"
        f"{test_metadata_path}"
    )


test_metadata = pd.read_csv(
    test_metadata_path
)


print(
    "\nTest metadata shape:",
    test_metadata.shape
)

print(
    "Test metadata columns:",
    test_metadata.columns.tolist()
)


# ============================================================
# METADATA CHECK
# ============================================================

if "page_name" not in test_metadata.columns:

    raise ValueError(
        "\nExpected 'page_name' column "
        "in test_page_metadata.csv.\n"
        f"Available columns: "
        f"{test_metadata.columns.tolist()}"
    )


if "writer_id" not in test_metadata.columns:

    raise ValueError(
        "\nExpected 'writer_id' column "
        "in test_page_metadata.csv.\n"
        f"Available columns: "
        f"{test_metadata.columns.tolist()}"
    )


if len(test_metadata) != len(X_test):

    raise ValueError(
        "\nMetadata and test feature counts "
        "do not match.\n"
        f"Metadata rows: {len(test_metadata)}\n"
        f"Test features: {len(X_test)}"
    )


# ============================================================
# VERIFY METADATA LABEL ORDER
# ============================================================

metadata_writer_ids = (
    test_metadata[
        "writer_id"
    ]
    .astype(int)
    .to_numpy()
)


if not np.array_equal(
    metadata_writer_ids,
    y_test
):

    raise ValueError(
        "\nThe writer_id order in "
        "test_page_metadata.csv does not "
        "match y_test_pages.npy."
    )


print(
    "Metadata order verified."
)


# ============================================================
# LOAD CLASSIFICATION RESULTS
# ============================================================

print(
    "\nLoading existing classification results..."
)


# Your current EfficientNet result file
classification_results_path = (
    CLASSIFIER_RESULTS_DIR
    / "efficientnet_b0_classification_results.csv"
)


# Support the generic filename as well
# in case the classifier script saved it that way.

if not classification_results_path.exists():

    alternative_path = (
        CLASSIFIER_RESULTS_DIR
        / "classification_results.csv"
    )

    if alternative_path.exists():

        classification_results_path = (
            alternative_path
        )


if not classification_results_path.exists():

    raise FileNotFoundError(
        "\nClassification results file not found.\n"
        "Expected:\n"
        f"{CLASSIFIER_RESULTS_DIR / 'efficientnet_b0_classification_results.csv'}\n"
        "or:\n"
        f"{CLASSIFIER_RESULTS_DIR / 'classification_results.csv'}"
    )


results_df = pd.read_csv(
    classification_results_path
)


print(
    "\nClassification results file:"
)

print(
    classification_results_path
)

print(
    "\nClassification result columns:"
)

print(
    results_df.columns.tolist()
)


# ============================================================
# CHECK RESULT COLUMNS
# ============================================================

if "Classifier" not in results_df.columns:

    raise ValueError(
        "\n'Classifier' column not found "
        "in classification results."
    )


if "Test Accuracy" not in results_df.columns:

    raise ValueError(
        "\n'Test Accuracy' column not found "
        "in classification results."
    )


# ============================================================
# SORT CLASSIFICATION RESULTS
# ============================================================

results_df = results_df.sort_values(
    "Test Accuracy",
    ascending=False
).reset_index(
    drop=True
)


# ============================================================
# BEST CLASSIFIER
# ============================================================

best_classifier_name = (
    results_df.iloc[0]["Classifier"]
)


best_test_accuracy = (
    results_df.iloc[0]["Test Accuracy"]
)


print(
    "\n"
)

print(
    "=" * 70
)

print(
    "BEST CLASSIFIER"
)

print(
    "=" * 70
)

print(
    f"\nBest classifier: "
    f"{best_classifier_name}"
)

print(
    f"Test Accuracy: "
    f"{best_test_accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFIER DEFINITIONS
# ============================================================
#
# These are the same classifier configurations used
# in the existing classical ML pipeline.
#
# probability=True is required for LIME.
# ============================================================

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
                    probability=True,
                    random_state=RANDOM_STATE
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
                    probability=True,
                    random_state=RANDOM_STATE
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

        Pipeline([
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ]),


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
                    random_state=RANDOM_STATE
                )
            )
        ]),


    "GaussianNB":

        Pipeline([
            (
                "classifier",
                GaussianNB()
            )
        ]),


    "DecisionTree":

        Pipeline([
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=20,
                    random_state=RANDOM_STATE
                )
            )
        ]),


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
                    random_state=RANDOM_STATE
                )
            )
        ]),


    "AdaBoost":

        Pipeline([
            (
                "classifier",
                AdaBoostClassifier(
                    n_estimators=200,
                    learning_rate=0.5,
                    random_state=RANDOM_STATE
                )
            )
        ]),


    "XGBoost":

        Pipeline([
            (
                "classifier",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    eval_metric="mlogloss"
                )
            )
        ])
}


# ============================================================
# CHECK BEST CLASSIFIER
# ============================================================

if best_classifier_name not in classifiers:

    raise ValueError(
        "\nBest classifier found in the "
        "results file is not defined in this script.\n"
        f"Classifier: {best_classifier_name}\n"
        f"Available classifiers: "
        f"{list(classifiers.keys())}"
    )


# ============================================================
# GET BEST PIPELINE
# ============================================================

best_pipeline = classifiers[
    best_classifier_name
]


# ============================================================
# FIT BEST CLASSIFIER
# ============================================================

print(
    "\n"
)

print(
    "=" * 70
)

print(
    "FITTING BEST CLASSIFIER"
)

print(
    "=" * 70
)


print(
    f"\nClassifier: "
    f"{best_classifier_name}"
)


best_pipeline.fit(
    X_train,
    y_train
)


print(
    "Classifier fitted."
)


# ============================================================
# VERIFY CLASSIFIER
# ============================================================

train_predictions = (
    best_pipeline.predict(
        X_train
    )
)


test_predictions = (
    best_pipeline.predict(
        X_test
    )
)


train_accuracy = accuracy_score(
    y_train,
    train_predictions
)


test_accuracy = accuracy_score(
    y_test,
    test_predictions
)


test_precision = precision_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)


test_recall = recall_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)


test_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)


print(
    "\n"
)

print(
    "=" * 70
)

print(
    "CLASSIFIER VERIFICATION"
)

print(
    "=" * 70
)


print(
    f"\nTrain Accuracy : "
    f"{train_accuracy:.4f}"
)


print(
    f"Test Accuracy  : "
    f"{test_accuracy:.4f}"
)


print(
    f"Test Precision : "
    f"{test_precision:.4f}"
)


print(
    f"Test Recall    : "
    f"{test_recall:.4f}"
)


print(
    f"Test F1        : "
    f"{test_f1:.4f}"
)


# ============================================================
# CREATE LIME EXPLAINER
# ============================================================

print(
    "\n"
)

print(
    "=" * 70
)

print(
    "LIME EXPLANATION"
)

print(
    "=" * 70
)


# ------------------------------------------------------------
# CHECK SAMPLE INDEX
# ------------------------------------------------------------

if (
    LIME_SAMPLE_INDEX < 0
    or
    LIME_SAMPLE_INDEX >= len(X_test)
):

    raise IndexError(
        f"LIME_SAMPLE_INDEX must be between "
        f"0 and {len(X_test) - 1}"
    )


# ------------------------------------------------------------
# CREATE LIME EXPLAINER
# ------------------------------------------------------------

explainer = LimeTabularExplainer(

    training_data=X_train,

    feature_names=feature_names,

    class_names=[
        str(label)
        for label
        in sorted(
            np.unique(y_train)
        )
    ],

    mode="classification",

    discretize_continuous=True,

    random_state=RANDOM_STATE
)


# ------------------------------------------------------------
# SELECT TEST SAMPLE
# ------------------------------------------------------------

sample = X_test[
    LIME_SAMPLE_INDEX
]


actual_label = y_test[
    LIME_SAMPLE_INDEX
]


predicted_label = (
    best_pipeline.predict(
        sample.reshape(1, -1)
    )[0]
)


# ------------------------------------------------------------
# GET PAGE INFORMATION
# ------------------------------------------------------------

sample_page_name = (
    test_metadata.iloc[
        LIME_SAMPLE_INDEX
    ]["page_name"]
)


sample_writer_id = (
    test_metadata.iloc[
        LIME_SAMPLE_INDEX
    ]["writer_id"]
)


print(
    f"\nLIME sample index : "
    f"{LIME_SAMPLE_INDEX}"
)


print(
    f"Page name         : "
    f"{sample_page_name}"
)


print(
    f"Actual writer     : "
    f"{actual_label}"
)


print(
    f"Metadata writer   : "
    f"{sample_writer_id}"
)


print(
    f"Predicted writer  : "
    f"{predicted_label}"
)


# ============================================================
# LIME PREDICTION FUNCTION
# ============================================================
#
# IMPORTANT:
# Use the complete pipeline's predict_proba().
#
# This ensures StandardScaler, when present,
# is applied before prediction.
# ============================================================

def predict_probability(
    data
):

    return best_pipeline.predict_proba(
        data
    )

# ============================================================
# GENERATE LIME EXPLANATION
# ============================================================

print(
    "\nGenerating LIME explanation..."
)


# Get the class index corresponding to the predicted writer.
#
# LIME uses class POSITION/INDEX internally, while the
# classifier uses the actual writer ID as the class label.
predicted_class_index = list(
    best_pipeline.classes_
).index(
    predicted_label
)


print(
    f"LIME predicted class index: "
    f"{predicted_class_index}"
)


explanation = (
    explainer.explain_instance(

        sample,

        predict_probability,

        labels=(
            predicted_class_index,
        ),

        num_features=LIME_NUM_FEATURES,

        num_samples=LIME_NUM_SAMPLES
    )
)


# ============================================================
# SAVE LIME HTML
# ============================================================

html_path = (
    RESULTS_DIR
    / f"lime_{best_classifier_name}"
    f"_sample_{LIME_SAMPLE_INDEX}.html"
)


explanation.save_to_file(
    str(html_path)
)


print(
    f"\nLIME HTML saved to:"
)

print(
    html_path
)


# ============================================================
# SAVE LIME TEXT
# ============================================================

txt_path = (
    RESULTS_DIR
    / f"lime_{best_classifier_name}"
    f"_sample_{LIME_SAMPLE_INDEX}.txt"
)


with open(
    txt_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "EFFICIENTNET-B0 TABULAR LIME EXPLANATION\n"
    )

    file.write(
        "=" * 70
        + "\n\n"
    )


    file.write(
        f"Page name: "
        f"{sample_page_name}\n"
    )


    file.write(
        f"Sample index: "
        f"{LIME_SAMPLE_INDEX}\n"
    )


    file.write(
        f"Actual writer: "
        f"{actual_label}\n"
    )


    file.write(
        f"Predicted writer: "
        f"{predicted_label}\n"
    )


    file.write(
        f"Classifier: "
        f"{best_classifier_name}\n"
    )


    file.write(
        f"Stored test accuracy: "
        f"{best_test_accuracy:.6f}\n"
    )


    file.write(
        f"Verified test accuracy: "
        f"{test_accuracy:.6f}\n"
    )


    file.write(
        "\n"
    )


    file.write(
        "=" * 70
        + "\n"
    )


    file.write(
        "TOP LIME FEATURES\n"
    )


    file.write(
        "=" * 70
        + "\n\n"
    )


    # --------------------------------------------------------
    # Determine the predicted class index
    # --------------------------------------------------------

    explanation_list = (
    explanation.as_list(
        label=predicted_class_index
    )
)


    for rank, (
        feature,
        weight
    ) in enumerate(
        explanation_list,
        start=1
    ):

        file.write(
            f"{rank:02d}. "
            f"{feature} : "
            f"{weight:+.8f}\n"
        )


# ============================================================
# PRINT LIME FEATURES
# ============================================================

print(
    "\n"
)

print(
    "=" * 70
)

print(
    "TOP LIME FEATURES"
)

print(
    "=" * 70
)


for rank, (
    feature,
    weight
) in enumerate(
    explanation_list,
    start=1
):

    print(
        f"{rank:02d}. "
        f"{feature} : "
        f"{weight:+.8f}"
    )


# ============================================================
# FINAL MESSAGE
# ============================================================

print(
    "\n"
)

print(
    "=" * 70
)

print(
    "TABULAR LIME COMPLETED"
)

print(
    "=" * 70
)


print(
    "\nHTML output:"
)

print(
    html_path
)


print(
    "\nText output:"
)

print(
    txt_path
)