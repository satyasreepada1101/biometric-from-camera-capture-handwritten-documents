# ============================================================
# AlexNet Feature Extraction - Classical ML Classification
# ============================================================
#
# Input:
#   features/X_train_patches.npy
#   features/y_train_patches.npy
#   features/X_test_patches.npy
#   features/y_test_patches.npy
#   features/train_patch_metadata.csv
#   features/test_patch_metadata.csv
#
# Process:
#   Patch features
#       ↓
#   Mean pooling by PAGE
#       ↓
#   Classical ML classifier
#       ↓
#   Page-level evaluation
#
# No validation set is used.
#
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

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "AlexNet"

FEATURE_DIR = Path("features")

RESULT_DIR = Path("classifier_results")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_FEATURE_DIM = 4096


# ============================================================
# LOAD FEATURES
# ============================================================

print("=" * 70)
print(f"{MODEL_NAME} - Classical ML Classification")
print("=" * 70)

X_train_patches = np.load(
    FEATURE_DIR / "X_train_patches.npy"
)

y_train_patches = np.load(
    FEATURE_DIR / "y_train_patches.npy"
)

X_test_patches = np.load(
    FEATURE_DIR / "X_test_patches.npy"
)

y_test_patches = np.load(
    FEATURE_DIR / "y_test_patches.npy"
)


# ============================================================
# LOAD METADATA
# ============================================================

train_metadata = pd.read_csv(
    FEATURE_DIR / "train_patch_metadata.csv"
)

test_metadata = pd.read_csv(
    FEATURE_DIR / "test_patch_metadata.csv"
)


# ============================================================
# BASIC CHECKS
# ============================================================

print()
print("Patch-level data:")

print(
    f"X_train: {X_train_patches.shape}"
)

print(
    f"y_train: {y_train_patches.shape}"
)

print(
    f"X_test : {X_test_patches.shape}"
)

print(
    f"y_test : {y_test_patches.shape}"
)


if X_train_patches.shape[1] != EXPECTED_FEATURE_DIM:
    raise ValueError(
        f"Expected {EXPECTED_FEATURE_DIM} features, "
        f"got {X_train_patches.shape[1]}"
    )

if X_test_patches.shape[1] != EXPECTED_FEATURE_DIM:
    raise ValueError(
        f"Expected {EXPECTED_FEATURE_DIM} test features, "
        f"got {X_test_patches.shape[1]}"
    )


if len(X_train_patches) != len(train_metadata):
    raise ValueError(
        "Number of train features does not match "
        "train metadata."
    )

if len(X_test_patches) != len(test_metadata):
    raise ValueError(
        "Number of test features does not match "
        "test metadata."
    )


# ============================================================
# PAGE-LEVEL FEATURE CREATION
# ============================================================

def create_page_features(
    X_patches,
    y_patches,
    metadata
):

    page_features = []
    page_labels = []
    page_names = []
    page_writers = []

    # --------------------------------------------------------
    # IMPORTANT:
    # A page is uniquely identified by:
    #     writer + page
    #
    # Page numbers repeat across writers.
    # --------------------------------------------------------

    metadata = metadata.copy()

    metadata["page_id"] = (
        metadata["writer"].astype(str)
        + "_page_"
        + metadata["page"].astype(str)
    )

    unique_pages = metadata["page_id"].unique()

    for page_id in unique_pages:

        indices = np.where(
            metadata["page_id"].values == page_id
        )[0]

        if len(indices) == 0:
            continue

        # ----------------------------------------------------
        # Mean-pool all patches belonging to this page
        # ----------------------------------------------------

        page_feature = np.mean(
            X_patches[indices],
            axis=0
        )

        # All patches from the same page should have
        # the same writer label
        page_label = y_patches[indices[0]]

        page_writer = metadata.iloc[
            indices[0]
        ]["writer"]

        original_page = metadata.iloc[
            indices[0]
        ]["page"]

        page_features.append(page_feature)

        page_labels.append(page_label)

        page_names.append(
            f"{page_writer}_page_{original_page}"
        )

        page_writers.append(page_writer)

    return (
        np.asarray(page_features),
        np.asarray(page_labels),
        np.asarray(page_names),
        np.asarray(page_writers)
    )


# ============================================================
# CREATE TRAIN PAGE FEATURES
# ============================================================

print()
print("=" * 70)
print("Creating TRAIN page-level features")
print("=" * 70)

X_train_pages, y_train_pages, train_pages, train_writers = \
    create_page_features(
        X_train_patches,
        y_train_patches,
        train_metadata
    )


# ============================================================
# CREATE TEST PAGE FEATURES
# ============================================================

print()
print("=" * 70)
print("Creating TEST page-level features")
print("=" * 70)

X_test_pages, y_test_pages, test_pages, test_writers = \
    create_page_features(
        X_test_patches,
        y_test_patches,
        test_metadata
    )


# ============================================================
# PAGE-LEVEL SANITY CHECK
# ============================================================

print()
print("Page-level data:")

print(
    f"Train pages: {X_train_pages.shape}"
)

print(
    f"Test pages : {X_test_pages.shape}"
)

print(
    f"Unique train pages: {len(train_pages)}"
)

print(
    f"Unique test pages : {len(test_pages)}"
)


# Expected dataset structure
if len(train_pages) != 160:
    raise ValueError(
        f"Expected 160 train pages, "
        f"found {len(train_pages)}"
    )

if len(test_pages) != 40:
    raise ValueError(
        f"Expected 40 test pages, "
        f"found {len(test_pages)}"
    )


# ============================================================
# CLASSIFIERS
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
# XGBOOST
# ============================================================

try:

    from xgboost import XGBClassifier

    classifiers["XGBoost"] = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        eval_metric="mlogloss"
    )

except ImportError:

    print()
    print(
        "WARNING: XGBoost is not installed."
    )

    print(
        "XGBoost will be skipped."
    )


# ============================================================
# TRAIN + EVALUATE
# ============================================================

results = []

all_predictions = {}


for classifier_name, classifier in classifiers.items():

    print()
    print("=" * 70)
    print(f"Training: {classifier_name}")
    print("=" * 70)

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    classifier.fit(
        X_train_pages,
        y_train_pages
    )

    # --------------------------------------------------------
    # TRAIN PREDICTION
    # --------------------------------------------------------

    train_predictions = classifier.predict(
        X_train_pages
    )

    # --------------------------------------------------------
    # TEST PREDICTION
    # --------------------------------------------------------

    test_predictions = classifier.predict(
        X_test_pages
    )

    # --------------------------------------------------------
    # TRAIN ACCURACY
    # --------------------------------------------------------

    train_accuracy = accuracy_score(
        y_train_pages,
        train_predictions
    )

    # --------------------------------------------------------
    # TEST METRICS
    # --------------------------------------------------------

    test_accuracy = accuracy_score(
        y_test_pages,
        test_predictions
    )

    test_precision = precision_score(
        y_test_pages,
        test_predictions,
        average="macro",
        zero_division=0
    )

    test_recall = recall_score(
        y_test_pages,
        test_predictions,
        average="macro",
        zero_division=0
    )

    test_f1 = f1_score(
        y_test_pages,
        test_predictions,
        average="macro",
        zero_division=0
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results.append({

        "Model":
            MODEL_NAME,

        "Classifier":
            classifier_name,

        "Train Accuracy":
            train_accuracy,

        "Test Accuracy":
            test_accuracy,

        "Test Precision":
            test_precision,

        "Test Recall":
            test_recall,

        "Test F1":
            test_f1
    })

    all_predictions[classifier_name] = \
        test_predictions

    # --------------------------------------------------------
    # PRINT
    # --------------------------------------------------------

    print(
        f"Train Accuracy : "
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
# RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Test Accuracy",
    ascending=False
).reset_index(drop=True)


# ============================================================
# SAVE RESULTS
# ============================================================

results_path = (
    RESULT_DIR /
    "classifier_comparison.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ============================================================
# PRINT FINAL RESULTS
# ============================================================

print()
print("=" * 70)
print("FINAL RESULTS")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)

print()
print(
    f"Results saved to:\n{results_path}"
)


# ============================================================
# SAVE PAGE-LEVEL FEATURES
# ============================================================

np.save(
    RESULT_DIR / "X_train_pages.npy",
    X_train_pages
)

np.save(
    RESULT_DIR / "y_train_pages.npy",
    y_train_pages
)

np.save(
    RESULT_DIR / "X_test_pages.npy",
    X_test_pages
)

np.save(
    RESULT_DIR / "y_test_pages.npy",
    y_test_pages
)


# ============================================================
# SAVE PAGE METADATA
# ============================================================

train_page_metadata = pd.DataFrame({
    "page_id": train_pages,
    "writer": train_writers,
    "writer_id": y_train_pages
})

test_page_metadata = pd.DataFrame({
    "page_id": test_pages,
    "writer": test_writers,
    "writer_id": y_test_pages
})


train_page_metadata.to_csv(
    RESULT_DIR / "train_page_metadata.csv",
    index=False
)

test_page_metadata.to_csv(
    RESULT_DIR / "test_page_metadata.csv",
    index=False
)


# ============================================================
# CONFUSION MATRIX FOR BEST CLASSIFIER
# ============================================================

best_classifier_name = results_df.iloc[0]["Classifier"]

best_predictions = all_predictions[
    best_classifier_name
]

cm = confusion_matrix(
    y_test_pages,
    best_predictions
)

plt.figure(
    figsize=(12, 10)
)

plt.imshow(cm)

plt.title(
    f"{MODEL_NAME} - "
    f"{best_classifier_name} "
    f"Confusion Matrix"
)

plt.xlabel("Predicted Writer")

plt.ylabel("True Writer")

plt.colorbar()

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "confusion_matrix_best.png",
    dpi=300
)

plt.close()


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("CLASSIFICATION COMPLETE")
print("=" * 70)

print(
    f"Best classifier: "
    f"{best_classifier_name}"
)

print(
    f"Best test accuracy: "
    f"{results_df.iloc[0]['Test Accuracy']:.4f}"
)

print("=" * 70)