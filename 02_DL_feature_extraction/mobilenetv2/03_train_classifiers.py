# ============================================================
# MobileNetV2 - Classical ML Classification
# ============================================================
#
# Pipeline:
#
# Patch features
#       ↓
# Mean pooling
#       ↓
# Page-level features
#       ↓
# Classical ML classifiers
#
# No validation split.
#
# 160 train pages
# 40 test pages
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

from xgboost import XGBClassifier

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

MODEL_NAME = "MobileNetV2"

FEATURE_DIR = Path("features")

RESULT_DIR = Path(
    "classifier_results"
)

EXPECTED_FEATURE_DIM = 1280


# ============================================================
# LOAD PATCH FEATURES
# ============================================================

print("=" * 70)
print(
    f"{MODEL_NAME} - Classical ML Classification"
)
print("=" * 70)


X_train_patches = np.load(
    FEATURE_DIR /
    "X_train_patches.npy"
)

y_train_patches = np.load(
    FEATURE_DIR /
    "y_train_patches.npy"
)

X_test_patches = np.load(
    FEATURE_DIR /
    "X_test_patches.npy"
)

y_test_patches = np.load(
    FEATURE_DIR /
    "y_test_patches.npy"
)


# ============================================================
# LOAD METADATA
# ============================================================

train_metadata = pd.read_csv(
    FEATURE_DIR /
    "train_patch_metadata.csv"
)

test_metadata = pd.read_csv(
    FEATURE_DIR /
    "test_patch_metadata.csv"
)


# ============================================================
# PATCH-LEVEL DATA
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


# ============================================================
# FEATURE DIMENSION CHECK
# ============================================================

if X_train_patches.shape[1] != EXPECTED_FEATURE_DIM:

    raise ValueError(
        f"Expected {EXPECTED_FEATURE_DIM} features, "
        f"got {X_train_patches.shape[1]}"
    )


if X_test_patches.shape[1] != EXPECTED_FEATURE_DIM:

    raise ValueError(
        f"Expected {EXPECTED_FEATURE_DIM} features, "
        f"got {X_test_patches.shape[1]}"
    )


# ============================================================
# PAGE FEATURE CREATION
# ============================================================

def create_page_features(
    X_patches,
    y_patches,
    metadata
):

    metadata = metadata.copy()

    # --------------------------------------------------------
    # IMPORTANT
    #
    # Page numbers repeat between writers.
    #
    # Therefore:
    #
    # writer + page
    #
    # is used as the unique page identifier.
    # --------------------------------------------------------

    metadata["page_id"] = (
        metadata["writer"]
        .astype(str)
        + "_page_"
        + metadata["page"]
        .astype(str)
    )


    page_features = []

    page_labels = []

    page_ids = []

    page_writers = []


    # --------------------------------------------------------
    # GROUP PATCHES BY UNIQUE PAGE
    # --------------------------------------------------------

    grouped = metadata.groupby(
        [
            "writer_id",
            "writer",
            "page",
            "page_id"
        ],
        sort=False
    )


    # --------------------------------------------------------
    # MEAN POOL
    # --------------------------------------------------------

    for (
        writer_id,
        writer,
        page,
        page_id
    ), group in grouped:

        indices = group.index.to_numpy()


        page_patch_features = (
            X_patches[indices]
        )


        page_feature = (
            page_patch_features.mean(
                axis=0
            )
        )


        page_features.append(
            page_feature
        )


        page_labels.append(
            writer_id
        )


        page_ids.append(
            page_id
        )


        page_writers.append(
            writer
        )


    page_features = np.array(
        page_features
    )


    page_labels = np.array(
        page_labels,
        dtype=np.int64
    )


    return (
        page_features,
        page_labels,
        page_ids,
        page_writers
    )


# ============================================================
# TRAIN PAGE FEATURES
# ============================================================

print()
print("=" * 70)
print("Creating TRAIN page-level features")
print("=" * 70)


(
    X_train,
    y_train,
    train_pages,
    train_writers
) = create_page_features(
    X_train_patches,
    y_train_patches,
    train_metadata
)


# ============================================================
# TEST PAGE FEATURES
# ============================================================

print()
print("=" * 70)
print("Creating TEST page-level features")
print("=" * 70)


(
    X_test,
    y_test,
    test_pages,
    test_writers
) = create_page_features(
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
    f"Train pages: {X_train.shape}"
)

print(
    f"Test pages : {X_test.shape}"
)

print(
    f"Unique train pages: "
    f"{len(train_pages)}"
)

print(
    f"Unique test pages : "
    f"{len(test_pages)}"
)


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
# CREATE RESULT DIRECTORY
# ============================================================

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# TRAIN AND EVALUATE
# ============================================================

results = []


for name, classifier in classifiers.items():

    print()
    print("=" * 60)
    print(
        f"TRAINING: {name}"
    )
    print("=" * 60)


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    classifier.fit(
        X_train,
        y_train
    )


    # --------------------------------------------------------
    # TRAIN PREDICTIONS
    # --------------------------------------------------------

    train_predictions = classifier.predict(
        X_train
    )


    # --------------------------------------------------------
    # TEST PREDICTIONS
    # --------------------------------------------------------

    test_predictions = classifier.predict(
        X_test
    )


    # --------------------------------------------------------
    # TRAIN ACCURACY
    # --------------------------------------------------------

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )


    # --------------------------------------------------------
    # TEST METRICS
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # STORE RESULTS
    # --------------------------------------------------------

    results.append({

        "Model":
            MODEL_NAME,

        "Classifier":
            name,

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


    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        test_predictions
    )


    # --------------------------------------------------------
    # SAVE CONFUSION MATRIX CSV
    # --------------------------------------------------------

    cm_df = pd.DataFrame(
        cm
    )


    cm_csv_path = (
        RESULT_DIR /
        f"confusion_matrix_{name}.csv"
    )


    cm_df.to_csv(
        cm_csv_path,
        index=False
    )


    # --------------------------------------------------------
    # SAVE CONFUSION MATRIX PNG
    # --------------------------------------------------------

    plt.figure(
        figsize=(12, 10)
    )


    plt.imshow(
        cm,
        interpolation="nearest"
    )


    plt.title(
        f"{MODEL_NAME} - "
        f"{name} Confusion Matrix"
    )


    plt.xlabel(
        "Predicted Writer"
    )


    plt.ylabel(
        "True Writer"
    )


    plt.colorbar()


    plt.tight_layout()


    cm_png_path = (
        RESULT_DIR /
        f"confusion_matrix_{name}.png"
    )


    plt.savefig(
        cm_png_path,
        dpi=300
    )


    plt.close()


# ============================================================
# FINAL RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(
    results
)


results_df = results_df.sort_values(
    by="Test Accuracy",
    ascending=False
)


print()
print("=" * 100)
print("FINAL CLASSIFICATION RESULTS")
print("=" * 100)


print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_df.to_csv(
    RESULT_DIR /
    "classification_results.csv",
    index=False
)


# ============================================================
# SAVE PAGE FEATURES
# ============================================================

np.save(
    RESULT_DIR /
    "X_train_pages.npy",
    X_train
)


np.save(
    RESULT_DIR /
    "y_train_pages.npy",
    y_train
)


np.save(
    RESULT_DIR /
    "X_test_pages.npy",
    X_test
)


np.save(
    RESULT_DIR /
    "y_test_pages.npy",
    y_test
)


# ============================================================
# SAVE PAGE METADATA
# ============================================================

train_page_metadata = pd.DataFrame({

    "page_id":
        train_pages,

    "writer":
        train_writers,

    "writer_id":
        y_train
})


test_page_metadata = pd.DataFrame({

    "page_id":
        test_pages,

    "writer":
        test_writers,

    "writer_id":
        y_test
})


train_page_metadata.to_csv(
    RESULT_DIR /
    "train_page_metadata.csv",
    index=False
)


test_page_metadata.to_csv(
    RESULT_DIR /
    "test_page_metadata.csv",
    index=False
)


# ============================================================
# COMPLETION
# ============================================================

print()
print("=" * 70)
print(
    f"{MODEL_NAME} CLASSICAL ML "
    "CLASSIFICATION COMPLETED"
)
print("=" * 70)


print(
    f"\nResults saved to: "
    f"{RESULT_DIR}"
)