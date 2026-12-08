# 03_train_classifiers.py
#
# Purpose:
#   1. Load ResNet50 patch-level features
#   2. Aggregate patches into page-level features
#   3. Train classical ML classifiers
#   4. Calculate train and test metrics
#   5. Compare classifier performance
#
# ResNet50 is NOT used for training here.
# ResNet50 was already used only for feature extraction.
#
# Page-level evaluation:
#   160 training pages
#   40 testing pages
#
# Page identity:
#   writer + page
#
# Feature aggregation:
#   Mean pooling of patch features


from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import AdaBoostClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

FEATURE_DIR = Path("features")

CLASSIFIER_RESULTS_DIR = Path(
    "classifier_results"
)

CLASSIFIER_RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD PATCH FEATURES
# ============================================================

print("=" * 60)
print("RESNET50 CLASSICAL MACHINE LEARNING")
print("=" * 60)

print("\nLoading ResNet50 features...")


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


print(
    "\nTrain patch features:",
    X_train_patches.shape
)

print(
    "Test patch features:",
    X_test_patches.shape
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
# CHECK METADATA
# ============================================================

required_columns = [
    "writer_id",
    "writer",
    "page",
    "split",
    "patch_path"
]

for column in required_columns:

    if column not in train_metadata.columns:

        raise ValueError(
            f"Missing column '{column}' "
            f"in train metadata."
        )

    if column not in test_metadata.columns:

        raise ValueError(
            f"Missing column '{column}' "
            f"in test metadata."
        )


# ============================================================
# PAGE FEATURE AGGREGATION
# ============================================================

def create_page_features(
    X_patches,
    metadata
):
    """
    Combine all patch features belonging
    to the same original page.

    Page identity is:

        writer + page

    Mean pooling is used:

        page_feature =
            mean(all patch features)
    """

    metadata = metadata.copy()

    metadata.reset_index(
        drop=True,
        inplace=True
    )

    page_features = []

    page_labels = []

    page_names = []


    # --------------------------------------------------------
    # Create unique page identifier
    #
    # Page numbers repeat between writers.
    #
    # Therefore:
    #
    # writer + page
    #
    # must be used.
    # --------------------------------------------------------

    metadata["page_id"] = (
        metadata["writer"].astype(str)
        + "_page_"
        + metadata["page"].astype(str)
    )


    # --------------------------------------------------------
    # Group patches belonging to each page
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
    # Mean-pool patches
    # --------------------------------------------------------

    for (
        writer_id,
        writer,
        page,
        page_id
    ), group in grouped:

        indices = group.index.to_numpy()


        # Features for this page
        page_patch_features = (
            X_patches[indices]
        )


        # Mean pooling
        page_feature = (
            page_patch_features.mean(
                axis=0
            )
        )


        page_features.append(
            page_feature
        )

        page_labels.append(
            int(writer_id)
        )

        page_names.append(
            str(page_id)
        )


    # --------------------------------------------------------
    # Convert to NumPy arrays
    # --------------------------------------------------------

    page_features = np.array(
        page_features,
        dtype=np.float32
    )

    page_labels = np.array(
        page_labels,
        dtype=np.int64
    )


    return (
        page_features,
        page_labels,
        page_names
    )


# ============================================================
# CREATE PAGE-LEVEL FEATURES
# ============================================================

print("\nAggregating training patches...")

X_train, y_train, train_pages = (
    create_page_features(
        X_train_patches,
        train_metadata
    )
)


print(
    "Training page feature shape:",
    X_train.shape
)

print(
    "Training labels shape:",
    y_train.shape
)


print("\nAggregating testing patches...")

X_test, y_test, test_pages = (
    create_page_features(
        X_test_patches,
        test_metadata
    )
)


print(
    "Testing page feature shape:",
    X_test.shape
)

print(
    "Testing labels shape:",
    y_test.shape
)


# ============================================================
# EXPECTED SHAPES
# ============================================================

print("\nExpected page-level shapes:")

print(
    "Training: 160 pages × 2048 features"
)

print(
    "Testing : 40 pages × 2048 features"
)


# ============================================================
# VALIDATE PAGE COUNTS
# ============================================================

if X_train.shape[0] != 160:

    raise RuntimeError(
        f"Expected 160 training pages, "
        f"but found {X_train.shape[0]}."
    )


if X_test.shape[0] != 40:

    raise RuntimeError(
        f"Expected 40 testing pages, "
        f"but found {X_test.shape[0]}."
    )


if X_train.shape[1] != 2048:

    raise RuntimeError(
        f"Expected 2048 ResNet features, "
        f"but found {X_train.shape[1]}."
    )


if X_test.shape[1] != 2048:

    raise RuntimeError(
        f"Expected 2048 ResNet features, "
        f"but found {X_test.shape[1]}."
    )


# ============================================================
# CLASSIFIERS
# ============================================================

classifiers = {

    # --------------------------------------------------------
    # SVM - RBF
    # --------------------------------------------------------

    "SVM_RBF": Pipeline([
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


    # --------------------------------------------------------
    # SVM - LINEAR
    # --------------------------------------------------------

    "SVM_LINEAR": Pipeline([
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


    # --------------------------------------------------------
    # KNN - 3
    # --------------------------------------------------------

    "KNN_3": Pipeline([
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


    # --------------------------------------------------------
    # KNN - 5
    # --------------------------------------------------------

    "KNN_5": Pipeline([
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


    # --------------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------------

    "RANDOM_FOREST": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),


    # --------------------------------------------------------
    # LOGISTIC REGRESSION
    # --------------------------------------------------------

    "LOGISTIC_REGRESSION": Pipeline([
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


    # --------------------------------------------------------
    # NAIVE BAYES
    # --------------------------------------------------------

    "NAIVE_BAYES": GaussianNB(),


    # --------------------------------------------------------
    # DECISION TREE
    # --------------------------------------------------------

    "DECISION_TREE": DecisionTreeClassifier(
        max_depth=20,
        random_state=42
    ),


    # --------------------------------------------------------
    # XGBOOST
    # --------------------------------------------------------

    "XGBOOST": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        eval_metric="mlogloss"
    ),


    # --------------------------------------------------------
    # MLP
    # --------------------------------------------------------

    "MLP": Pipeline([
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


    # --------------------------------------------------------
    # ADABOOST
    # --------------------------------------------------------

    "ADABOOST": AdaBoostClassifier(
        n_estimators=200,
        learning_rate=0.5,
        random_state=42
    )
}


# ============================================================
# TRAIN AND EVALUATE
# ============================================================

results = []


for name, classifier in classifiers.items():

    print("\n")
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


    # ========================================================
    # TRAIN ACCURACY
    # ========================================================

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )


    # ========================================================
    # TEST METRICS
    # ========================================================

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


    # ========================================================
    # PRINT METRICS
    # ========================================================

    print(
        f"\nTrain Accuracy : "
        f"{train_accuracy * 100:.2f}%"
    )

    print(
        f"Test Accuracy  : "
        f"{test_accuracy * 100:.2f}%"
    )

    print(
        f"Test Precision : "
        f"{test_precision * 100:.2f}%"
    )

    print(
        f"Test Recall    : "
        f"{test_recall * 100:.2f}%"
    )

    print(
        f"Test F1        : "
        f"{test_f1 * 100:.2f}%"
    )


    # ========================================================
    # CLASSIFICATION REPORT
    # ========================================================

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            test_predictions,
            zero_division=0
        )
    )


    # ========================================================
    # STORE RESULTS
    # ========================================================

    results.append(
        {
            "Model":
                "ResNet50",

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
        }
    )


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(
        y_test,
        test_predictions
    )


    # --------------------------------------------------------
    # Save confusion matrix CSV
    # --------------------------------------------------------

    cm_csv_path = (
        CLASSIFIER_RESULTS_DIR /
        f"{name}_confusion_matrix.csv"
    )


    pd.DataFrame(cm).to_csv(
        cm_csv_path,
        index=False
    )


    # --------------------------------------------------------
    # Save confusion matrix PNG
    # --------------------------------------------------------

    plt.figure(
        figsize=(14, 12)
    )

    plt.imshow(
        cm,
        interpolation="nearest"
    )

    plt.title(
        f"ResNet50 - Confusion Matrix - {name}"
    )

    plt.xlabel(
        "Predicted Writer"
    )

    plt.ylabel(
        "Actual Writer"
    )

    plt.colorbar()

    plt.tight_layout()


    confusion_png_path = (
        CLASSIFIER_RESULTS_DIR /
        f"{name}_confusion_matrix.png"
    )


    plt.savefig(
        confusion_png_path,
        dpi=200
    )

    plt.close()


    print(
        f"\nConfusion matrix CSV saved:"
    )

    print(
        cm_csv_path
    )

    print(
        f"Confusion matrix PNG saved:"
    )

    print(
        confusion_png_path
    )


# ============================================================
# RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(
    results
)


# Sort by Test Accuracy
results_df = results_df.sort_values(
    "Test Accuracy",
    ascending=False
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n")
print("=" * 60)
print("FINAL RESNET50 CLASSIFIER COMPARISON")
print("=" * 60)

print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE STANDARDIZED RESULTS
# ============================================================

results_path = (
    CLASSIFIER_RESULTS_DIR /
    "classifier_results.csv"
)


results_df.to_csv(
    results_path,
    index=False
)


print(
    f"\nResults saved to:"
)

print(
    results_path
)


# ============================================================
# SAVE PAGE-LEVEL FEATURES
# ============================================================

np.save(
    CLASSIFIER_RESULTS_DIR /
    "X_train_page.npy",
    X_train
)

np.save(
    CLASSIFIER_RESULTS_DIR /
    "y_train_page.npy",
    y_train
)

np.save(
    CLASSIFIER_RESULTS_DIR /
    "X_test_page.npy",
    X_test
)

np.save(
    CLASSIFIER_RESULTS_DIR /
    "y_test_page.npy",
    y_test
)


# ============================================================
# SAVE PAGE METADATA
# ============================================================

train_page_metadata = pd.DataFrame({
    "page_id": train_pages,
    "writer_id": y_train
})


test_page_metadata = pd.DataFrame({
    "page_id": test_pages,
    "writer_id": y_test
})


train_page_metadata.to_csv(
    CLASSIFIER_RESULTS_DIR /
    "train_page_metadata.csv",
    index=False
)


test_page_metadata.to_csv(
    CLASSIFIER_RESULTS_DIR /
    "test_page_metadata.csv",
    index=False
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n")
print("=" * 60)
print("RESNET50 CLASSIFIER PIPELINE COMPLETE")
print("=" * 60)

print(
    "\nTrain pages:",
    X_train.shape
)

print(
    "Test pages:",
    X_test.shape
)

print(
    "\nResults file:"
)

print(
    results_path
)