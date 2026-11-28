# ============================================================
# EfficientNet-B0 Feature Classification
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
# Output:
#   classifier_results/
#       efficientnet_b0_classification_results.csv
#       confusion_matrix_<classifier>.csv
#       confusion_matrix_<classifier>.png
#       X_train_pages.npy
#       y_train_pages.npy
#       X_test_pages.npy
#       y_test_pages.npy
#       train_page_metadata.csv
#       test_page_metadata.csv
#
# Dataset:
#   200 pages
#   40 writers
#   160 train pages
#   40 test pages
#
# NO VALIDATION SET
# ============================================================


from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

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


# ============================================================
# XGBOOST
# ============================================================

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path("../../")

FEATURE_DIR = Path("features")

# Same output structure as AlexNet
RESULTS_DIR = Path("classifier_results")

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# EXPECTED FEATURE DIMENSION
# ============================================================

EXPECTED_FEATURE_DIM = 1280


# ============================================================
# LOAD PATCH FEATURES
# ============================================================

print("=" * 70)
print("LOADING EFFICIENTNET-B0 FEATURES")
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
# LOAD PATCH METADATA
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

print("\nPatch feature shapes:")
print("Train:", X_train_patches.shape)
print("Test :", X_test_patches.shape)

print("\nMetadata shapes:")
print("Train:", train_metadata.shape)
print("Test :", test_metadata.shape)


if X_train_patches.shape[1] != EXPECTED_FEATURE_DIM:

    raise ValueError(
        f"Expected train feature dimension "
        f"{EXPECTED_FEATURE_DIM}, "
        f"found {X_train_patches.shape[1]}"
    )


if X_test_patches.shape[1] != EXPECTED_FEATURE_DIM:

    raise ValueError(
        f"Expected test feature dimension "
        f"{EXPECTED_FEATURE_DIM}, "
        f"found {X_test_patches.shape[1]}"
    )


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
            f"in train metadata"
        )

    if column not in test_metadata.columns:

        raise ValueError(
            f"Missing column '{column}' "
            f"in test metadata"
        )


if len(X_train_patches) != len(train_metadata):

    raise ValueError(
        "Number of train features does not "
        "match train metadata"
    )


if len(X_test_patches) != len(test_metadata):

    raise ValueError(
        "Number of test features does not "
        "match test metadata"
    )


# ============================================================
# PAGE-LEVEL FEATURE CREATION
# ============================================================

def create_page_features(
    patch_features,
    patch_labels,
    metadata
):

    """
    Mean-pool all patch features belonging
    to the same writer + page.

    IMPORTANT:
    Page numbers repeat across writers.

    Therefore:
        writer_id + writer + page

    is used to uniquely identify a page.
    """

    page_features = []
    page_labels = []
    page_names = []


    grouped = metadata.groupby(
        [
            "writer_id",
            "writer",
            "page"
        ],
        sort=False
    )


    for (
        writer_id,
        writer,
        page
    ), group in grouped:

        indices = group.index.to_numpy()


        # ----------------------------------------------------
        # Mean-pool all patches belonging to this page
        # ----------------------------------------------------

        page_feature = patch_features[
            indices
        ].mean(
            axis=0
        )


        page_features.append(
            page_feature
        )


        # ----------------------------------------------------
        # Writer label
        # ----------------------------------------------------

        page_labels.append(
            int(writer_id)
        )


        # ----------------------------------------------------
        # Unique page name
        # ----------------------------------------------------

        page_names.append(
            f"{writer}/page_{page}"
        )


    page_features = np.asarray(
        page_features,
        dtype=np.float32
    )


    page_labels = np.asarray(
        page_labels,
        dtype=np.int64
    )


    page_names = np.asarray(
        page_names
    )


    return (
        page_features,
        page_labels,
        page_names
    )


# ============================================================
# CREATE PAGE-LEVEL FEATURES
# ============================================================

print("\n" + "=" * 70)
print("CREATING PAGE-LEVEL FEATURES")
print("=" * 70)


(
    X_train_pages,
    y_train_pages,
    train_page_names
) = create_page_features(
    X_train_patches,
    y_train_patches,
    train_metadata
)


(
    X_test_pages,
    y_test_pages,
    test_page_names
) = create_page_features(
    X_test_patches,
    y_test_patches,
    test_metadata
)


# ============================================================
# PAGE COUNT CHECK
# ============================================================

print("\nPage-level feature shapes:")

print(
    "Train pages:",
    X_train_pages.shape
)

print(
    "Test pages :",
    X_test_pages.shape
)


EXPECTED_TRAIN_PAGES = 160
EXPECTED_TEST_PAGES = 40


if X_train_pages.shape[0] != EXPECTED_TRAIN_PAGES:

    raise ValueError(
        f"Expected {EXPECTED_TRAIN_PAGES} "
        f"train pages, found "
        f"{X_train_pages.shape[0]}"
    )


if X_test_pages.shape[0] != EXPECTED_TEST_PAGES:

    raise ValueError(
        f"Expected {EXPECTED_TEST_PAGES} "
        f"test pages, found "
        f"{X_test_pages.shape[0]}"
    )


if X_train_pages.shape[1] != EXPECTED_FEATURE_DIM:

    raise ValueError(
        f"Expected {EXPECTED_FEATURE_DIM}-D "
        f"page features, found "
        f"{X_train_pages.shape[1]}"
    )


if X_test_pages.shape[1] != EXPECTED_FEATURE_DIM:

    raise ValueError(
        f"Expected {EXPECTED_FEATURE_DIM}-D "
        f"page features, found "
        f"{X_test_pages.shape[1]}"
    )


print("\nPage counts verified:")
print("Train pages:", len(X_train_pages))
print("Test pages :", len(X_test_pages))


# ============================================================
# CLASSIFIERS
# ============================================================

classifiers = {

    # --------------------------------------------------------
    # SVM RBF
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
    # SVM LINEAR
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
    # KNN 3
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
    # KNN 5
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

    "RandomForest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),


    # --------------------------------------------------------
    # LOGISTIC REGRESSION
    # --------------------------------------------------------

    "LogisticRegression": Pipeline([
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
    # GAUSSIAN NAIVE BAYES
    # --------------------------------------------------------

    "GaussianNB": GaussianNB(),


    # --------------------------------------------------------
    # DECISION TREE
    # --------------------------------------------------------

    "DecisionTree": DecisionTreeClassifier(
        max_depth=20,
        random_state=42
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

    "AdaBoost": AdaBoostClassifier(
        n_estimators=200,
        learning_rate=0.5,
        random_state=42
    )
}


# ============================================================
# XGBOOST
# ============================================================

if XGBOOST_AVAILABLE:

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

else:

    print(
        "\nWARNING: XGBoost is not installed."
    )

    print(
        "XGBoost will be skipped."
    )


# ============================================================
# TRAIN + EVALUATE
# ============================================================

print("\n" + "=" * 70)
print("TRAINING CLASSIFIERS")
print("=" * 70)


results = []


for classifier_name, classifier in classifiers.items():

    print("\n" + "-" * 70)

    print(
        f"Training: {classifier_name}"
    )

    print("-" * 70)


    # ========================================================
    # TRAIN
    # ========================================================

    classifier.fit(
        X_train_pages,
        y_train_pages
    )


    # ========================================================
    # TRAIN PREDICTIONS
    # ========================================================

    train_predictions = classifier.predict(
        X_train_pages
    )


    # ========================================================
    # TEST PREDICTIONS
    # ========================================================

    test_predictions = classifier.predict(
        X_test_pages
    )


    # ========================================================
    # TRAIN ACCURACY
    # ========================================================

    train_accuracy = accuracy_score(
        y_train_pages,
        train_predictions
    )


    # ========================================================
    # TEST METRICS
    # ========================================================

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


    # ========================================================
    # PRINT RESULTS
    # ========================================================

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


    # ========================================================
    # SAVE RESULT
    # ========================================================

    results.append({

        "Model":
            "EfficientNet-B0",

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


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(
        y_test_pages,
        test_predictions
    )


    # --------------------------------------------------------
    # Save confusion matrix CSV
    # --------------------------------------------------------

    cm_df = pd.DataFrame(
        cm
    )


    cm_csv_path = (
        RESULTS_DIR /
        f"confusion_matrix_{classifier_name}.csv"
    )


    cm_df.to_csv(
        cm_csv_path,
        index=False
    )


    # --------------------------------------------------------
    # Save confusion matrix PNG
    # --------------------------------------------------------

    plt.figure(
        figsize=(14, 12)
    )


    sns.heatmap(
        cm,
        cmap="Blues",
        annot=False,
        fmt="d",
        cbar=True
    )


    plt.title(
        f"EfficientNet-B0 - {classifier_name}"
    )


    plt.xlabel(
        "Predicted Writer"
    )


    plt.ylabel(
        "True Writer"
    )


    plt.tight_layout()


    cm_png_path = (
        RESULTS_DIR /
        f"confusion_matrix_{classifier_name}.png"
    )


    plt.savefig(
        cm_png_path,
        dpi=300,
        bbox_inches="tight"
    )


    plt.close()


# ============================================================
# RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    results
)


# ============================================================
# SORT BY TEST ACCURACY
# ============================================================

results_df = results_df.sort_values(
    by="Test Accuracy",
    ascending=False
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_path = (
    RESULTS_DIR /
    "efficientnet_b0_classification_results.csv"
)


results_df.to_csv(
    results_path,
    index=False
)


# ============================================================
# PRINT FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)

print(
    "EFFICIENTNET-B0 FINAL RESULTS"
)

print("=" * 70)


print(
    results_df.to_string(
        index=False
    )
)


print("\nResults saved to:")

print(
    results_path
)


# ============================================================
# SAVE PAGE-LEVEL FEATURES
# ============================================================

print("\n" + "=" * 70)
print("SAVING PAGE-LEVEL FEATURES")
print("=" * 70)


np.save(
    RESULTS_DIR /
    "X_train_pages.npy",
    X_train_pages
)


np.save(
    RESULTS_DIR /
    "y_train_pages.npy",
    y_train_pages
)


np.save(
    RESULTS_DIR /
    "X_test_pages.npy",
    X_test_pages
)


np.save(
    RESULTS_DIR /
    "y_test_pages.npy",
    y_test_pages
)


print(
    "Saved X_train_pages.npy"
)

print(
    "Saved y_train_pages.npy"
)

print(
    "Saved X_test_pages.npy"
)

print(
    "Saved y_test_pages.npy"
)


# ============================================================
# SAVE PAGE METADATA
# ============================================================

train_page_metadata = pd.DataFrame({

    "page_name":
        train_page_names,

    "writer_id":
        y_train_pages
})


test_page_metadata = pd.DataFrame({

    "page_name":
        test_page_names,

    "writer_id":
        y_test_pages
})


train_page_metadata.to_csv(
    RESULTS_DIR /
    "train_page_metadata.csv",
    index=False
)


test_page_metadata.to_csv(
    RESULTS_DIR /
    "test_page_metadata.csv",
    index=False
)


print(
    "Saved train_page_metadata.csv"
)

print(
    "Saved test_page_metadata.csv"
)


# ============================================================
# DONE
# ============================================================

print("\n" + "=" * 70)

print(
    "EFFICIENTNET-B0 CLASSIFICATION COMPLETE"
)

print("=" * 70)