# ============================================================
# ML PIPELINE + LIME EXPLAINER - ALEXNET FEATURES
# ============================================================
#
# Purpose:
#   1. Load finalized page-level AlexNet features
#   2. Build ML pipelines
#   3. Train classical ML classifiers
#   4. Evaluate classifier performance
#   5. Compare classifiers
#   6. Apply LIME to the best classifier
#   7. Save LIME explanations
#
# IMPORTANT:
#   AlexNet is NOT trained here.
#   AlexNet was used only for feature extraction.
#
# Dataset:
#   200 pages
#   40 writers
#   160 train pages
#   40 test pages
#
# No validation set is used.
#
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
    f1_score,
    classification_report
)

from lime.lime_tabular import LimeTabularExplainer


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "AlexNet"

# Current finalized page-level feature location
CLASSIFIER_RESULTS_DIR = Path("../classifier_results")

# LIME output folder
RESULTS_DIR = Path("results")

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# LIME configuration
LIME_SAMPLE_INDEX = 0
LIME_NUM_FEATURES = 10
LIME_NUM_SAMPLES = 5000

RANDOM_STATE = 42


# ============================================================
# LOAD FINALIZED PAGE-LEVEL FEATURES
# ============================================================

print("=" * 70)
print("ALEXNET ML PIPELINE + LIME")
print("=" * 70)

print("\nLoading finalized page-level AlexNet features...")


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


# ============================================================
# DATASET INFORMATION
# ============================================================

print("\nDataset information:")

print(
    f"Training feature shape: {X_train.shape}"
)

print(
    f"Training label shape:   {y_train.shape}"
)

print(
    f"Testing feature shape:  {X_test.shape}"
)

print(
    f"Testing label shape:    {y_test.shape}"
)


# ============================================================
# BASIC CHECKS
# ============================================================

if X_train.shape != (160, 4096):

    raise ValueError(
        f"Expected training features "
        f"(160, 4096), got {X_train.shape}"
    )


if X_test.shape != (40, 4096):

    raise ValueError(
        f"Expected testing features "
        f"(40, 4096), got {X_test.shape}"
    )


if len(y_train) != 160:

    raise ValueError(
        f"Expected 160 training labels, "
        f"got {len(y_train)}"
    )


if len(y_test) != 40:

    raise ValueError(
        f"Expected 40 testing labels, "
        f"got {len(y_test)}"
    )


# ============================================================
# FEATURE NAMES
# ============================================================

feature_names = [
    f"AlexNet_Feature_{i + 1}"
    for i in range(
        X_train.shape[1]
    )
]


# ============================================================
# CLASSIFIER DEFINITIONS
# ============================================================
#
# These settings match the finalized AlexNet
# classical ML classifier experiment.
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
        ])
}


# ============================================================
# TRAIN AND EVALUATE CLASSIFIERS
# ============================================================

results = []

print("\n")
print("=" * 70)
print("TRAINING CLASSIFIERS")
print("=" * 70)


for name, pipeline in classifiers.items():

    print("\n" + "-" * 60)

    print(
        f"Training: {name}"
    )

    print("-" * 60)


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    pipeline.fit(
        X_train,
        y_train
    )


    # --------------------------------------------------------
    # TRAIN PREDICTIONS
    # --------------------------------------------------------

    train_predictions = pipeline.predict(
        X_train
    )


    # --------------------------------------------------------
    # TEST PREDICTIONS
    # --------------------------------------------------------

    test_predictions = pipeline.predict(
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


# ============================================================
# CREATE RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    "Test Accuracy",
    ascending=False
).reset_index(
    drop=True
)


# ============================================================
# PRINT FINAL RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("FINAL ML PIPELINE COMPARISON")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_path = (
    RESULTS_DIR /
    "pipeline_classifier_comparison.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

print(
    f"\nResults saved to:\n"
    f"{results_path}"
)


# ============================================================
# FIND BEST CLASSIFIER
# ============================================================

best_classifier_name = (
    results_df.iloc[0]["Classifier"]
)

best_test_accuracy = (
    results_df.iloc[0]["Test Accuracy"]
)

best_pipeline = classifiers[
    best_classifier_name
]


print("\n")
print("=" * 70)
print("BEST CLASSIFIER")
print("=" * 70)

print(
    f"\nBest classifier: "
    f"{best_classifier_name}"
)

print(
    f"Test Accuracy: "
    f"{best_test_accuracy * 100:.2f}%"
)


# ============================================================
# LIME EXPLANATION
# ============================================================

print("\n")
print("=" * 70)
print("LIME EXPLANATION")
print("=" * 70)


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


predicted_label = best_pipeline.predict(
    sample.reshape(1, -1)
)[0]


print(
    f"\nLIME sample index : "
    f"{LIME_SAMPLE_INDEX}"
)

print(
    f"Actual writer     : "
    f"{actual_label}"
)

print(
    f"Predicted writer  : "
    f"{predicted_label}"
)


# ------------------------------------------------------------
# LIME PREDICTION FUNCTION
# ------------------------------------------------------------
#
# IMPORTANT:
# Use the complete pipeline's predict_proba().
#
# This ensures that StandardScaler, when present,
# is applied before prediction.
# ------------------------------------------------------------

def predict_probability(
    data
):

    return best_pipeline.predict_proba(
        data
    )


# ------------------------------------------------------------
# GENERATE EXPLANATION
# ------------------------------------------------------------

explanation = explainer.explain_instance(

    sample,

    predict_probability,

    num_features=LIME_NUM_FEATURES,

    num_samples=LIME_NUM_SAMPLES
)


# ============================================================
# SAVE LIME HTML
# ============================================================

html_path = (
    RESULTS_DIR /
    f"lime_{best_classifier_name}"
    f"_sample_{LIME_SAMPLE_INDEX}.html"
)

explanation.save_to_file(
    str(html_path)
)


print(
    f"\nLIME HTML saved to:\n"
    f"{html_path}"
)


# ============================================================
# SAVE LIME TEXT
# ============================================================

txt_path = (
    RESULTS_DIR /
    f"lime_{best_classifier_name}"
    f"_sample_{LIME_SAMPLE_INDEX}.txt"
)


with open(
    txt_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "ALEXNET LIME EXPLANATION\n"
    )

    file.write(
        "=" * 60
        + "\n\n"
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
        f"Best classifier: "
        f"{best_classifier_name}\n\n"
    )

    file.write(
        "Top LIME features:\n"
    )

    file.write(
        "-" * 60
        + "\n"
    )

    for feature, weight in explanation.as_list():

        file.write(
            f"{feature}: "
            f"{weight:.6f}\n"
        )


print(
    f"LIME text saved to:\n"
    f"{txt_path}"
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n")
print("=" * 70)
print("ML PIPELINE + LIME COMPLETE")
print("=" * 70)

print(
    "\nThe pipeline used:"
)

print(
    "Page-level AlexNet features"
)

print(
    "        ↓"
)

print(
    "Classical ML classifiers"
)

print(
    "        ↓"
)

print(
    "Best classifier"
)

print(
    "        ↓"
)

print(
    "LIME explanation"
)

print("\nDone.")