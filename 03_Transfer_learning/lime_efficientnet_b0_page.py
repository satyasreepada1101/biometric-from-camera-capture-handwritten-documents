
import os
import random
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import models, transforms
from lime.lime_image import LimeImageExplainer
from skimage.segmentation import mark_boundaries, slic


# ============================================================
# SETTINGS
# ============================================================

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, ".."))

CSV_PATH = os.path.join(
    PROJECT_ROOT, "patch_dataset", "metadata.csv"
)

OUTPUT_DIR = os.path.join(
    HERE, "lime_results", "efficientnet_b0"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_TEST_IMAGES = 5
LIME_NUM_SAMPLES = 1000
NUM_FEATURES = 10
BATCH_SIZE = 32
IMAGE_SIZE = 224
PATCHES_PER_ROW = 5
SEGMENTS_PER_PATCH = 50
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# PREPROCESSING
# ============================================================

normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)


# ============================================================
# CHECKPOINT PATHS
# ============================================================

CHECKPOINTS = {

    "Baseline": os.path.join(
        HERE, "baseline models", "efficientnet_b0",
        "efficientnet_b0_writer_classifier.pth"
    ),

    "Partial_Fine_Tuning": os.path.join(
        HERE, "partial fine tuning models",
        "efficientnet_b0",
        "efficientnet_b0_partial_finetuned.pth"
    ),

    "Full_Fine_Tuning": os.path.join(
        HERE, "full fine tuning models",
        "efficientnet_b0", "output",
        "efficientnet_b0_full_finetuned.pth"
    ),

    "Rotation": os.path.join(
        HERE, "augmentation models",
        "efficientnet_b0", "rotation",
        "efficientnet_b0_rotation_writer_classifier.pth"
    ),

    "Translation": os.path.join(
        HERE, "augmentation models",
        "efficientnet_b0", "translation",
        "efficientnet_b0_translation_writer_classifier.pth"
    ),

    "Scaling": os.path.join(
        HERE, "augmentation models",
        "efficientnet_b0", "scaling",
        "efficientnet_b0_scaling_writer_classifier.pth"
    ),

    "Brightness_Contrast": os.path.join(
        HERE, "augmentation models",
        "efficientnet_b0", "brightness_contrast",
        "efficientnet_b0_brightness_contrast_writer_classifier.pth"
    ),

    "Combined_Augmentation": os.path.join(
        HERE, "augmentation models",
        "combined_augmentation", "efficientnet_b0",
        "efficientnet_b0_combined_augmented.pth"
    )
}


# ============================================================
# LOAD TEST DATA
# ============================================================

df = pd.read_csv(CSV_PATH)

df = df[df["kept"] == 1].copy()

df["filepath"] = df["patch_path"].apply(
    lambda p: os.path.normpath(
        os.path.join(PROJECT_ROOT, p)
    )
)

df = df[df["filepath"].apply(os.path.isfile)].copy()

test_df = df[df["split"] == "test"].copy()

if test_df.empty:
    raise ValueError("No test images found.")

# Select the same five pages for all experiments.
available_pages = (
    test_df[["writer", "page"]]
    .drop_duplicates()
    .sort_values(["writer", "page"])
)

test_pages = available_pages.sample(
    n=min(NUM_TEST_IMAGES, len(available_pages)),
    random_state=SEED
).reset_index(drop=True)

print("\nSelected test pages:", len(test_pages))


# ============================================================
# LOAD EFFICIENTNET-B0
# ============================================================

def load_model(checkpoint_path):

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found:\n{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    writer_to_idx = checkpoint["writer_to_idx"]
    num_classes = checkpoint["num_classes"]

    model = models.efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        num_classes
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    idx_to_writer = {
        int(index): writer
        for index, writer in checkpoint["idx_to_writer"].items()
    }

    return model, writer_to_idx, idx_to_writer


# ============================================================
# LOAD ALL PATCHES BELONGING TO A PAGE
# ============================================================

def load_page_patches(page_df):

    patches = []

    for image_path in page_df["filepath"]:

        with Image.open(image_path) as img:

            image = img.convert("RGB").resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )

            image_array = (
                np.asarray(image, dtype=np.float32) / 255.0
            )

            patches.append(image_array)

    if not patches:
        raise ValueError(
            "No patches found for the selected page."
        )

    return np.stack(patches)


# ============================================================
# CREATE PAGE MOSAIC
# ============================================================

def create_page_mosaic(patches):

    patch_count = len(patches)

    columns = min(PATCHES_PER_ROW, patch_count)

    rows = math.ceil(patch_count / columns)

    mosaic = np.zeros(
        (
            rows * IMAGE_SIZE,
            columns * IMAGE_SIZE,
            3
        ),
        dtype=np.float32
    )

    for index, patch in enumerate(patches):

        row = index // columns
        column = index % columns

        y1 = row * IMAGE_SIZE
        x1 = column * IMAGE_SIZE

        mosaic[
            y1:y1 + IMAGE_SIZE,
            x1:x1 + IMAGE_SIZE
        ] = patch

    return mosaic, rows, columns


# ============================================================
# PAGE SEGMENTATION FUNCTION FOR LIME
# ============================================================

def create_page_segmentation(rows, columns, patch_count):

    def segmentation_fn(mosaic):

        segments = np.zeros(
            mosaic.shape[:2],
            dtype=np.int32
        )

        segment_offset = 0

        for index in range(patch_count):

            row = index // columns
            column = index % columns

            y1 = row * IMAGE_SIZE
            x1 = column * IMAGE_SIZE

            patch = mosaic[
                y1:y1 + IMAGE_SIZE,
                x1:x1 + IMAGE_SIZE
            ]

            patch_segments = slic(
                patch,
                n_segments=SEGMENTS_PER_PATCH,
                compactness=10,
                start_label=0,
                channel_axis=-1
            )

            patch_segments = patch_segments.astype(
                np.int32
            )

            patch_segments += segment_offset

            segments[
                y1:y1 + IMAGE_SIZE,
                x1:x1 + IMAGE_SIZE
            ] = patch_segments

            segment_offset = int(patch_segments.max()) + 1

        return segments

    return segmentation_fn


# ============================================================
# PAGE-LEVEL LIME PREDICTION FUNCTION
# ============================================================

def create_page_predict_function(
    model,
    patch_count,
    rows,
    columns
):

    def predict_fn(mosaics):

        all_patch_tensors = []

        for mosaic in mosaics:

            for index in range(patch_count):

                row = index // columns
                column = index % columns

                y1 = row * IMAGE_SIZE
                x1 = column * IMAGE_SIZE

                patch = mosaic[
                    y1:y1 + IMAGE_SIZE,
                    x1:x1 + IMAGE_SIZE
                ]

                patch = np.asarray(
                    patch, dtype=np.float32
                )

                patch = np.clip(patch, 0, 1)

                tensor = torch.from_numpy(
                    patch.transpose(2, 0, 1)
                ).float()

                tensor = normalize(tensor)

                all_patch_tensors.append(tensor)

        all_patch_tensors = torch.stack(
            all_patch_tensors
        )

        patch_predictions = []

        with torch.no_grad():

            for start in range(
                0, len(all_patch_tensors), BATCH_SIZE
            ):

                batch = all_patch_tensors[
                    start:start + BATCH_SIZE
                ].to(device)

                outputs = model(batch)

                probabilities = torch.softmax(
                    outputs, dim=1
                )

                patch_predictions.append(
                    probabilities.cpu().numpy()
                )

        patch_predictions = np.concatenate(
            patch_predictions, axis=0
        )

        # Reshape predictions into:
        # number of pages x patches per page x classes.
        patch_predictions = patch_predictions.reshape(
            len(mosaics),
            patch_count,
            -1
        )

        # Average patch probabilities for each page.
        page_predictions = np.mean(
            patch_predictions,
            axis=1
        )

        return page_predictions

    return predict_fn


# ============================================================
# GENERATE PAGE-LEVEL LIME EXPLANATIONS
# ============================================================

explainer = LimeImageExplainer(random_state=SEED)

all_results = []

for experiment, checkpoint_path in CHECKPOINTS.items():

    print("\n" + "=" * 60)
    print("EXPERIMENT:", experiment)
    print("=" * 60)

    model, writer_to_idx, idx_to_writer = load_model(
        checkpoint_path
    )

    experiment_dir = os.path.join(
        OUTPUT_DIR, experiment
    )

    os.makedirs(experiment_dir, exist_ok=True)

    for image_number, page_row in test_pages.iterrows():

        actual_writer = page_row["writer"]
        page_id = page_row["page"]

        # Retrieve every test patch belonging to this page.
        page_df = test_df[
            (test_df["writer"] == actual_writer) &
            (test_df["page"] == page_id)
        ].sort_values("filepath").reset_index(drop=True)

        patches = load_page_patches(page_df)

        patch_count = len(patches)

        # Create page mosaic.
        page_image, rows, columns = create_page_mosaic(
            patches
        )

        # Page-level prediction function.
        predict_fn = create_page_predict_function(
            model,
            patch_count,
            rows,
            columns
        )

        # Obtain actual page-level prediction.
        probabilities = predict_fn(
            np.expand_dims(page_image, axis=0)
        )[0]

        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_writer = idx_to_writer[predicted_index]

        confidence = float(
            probabilities[predicted_index]
        )

        # Actual writer class index.
        if actual_writer in writer_to_idx:
            actual_index = writer_to_idx[actual_writer]

        elif str(actual_writer) in writer_to_idx:
            actual_index = writer_to_idx[str(actual_writer)]

        else:
            raise KeyError(
                f"Writer {actual_writer} not found "
                "in checkpoint mapping."
            )

        # Segmentation within individual patches.
        segmentation_fn = create_page_segmentation(
            rows,
            columns,
            patch_count
        )

        # Explain the final page-level prediction.
        explanation = explainer.explain_instance(
            page_image,
            predict_fn,
            top_labels=1,
            hide_color=0,
            num_samples=LIME_NUM_SAMPLES,
            segmentation_fn=segmentation_fn
        )

        lime_label = explanation.top_labels[0]

        explained_image, mask = (
            explanation.get_image_and_mask(
                lime_label,
                positive_only=False,
                num_features=NUM_FEATURES,
                hide_rest=False
            )
        )

        # Output filenames.
        image_name = f"test_page_{image_number + 1}"

        original_path = os.path.join(
            experiment_dir,
            image_name + "_original.png"
        )

        lime_path = os.path.join(
            experiment_dir,
            image_name + "_lime.png"
        )

        mask_path = os.path.join(
            experiment_dir,
            image_name + "_mask.png"
        )

        comparison_path = os.path.join(
            experiment_dir,
            image_name + "_comparison.png"
        )

        # Save original page mosaic.
        plt.imsave(original_path, page_image)

        # Save LIME overlay.
        lime_overlay = mark_boundaries(
            explained_image,
            mask
        )

        plt.imsave(lime_path, lime_overlay)

        # Save mask.
        plt.imsave(
            mask_path,
            mask,
            cmap="gray"
        )

        # Side-by-side comparison.
        fig, axes = plt.subplots(
            1, 2, figsize=(14, 7)
        )

        axes[0].imshow(page_image)
        axes[0].set_title("Original Page (Patch Mosaic)")
        axes[0].axis("off")

        axes[1].imshow(lime_overlay)
        axes[1].set_title("Page-Level LIME Explanation")
        axes[1].axis("off")

        fig.suptitle(
            f"{experiment}\n"
            f"Actual: {actual_writer} | "
            f"Predicted: {predicted_writer}\n"
            f"Confidence: {confidence:.4f} | "
            f"Patches: {patch_count}"
        )

        plt.tight_layout()

        plt.savefig(
            comparison_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        # Store results.
        result = {
            "Experiment": experiment,
            "Image": image_name,
            "Page": page_id,
            "Patch_Count": patch_count,
            "Actual_Writer": actual_writer,
            "Predicted_Writer": predicted_writer,
            "Actual_Class_Index": actual_index,
            "Predicted_Class_Index": predicted_index,
            "Prediction_Confidence": confidence,
            "Correct": actual_index == predicted_index,
            "Original_Image": original_path,
            "LIME_Image": lime_path,
            "LIME_Mask": mask_path,
            "Comparison_Image": comparison_path
        }

        all_results.append(result)

        print(
            f"Page {image_number + 1}: "
            f"Actual = {actual_writer} | "
            f"Predicted = {predicted_writer} | "
            f"Confidence = {confidence:.4f} | "
            f"Patches = {patch_count}"
        )

    # Release memory.
    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

results_csv = os.path.join(
    OUTPUT_DIR,
    "efficientnet_b0_lime_results.csv"
)

results_df.to_csv(
    results_csv,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

summary = (
    results_df.groupby("Experiment")
    .agg(
        Total_Pages=("Image", "count"),
        Correct_Predictions=("Correct", "sum"),
        Mean_Confidence=("Prediction_Confidence", "mean")
    )
    .reset_index()
)

summary["Accuracy_Percent"] = (
    summary["Correct_Predictions"]
    / summary["Total_Pages"] * 100
)

summary_path = os.path.join(
    OUTPUT_DIR,
    "efficientnet_b0_lime_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("PAGE-LEVEL EFFICIENTNET-B0 LIME COMPLETED")
print("=" * 60)

print("\nSUMMARY:")
print(summary.to_string(index=False))

print("\nResults saved:", results_csv)
print("Summary saved:", summary_path)
print("Output folder:", OUTPUT_DIR)
