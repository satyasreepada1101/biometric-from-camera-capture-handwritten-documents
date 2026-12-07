
import os
import random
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
    HERE, "lime_results", "resnet50"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_TEST_PAGES = 5
LIME_NUM_SAMPLES = 1000
NUM_FEATURES = 10
BATCH_SIZE = 32
PATCH_SIZE = 224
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
        HERE, "baseline models", "resnet50",
        "resnet50_writer_classifier.pth"
    ),

    "Partial_Fine_Tuning": os.path.join(
        HERE, "partial fine tuning models",
        "resnet50",
        "resnet50_partial_finetuned.pth"
    ),

    "Full_Fine_Tuning": os.path.join(
        HERE, "full fine tuning models",
        "resnet50", "output",
        "resnet50_full_finetuned.pth"
    ),

    "Rotation": os.path.join(
        HERE, "augmentation models",
        "resnet50", "rotation",
        "resnet50_rotation_writer_classifier.pth"
    ),

    "Translation": os.path.join(
        HERE, "augmentation models",
        "resnet50", "translation",
        "resnet50_translation_writer_classifier.pth"
    ),

    "Scaling": os.path.join(
        HERE, "augmentation models",
        "resnet50", "scaling",
        "resnet50_scaling_writer_classifier.pth"
    ),

    "Brightness_Contrast": os.path.join(
        HERE, "augmentation models",
        "resnet50", "brightness_contrast",
        "resnet50_brightness_contrast_writer_classifier.pth"
    ),

    "Combined_Augmentation": os.path.join(
        HERE, "augmentation models",
        "combined_augmentation", "resnet50",
        "resnet50_writer_classifier.pth"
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

# Group patches belonging to the same page.
page_groups = list(
    test_df.groupby(["writer", "page"], sort=True)
)

if len(page_groups) == 0:
    raise ValueError("No test pages found.")

# Select complete pages, not individual patches.
selected_indices = random.sample(
    range(len(page_groups)),
    min(NUM_TEST_PAGES, len(page_groups))
)

selected_pages = [
    page_groups[i] for i in selected_indices
]

print("\nSelected test pages:", len(selected_pages))


# ============================================================
# LOAD RESNET50 MODEL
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

    model = models.resnet50(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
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
# CREATE PAGE MOSAIC
# ============================================================

def create_page_mosaic(page_df):

    page_df = page_df.sort_values("filepath").reset_index(
        drop=True
    )

    patches = []

    for image_path in page_df["filepath"]:

        with Image.open(image_path) as img:

            patch = img.convert("RGB").resize(
                (PATCH_SIZE, PATCH_SIZE)
            )

            patch_array = (
                np.asarray(patch, dtype=np.float32) / 255.0
            )

            patches.append(patch_array)

    patch_count = len(patches)

    if patch_count == 0:
        raise ValueError("No patches found for this page.")

    rows = int(np.ceil(patch_count / PATCHES_PER_ROW))

    mosaic = np.zeros(
        (
            rows * PATCH_SIZE,
            PATCHES_PER_ROW * PATCH_SIZE,
            3
        ),
        dtype=np.float32
    )

    for i, patch in enumerate(patches):

        row = i // PATCHES_PER_ROW
        col = i % PATCHES_PER_ROW

        y1 = row * PATCH_SIZE
        x1 = col * PATCH_SIZE

        mosaic[
            y1:y1 + PATCH_SIZE,
            x1:x1 + PATCH_SIZE
        ] = patch

    return mosaic, patch_count


# ============================================================
# CREATE SEGMENTATION FUNCTION
# ============================================================

def create_segmentation_function(patch_count):

    def segmentation_fn(image):

        height, width, _ = image.shape

        rows = int(np.ceil(patch_count / PATCHES_PER_ROW))

        segments = np.zeros(
            (height, width),
            dtype=np.int32
        )

        segment_offset = 1

        for i in range(patch_count):

            row = i // PATCHES_PER_ROW
            col = i % PATCHES_PER_ROW

            y1 = row * PATCH_SIZE
            x1 = col * PATCH_SIZE

            patch = image[
                y1:y1 + PATCH_SIZE,
                x1:x1 + PATCH_SIZE
            ]

            patch_segments = slic(
                patch,
                n_segments=SEGMENTS_PER_PATCH,
                compactness=10,
                sigma=1,
                start_label=1,
                channel_axis=-1
            )

            # Give every patch its own unique segment labels.
            patch_segments = np.where(
                patch_segments > 0,
                patch_segments + segment_offset - 1,
                0
            )

            segments[
                y1:y1 + PATCH_SIZE,
                x1:x1 + PATCH_SIZE
            ] = patch_segments

            segment_offset = int(
                patch_segments.max()
            ) + 1

        return segments

    return segmentation_fn


# ============================================================
# PAGE-LEVEL LIME PREDICTION FUNCTION
# ============================================================

def create_predict_function(model, patch_count):

    rows = int(np.ceil(patch_count / PATCHES_PER_ROW))

    def predict_fn(images):

        all_page_predictions = []

        for image in images:

            image = np.asarray(
                image, dtype=np.float32
            )

            image = np.clip(image, 0, 1)

            patch_tensors = []

            # Extract the original patch positions from the mosaic.
            for i in range(patch_count):

                row = i // PATCHES_PER_ROW
                col = i % PATCHES_PER_ROW

                y1 = row * PATCH_SIZE
                x1 = col * PATCH_SIZE

                patch = image[
                    y1:y1 + PATCH_SIZE,
                    x1:x1 + PATCH_SIZE
                ]

                tensor = torch.from_numpy(
                    patch.transpose(2, 0, 1)
                ).float()

                tensor = normalize(tensor)

                patch_tensors.append(tensor)

            # Predict patches in batches.
            patch_predictions = []

            for start in range(
                0, len(patch_tensors), BATCH_SIZE
            ):

                batch_tensors = patch_tensors[
                    start:start + BATCH_SIZE
                ]

                batch = torch.stack(
                    batch_tensors
                ).to(device)

                with torch.no_grad():

                    outputs = model(batch)

                    probabilities = torch.softmax(
                        outputs, dim=1
                    )

                patch_predictions.append(
                    probabilities.cpu().numpy()
                )

            patch_predictions = np.concatenate(
                patch_predictions,
                axis=0
            )

            # Average patch probabilities for page prediction.
            page_probabilities = np.mean(
                patch_predictions,
                axis=0
            )

            all_page_predictions.append(
                page_probabilities
            )

        return np.asarray(all_page_predictions)

    return predict_fn


# ============================================================
# GENERATE LIME EXPLANATIONS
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

    for image_number, (page_key, page_df) in enumerate(
        selected_pages, start=1
    ):

        actual_writer, page_number = page_key

        page_df = page_df.sort_values(
            "filepath"
        ).reset_index(drop=True)

        # Create mosaic containing all patches from this page.
        mosaic, patch_count = create_page_mosaic(
            page_df
        )

        predict_fn = create_predict_function(
            model, patch_count
        )

        segmentation_fn = create_segmentation_function(
            patch_count
        )

        # Page-level model prediction.
        probabilities = predict_fn(
            np.expand_dims(mosaic, axis=0)
        )[0]

        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_writer = idx_to_writer[
            predicted_index
        ]

        confidence = float(
            probabilities[predicted_index]
        )

        # Actual writer class index.
        if actual_writer in writer_to_idx:

            actual_index = writer_to_idx[
                actual_writer
            ]

        elif str(actual_writer) in writer_to_idx:

            actual_index = writer_to_idx[
                str(actual_writer)
            ]

        else:

            raise KeyError(
                f"Writer {actual_writer} not found "
                "in checkpoint mapping."
            )

        # Generate page-level LIME explanation.
        explanation = explainer.explain_instance(
            mosaic,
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

        image_name = f"test_page_{image_number}"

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

        # Save original patch mosaic.
        plt.imsave(
            original_path,
            mosaic
        )

        # Save LIME explanation.
        lime_overlay = mark_boundaries(
            explained_image,
            mask
        )

        plt.imsave(
            lime_path,
            lime_overlay
        )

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

        axes[0].imshow(mosaic)
        axes[0].set_title(
            "Original Page (Patch Mosaic)"
        )
        axes[0].axis("off")

        axes[1].imshow(lime_overlay)
        axes[1].set_title(
            "Page-Level LIME Explanation"
        )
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
            "Writer": actual_writer,
            "Page": page_number,
            "Number_of_Patches": patch_count,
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
            f"Page {image_number}: "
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
    "resnet50_lime_results.csv"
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
    "resnet50_lime_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)


# ============================================================
# COMPLETED
# ============================================================

print("\n" + "=" * 60)
print("RESNET50 PAGE-LEVEL LIME COMPLETED")
print("=" * 60)

print("\nSUMMARY:")
print(summary.to_string(index=False))

print("\nResults saved:", results_csv)
print("Summary saved:", summary_path)
print("Output folder:", OUTPUT_DIR)
