"""Core inference logic for the writer-identification demo.

Mirrors the training/evaluation setup in the project:
  * page -> 4x4 patches (same geometry as 01_create_patches.py)
  * drop near-blank patches (ink ratio < 0.015)
  * Resize(224) -> ToTensor -> ImageNet normalisation
  * page prediction = mean of per-patch softmax probabilities (as in evaluate.py)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMAGE_SIZE = 224
MIN_INK_RATIO = 0.015
DARK_PIXEL_THRESHOLD = 180

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)

APPROACH_ORDER = ["baseline", "partial", "full", "augmentation"]
ARCH_ORDER = ["alexnet", "resnet50", "mobilenetv2", "efficientnet_b0"]

APPROACH_LABELS = {
    "baseline": "Baseline",
    "partial": "Partial fine-tuning",
    "full": "Full fine-tuning",
    "augmentation": "Augmentation",
}

ARCH_LABELS = {
    "alexnet": "AlexNet",
    "resnet50": "ResNet50",
    "mobilenetv2": "MobileNetV2",
    "efficientnet_b0": "EfficientNet-B0",
}

VARIANT_LABELS = {
    "frozen": "frozen backbone",
    "lastblock": "last block unfrozen",
    "all": "all layers",
    "brightness_contrast": "Brightness & contrast",
    "rotation": "Rotation",
    "scaling": "Scaling",
    "translation": "Translation",
    "combined": "Combined",
}


@dataclass
class ModelEntry:
    id: str
    approach: str
    arch: str
    variant: str
    file: str
    size: int

    @property
    def label(self) -> str:
        return f"{APPROACH_LABELS.get(self.approach, self.approach)} · {ARCH_LABELS.get(self.arch, self.arch)} · {VARIANT_LABELS.get(self.variant, self.variant)}"

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def load_registry(models_dir: Path) -> List[ModelEntry]:
    """Load registry.json, or rebuild it by scanning the folder."""
    reg_path = models_dir / "registry.json"
    if reg_path.is_file():
        raw = json.loads(reg_path.read_text(encoding="utf-8"))
        return [ModelEntry(**e) for e in raw]

    entries: List[ModelEntry] = []
    for p in sorted(models_dir.glob("*.pth")):
        parts = p.stem.split("_")
        approach = parts[0] if parts[0] in APPROACH_ORDER else "augmentation"
        arch = next((a for a in ARCH_ORDER if a in p.stem), "unknown")
        variant = "unknown"
        for v in VARIANT_LABELS:
            if v in p.stem:
                variant = v
                break
        entries.append(
            ModelEntry(
                id=p.stem,
                approach=approach,
                arch=arch,
                variant=variant,
                file=p.name,
                size=p.stat().st_size,
            )
        )
    return entries


def sort_entries(entries: List[ModelEntry]) -> List[ModelEntry]:
    return sorted(
        entries,
        key=lambda e: (
            APPROACH_ORDER.index(e.approach) if e.approach in APPROACH_ORDER else 99,
            ARCH_ORDER.index(e.arch) if e.arch in ARCH_ORDER else 99,
            e.variant,
        ),
    )


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _infer_arch(state_dict: Dict[str, torch.Tensor]) -> str:
    keys = set(state_dict.keys())
    if any(k.startswith("classifier.6.") for k in keys):
        return "alexnet"
    if "fc.weight" in keys and any(k.startswith("layer4.") for k in keys):
        return "resnet50"
    if "features.18.0.weight" in keys:
        return "mobilenetv2"
    return "efficientnet_b0"


def build_model(arch: str, num_classes: int) -> nn.Module:
    if arch == "alexnet":
        model = models.alexnet(weights=None)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    elif arch == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "mobilenetv2":
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    return model


def _torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older torch without weights_only
        return torch.load(path, map_location="cpu")


def load_checkpoint(path: Path) -> Tuple[nn.Module, Dict[int, str], dict]:
    ckpt = _torch_load(path)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(f"{path.name}: not a recognised checkpoint (raw state dict?)")

    state = ckpt["model_state_dict"]
    arch = _infer_arch(state)

    num_classes = ckpt.get("num_classes")
    if not num_classes:
        num_classes = len(ckpt.get("idx_to_writer", {})) or None
    if not num_classes:
        num_classes = 40
    num_classes = int(num_classes)

    model = build_model(arch, num_classes)
    model.load_state_dict(state)
    model.eval()

    idx_to_writer = {int(k): v for k, v in ckpt.get("idx_to_writer", {}).items()}
    if not idx_to_writer:
        idx_to_writer = {i: f"class_{i}" for i in range(num_classes)}

    meta = {
        "arch": arch,
        "num_classes": num_classes,
        "model_name": ckpt.get("model_name"),
        "augmentation": ckpt.get("augmentation"),
        "classes": idx_to_writer,
    }
    return model, idx_to_writer, meta


# ---------------------------------------------------------------------------
# Page -> patches
# ---------------------------------------------------------------------------

def ink_ratio(image: Image.Image) -> float:
    gray = np.asarray(image.convert("L"))
    return float((gray < DARK_PIXEL_THRESHOLD).mean())


def split_page(image: Image.Image) -> List[dict]:
    """Split a page into the project's 4x4 layout.

    Same geometry as 01_create_patches.py: row height = H // 4, first three
    columns are row-height wide, the fourth column absorbs the remainder.
    """
    image = image.convert("RGB")
    width, height = image.size
    if width < 8 or height < 8:
        raise ValueError("Image is too small to split into patches.")

    row_height = height // 4
    standard_patch_width = row_height

    patches: List[dict] = []
    number = 1
    for row in range(4):
        top = row * row_height
        bottom = (row + 1) * row_height if row < 3 else height
        for col in range(4):
            left = col * standard_patch_width
            right = (col + 1) * standard_patch_width if col < 3 else width
            if left >= width:
                continue
            right = min(right, width)
            if top >= height:
                continue
            bottom_c = min(bottom, height)

            patch = image.crop((left, top, right, bottom_c))
            ratio = ink_ratio(patch)
            patches.append(
                {
                    "number": number,
                    "image": patch,
                    "box": (left, top, right, bottom_c),
                    "ink_ratio": ratio,
                    "kept": ratio >= MIN_INK_RATIO,
                }
            )
            number += 1
    return patches


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_patches(
    model: nn.Module,
    patches: List[dict],
    idx_to_writer: Dict[int, str],
    batch_size: int = 16,
) -> dict:
    kept = [p for p in patches if p["kept"]]
    if not kept:
        raise ValueError("No ink-containing patches found. Try a clearer page image.")

    tensors = torch.stack([EVAL_TRANSFORM(p["image"]) for p in kept])
    probs_chunks = []
    for i in range(0, len(tensors), batch_size):
        logits = model(tensors[i : i + batch_size])
        probs_chunks.append(torch.softmax(logits, dim=1).numpy())
    patch_probs = np.concatenate(probs_chunks, axis=0)

    page_probs = patch_probs.mean(axis=0)
    order = np.argsort(page_probs)[::-1]

    per_patch = []
    for p, probs in zip(kept, patch_probs):
        i = int(np.argmax(probs))
        per_patch.append(
            {
                "number": p["number"],
                "box": p["box"],
                "ink_ratio": p["ink_ratio"],
                "image": p["image"],
                "writer": idx_to_writer.get(i, str(i)),
                "confidence": float(probs[i]),
            }
        )

    top5 = [
        {"writer": idx_to_writer.get(int(i), str(i)), "probability": float(page_probs[i])}
        for i in order[:5]
    ]

    return {
        "writer": idx_to_writer.get(int(order[0]), str(order[0])),
        "confidence": float(page_probs[order[0]]),
        "top5": top5,
        "page_probs": page_probs,
        "per_patch": per_patch,
        "used_patches": len(kept),
        "total_patches": len(patches),
        "idx_to_writer": idx_to_writer,
    }
