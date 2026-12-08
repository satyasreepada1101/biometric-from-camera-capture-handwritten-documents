"""Collect the project's .pth checkpoints into ui/models/ + build registry.json.

Run once from anywhere:
    python ui/prepare_models.py

Uses hardlinks when possible (same disk) so nothing is duplicated on disk;
falls back to copying. Re-running is safe.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

UI_DIR = Path(__file__).resolve().parent
REPO = UI_DIR.parent
SRC_ROOT = REPO / "03_Transfer_learning"
DEST = UI_DIR / "models"

APPROACH_ORDER = ["baseline", "partial", "full", "augmentation"]
ARCH_ORDER = ["alexnet", "resnet50", "mobilenetv2", "efficientnet_b0"]

APPROACH_DIRS = {
    "baseline models": ("baseline", "frozen"),
    "partial fine tuning models": ("partial", "lastblock"),
    "full fine tuning models": ("full", "all"),
}


def classify(rel: Path) -> tuple[str, str, str] | None:
    parts = rel.parts
    top = parts[0]

    if top in APPROACH_DIRS:
        approach, variant = APPROACH_DIRS[top]
    elif top == "augmentation models":
        approach = "augmentation"
        if "combined_augmentation" in parts:
            variant = "combined"
        else:
            arch_idx = next((i for i, p in enumerate(parts) if p in ARCH_ORDER), None)
            if arch_idx is None or arch_idx + 2 >= len(parts):
                print(f"[skip] cannot detect augmentation folder: {rel}", file=sys.stderr)
                return None
            variant = parts[arch_idx + 1]
    else:
        return None

    stem = rel.stem.lower()
    arch = next((a for a in ARCH_ORDER if a in stem), None)
    if not arch:
        print(f"[skip] cannot detect architecture: {rel}", file=sys.stderr)
        return None
    return approach, arch, variant


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)  # instant, no extra disk when on the same volume
    except OSError:
        shutil.copy2(src, dst)


def main() -> int:
    if not SRC_ROOT.is_dir():
        print(f"Source folder not found: {SRC_ROOT}", file=sys.stderr)
        return 1

    DEST.mkdir(parents=True, exist_ok=True)
    entries = []

    for src in sorted(SRC_ROOT.rglob("*.pth")):
        rel = src.relative_to(SRC_ROOT)
        info = classify(rel)
        if not info:
            continue
        approach, arch, variant = info

        name = f"{approach}__{arch}__{variant}.pth"
        dst = DEST / name
        link_or_copy(src, dst)

        entries.append(
            {
                "id": f"{approach}:{arch}:{variant}",
                "approach": approach,
                "arch": arch,
                "variant": variant,
                "file": name,
                "size": dst.stat().st_size,
            }
        )

    entries.sort(
        key=lambda e: (
            APPROACH_ORDER.index(e["approach"]),
            ARCH_ORDER.index(e["arch"]),
            e["variant"],
        )
    )

    expected = {e["file"] for e in entries}
    for old in DEST.glob("*.pth"):
        if old.name not in expected:
            old.unlink()

    (DEST / "registry.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")

    counts = {}
    for e in entries:
        counts[e["approach"]] = counts.get(e["approach"], 0) + 1
    print(f"models folder : {DEST}")
    print(f"total models  : {len(entries)}")
    for a in APPROACH_ORDER:
        print(f"  {a:13s}: {counts.get(a, 0)}")
    total_mb = sum(e["size"] for e in entries) / 1e6
    print(f"total size    : {total_mb:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
