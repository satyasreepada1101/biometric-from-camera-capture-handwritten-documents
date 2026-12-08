"""Writer identification demo — Streamlit UI.

Run locally:
    python ui/prepare_models.py     # once: collect checkpoints + registry
    python -m streamlit run ui/app.py

Inference is fully local (CPU). Nothing is uploaded anywhere.
"""

from __future__ import annotations

import html
import io
import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import (
    APPROACH_LABELS,
    APPROACH_ORDER,
    ARCH_LABELS,
    ARCH_ORDER,
    VARIANT_LABELS,
    load_checkpoint,
    load_registry,
    predict_patches,
    sort_entries,
    split_page,
)

UI_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("MODELS_DIR", UI_DIR / "models"))
REPO_DIR = UI_DIR.parent
SAMPLE_ROOT = REPO_DIR / "ML_dataset"

PROJECT_TITLE = "Biometric from Camera Capture Handwritten Documents"

ACCENT = "#6366f1"
GOOD = "#10b981"
WARN = "#f59e0b"

st.set_page_config(
    page_title=PROJECT_TITLE,
    page_icon="✍️",
    layout="wide",
)

torch.set_num_threads(max(1, min(8, (os.cpu_count() or 2) // 2)))

CSS = """
<style>
.block-container { padding-top: 1.5rem; max-width: 1200px; }
.hero {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);
    border-radius: 18px; padding: 28px 32px; color: white; margin-bottom: 18px;
    box-shadow: 0 10px 30px rgba(79, 70, 229, 0.25);
}
.hero h1 { color: white; margin: 0 0 6px 0; font-size: 2.0rem; line-height: 1.2; }
.hero p { margin: 0; opacity: 0.92; font-size: 1.0rem; }
.chips { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }
.chip {
    background: rgba(255,255,255,0.18); border: 1px solid rgba(255,255,255,0.3);
    padding: 4px 12px; border-radius: 999px; font-size: 0.85rem;
}
.card {
    background: rgba(127,127,127,0.10);
    border: 1px solid rgba(127,127,127,0.25);
    border-radius: 16px; padding: 18px 20px; height: 100%;
}
.card-label { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em; opacity: 0.7; }
.big-writer { font-size: 3.2rem; font-weight: 800; line-height: 1.05; color: #4f46e5; }
.muted { opacity: 0.7; font-size: 0.9rem; }
.bar-row { display: flex; align-items: center; gap: 10px; margin: 7px 0; }
.bar-name { width: 44px; font-weight: 600; text-align: right; }
.bar-track { flex: 1; height: 12px; background: rgba(128,128,128,0.2); border-radius: 999px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #6366f1, #ec4899); }
.bar-pct { width: 56px; font-variant-numeric: tabular-nums; opacity: 0.85; }
.banner {
    border-radius: 14px; padding: 14px 18px; margin: 12px 0; font-weight: 500;
}
.banner-ok { background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.45); }
.banner-warn { background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.45); }
.app-card {
    border: 1px solid rgba(127,127,127,0.25); border-radius: 14px; padding: 14px 16px;
    background: rgba(127,127,127,0.10); height: 100%;
}
.app-card .approach { font-weight: 700; font-size: 0.92rem; word-break: keep-all; overflow-wrap: normal; }
.app-card .model { font-size: 0.82rem; opacity: 0.7; margin-bottom: 8px; }
.app-card .writer { font-size: 1.8rem; font-weight: 800; color: #4f46e5; }
.pill {
    display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem;
    background: rgba(99,102,241,0.15); color: #4f46e5; font-weight: 600;
}
footer { visibility: hidden; }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached helpers
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_model(file_name: str, mtime: float):
    return load_checkpoint(MODELS_DIR / file_name)


def summarise(result: dict) -> dict:
    return {
        "writer": result["writer"],
        "confidence": result["confidence"],
        "top5": result["top5"],
        "used": result["used_patches"],
        "total": result["total_patches"],
        "per_patch": [
            {k: v for k, v in p.items() if k != "image"} for p in result["per_patch"]
        ],
    }


@st.cache_data(show_spinner=False, max_entries=32)
def predict_cached(image_bytes: bytes, file_name: str, mtime: float) -> dict:
    model, idx_to_writer, _ = get_model(file_name, mtime)
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return summarise(predict_patches(model, split_page(image), idx_to_writer))


def predict_uncached(entry, image: Image.Image) -> dict:
    """Load, predict, free. Used for bulk comparison to keep RAM low."""
    model, idx_to_writer, _ = load_checkpoint(MODELS_DIR / entry.file)
    try:
        return summarise(predict_patches(model, split_page(image), idx_to_writer))
    finally:
        del model


@st.cache_data(show_spinner=False, max_entries=8)
def _open_image(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def sample_pages():
    if not SAMPLE_ROOT.is_dir():
        return {}
    out = {}
    for writer_dir in sorted(p for p in SAMPLE_ROOT.iterdir() if p.is_dir()):
        pages = sorted(
            p.name
            for p in writer_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        if pages:
            out[writer_dir.name] = pages
    return out


def overlay_patches(image: Image.Image, per_patch: list, winner: str) -> Image.Image:
    """Draw the 4x4 grid: green = patch voted for the page winner, grey = other, dashed = skipped."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas, "RGBA")
    width, height = canvas.size
    thickness = max(3, width // 250)
    kept = {p["number"]: p for p in per_patch}
    for number in range(1, 17):
        row, col = divmod(number - 1, 4)
        row_h = height // 4
        left = col * row_h
        right = (col + 1) * row_h if col < 3 else width
        top = row * row_h
        bottom = (row + 1) * row_h if row < 3 else height
        p = kept.get(number)
        if p is None:
            draw.rectangle([left, top, right, bottom], outline=(150, 150, 150, 120), width=max(1, thickness // 2))
            continue
        hit = p["writer"] == winner
        color = (16, 185, 129, 255) if hit else (99, 102, 241, 200)
        fill = (16, 185, 129, 45) if hit else (99, 102, 241, 25)
        draw.rectangle([left, top, right, bottom], fill=fill, outline=color, width=thickness)
        label = f"{p['writer']}"
        pad = max(4, width // 120)
        tw = 9 * len(label) + pad * 2
        draw.rounded_rectangle(
            [left + pad, top + pad, left + pad + tw, top + pad + 22],
            radius=6, fill=color,
        )
        draw.text((left + pad * 2, top + pad + 4), label, fill=(255, 255, 255, 255))
    return canvas


def bars_html(items: list) -> str:
    rows = []
    for name, prob in items:
        pct = max(0.0, min(1.0, prob)) * 100
        rows.append(
            f'<div class="bar-row">'
            f'<div class="bar-name">{html.escape(name)}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>'
            f'<div class="bar-pct">{pct:.1f}%</div>'
            f"</div>"
        )
    return "".join(rows)


def approach_name(e) -> str:
    return APPROACH_LABELS.get(e.approach, e.approach)


def model_name(e) -> str:
    return f"{ARCH_LABELS.get(e.arch, e.arch)} · {VARIANT_LABELS.get(e.variant, e.variant)}"


# ---------------------------------------------------------------------------
# Sidebar — model selection
# ---------------------------------------------------------------------------

entries = sort_entries(load_registry(MODELS_DIR))
if not entries:
    st.error(
        "No models found in `ui/models/`.\n\n"
        "Run `python ui/prepare_models.py` first (it links all project checkpoints)."
    )
    st.stop()

st.sidebar.markdown(f"### {PROJECT_TITLE}")
st.sidebar.caption("40 known writers · closed-set classifier")

available_approaches = [a for a in APPROACH_ORDER if any(e.approach == a for e in entries)]
approach_label = st.sidebar.selectbox(
    "Approach",
    ["All approaches"] + [APPROACH_LABELS[a] for a in available_approaches],
)

filtered = entries
if approach_label != "All approaches":
    key = next(a for a in available_approaches if APPROACH_LABELS[a] == approach_label)
    filtered = [e for e in filtered if e.approach == key]

available_archs = [a for a in ARCH_ORDER if any(e.arch == a for e in filtered)]
arch_label = st.sidebar.selectbox(
    "Architecture",
    ["All architectures"] + [ARCH_LABELS[a] for a in available_archs],
)

if arch_label != "All architectures":
    key = next(a for a in available_archs if ARCH_LABELS[a] == arch_label)
    filtered = [e for e in filtered if e.arch == key]

entry = st.sidebar.selectbox(
    "Model",
    filtered,
    format_func=lambda e: f"{APPROACH_LABELS.get(e.approach, e.approach)} · {model_name(e)}",
)

st.sidebar.divider()
st.sidebar.caption(
    f"{len(entries)} checkpoints · {len(available_approaches)} approaches · CPU inference"
)

# ---------------------------------------------------------------------------
# Sidebar — input image
# ---------------------------------------------------------------------------

uploaded = st.sidebar.file_uploader(
    "Page image", type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"]
)

image_bytes = None
image_name = None

if uploaded is not None:
    image_bytes = uploaded.getvalue()
    image_name = uploaded.name

samples = sample_pages()
if samples:
    with st.sidebar.expander("…or try a sample page"):
        writer_choice = st.selectbox("Writer", sorted(samples))
        page_choice = st.selectbox("Page", samples[writer_choice])
        if st.checkbox("Use this sample", value=uploaded is None):
            path = SAMPLE_ROOT / writer_choice / page_choice
            image_bytes = path.read_bytes()
            image_name = path.name

st.markdown(
    f"""
<div class="hero">
  <h1>Handwritten writer identification</h1>
  <p>Upload a handwritten page. It is split into 16 patches, each patch is classified,
     and the page is attributed to the writer with the highest mean probability.</p>
  <div class="chips">
    <span class="chip">40 writers</span>
    <span class="chip">32 trained models</span>
    <span class="chip">4 training approaches</span>
    <span class="chip">4 architectures</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

if image_bytes is None:
    st.info("👈 Upload a page image in the sidebar, or pick a sample page.")
    st.stop()

image = _open_image(image_bytes)
mtime = (MODELS_DIR / entry.file).stat().st_mtime

st.caption(f"Image: **{image_name}** · {image.width}×{image.height}px · Model: **{model_name(entry)}**")

start = time.perf_counter()
try:
    result = predict_cached(image_bytes, entry.file, mtime)
except Exception as exc:  # noqa: BLE001 - surface any failure to the user
    st.error(f"Prediction failed: {exc}")
    st.stop()
elapsed = time.perf_counter() - start

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_predict, tab_compare, tab_about = st.tabs(
    ["🔍 Predict", "⚖️ Compare approaches", "ℹ️ About"]
)

with tab_predict:
    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.markdown(
            f"""
<div class="card">
  <div class="card-label">Predicted writer</div>
  <div class="big-writer">{html.escape(result["writer"])}</div>
  <div style="margin-top:10px;">
    <span class="pill">{result["confidence"]:.1%} page confidence</span>
    <span class="pill">{result["used"]} / {result["total"]} patches</span>
    <span class="pill">{elapsed * 1000:.0f} ms</span>
  </div>
  <div class="muted" style="margin-top:12px;">
    Page probability = mean of the patch softmax probabilities.
    Only the 40 enrolled writers can be predicted.
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            f"""
<div class="card">
  <div class="card-label">Top-5 writers (page level)</div>
  <div style="margin-top:10px;">
    {bars_html([(t["writer"], t["probability"]) for t in result["top5"]])}
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.write("")
    view_left, view_right = st.columns([1.1, 1], gap="large")

    with view_left:
        st.markdown("#### Patch overlay")
        st.caption(
            "🟩 patches that voted for the predicted writer · 🟪 other patches · "
            "⬜ blank patches (skipped)"
        )
        st.image(
            overlay_patches(image, result["per_patch"], result["writer"]),
            width="stretch",
        )

    with view_right:
        st.markdown("#### Per-patch predictions")
        st.caption(f"{result['used']} of {result['total']} patches had enough ink to classify.")
        cols = st.columns(4)
        for i, patch in enumerate(result["per_patch"]):
            with cols[i % 4]:
                st.image(
                    image.crop(tuple(patch["box"])),
                    caption=f"#{patch['number']} · {patch['writer']} ({patch['confidence']:.0%})",
                    width="stretch",
                )

    with st.expander("Per-patch table"):
        table = pd.DataFrame(
            [
                {
                    "patch": p["number"],
                    "predicted_writer": p["writer"],
                    "confidence": round(p["confidence"], 4),
                    "ink_ratio": round(p["ink_ratio"], 4),
                }
                for p in result["per_patch"]
            ]
        )
        st.dataframe(table, width="stretch", hide_index=True)
        st.download_button(
            "Download CSV",
            table.to_csv(index=False).encode("utf-8"),
            file_name=f"patch_predictions_{Path(entry.file).stem}.csv",
            mime="text/csv",
        )

with tab_compare:
    st.markdown("#### Compare the four training approaches")
    st.caption(
        "Runs the same page through baseline, partial fine-tuning, full fine-tuning "
        "and (combined) augmentation for one architecture."
    )

    compare_arch = st.selectbox(
        "Architecture",
        [a for a in ARCH_ORDER if any(e.arch == a for e in entries)],
        format_func=lambda a: ARCH_LABELS.get(a, a),
    )

    def representatives(arch: str):
        reps = []
        for approach in APPROACH_ORDER:
            cands = [e for e in entries if e.arch == arch and e.approach == approach]
            if not cands:
                continue
            if approach == "augmentation":
                combined = [e for e in cands if e.variant == "combined"]
                cands = combined or cands
            reps.append(cands[0])
        return reps

    if st.button("Compare approaches", type="primary"):
        results = []
        progress = st.progress(0.0, text="Running…")
        reps = representatives(compare_arch)
        for i, rep in enumerate(reps):
            res = predict_uncached(rep, image)
            results.append((rep, res))
            progress.progress((i + 1) / len(reps), text=f"Running {rep.file}…")
        progress.empty()

        cards = st.columns(len(results))
        for col, (rep, res) in zip(cards, results):
            with col:
                st.markdown(
                    f"""
<div class="app-card">
  <div class="approach">{html.escape(approach_name(rep))}</div>
  <div class="model">{html.escape(model_name(rep))}</div>
  <div class="writer">{html.escape(res["writer"])}</div>
  <div class="muted">{res["confidence"]:.1%} confidence</div>
</div>
""",
                    unsafe_allow_html=True,
                )

        writers = [res["writer"] for _, res in results]
        majority = max(set(writers), key=writers.count)
        votes = writers.count(majority)
        if len(set(writers)) == 1:
            st.markdown(
                f'<div class="banner banner-ok">✅ All approaches agree: '
                f"<b>{html.escape(majority)}</b></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="banner banner-warn">⚠️ Approaches disagree. Majority: '
                f"<b>{html.escape(majority)}</b> ({votes}/{len(results)} models). "
                f"The page is ambiguous for some models.</div>",
                unsafe_allow_html=True,
            )

        df = pd.DataFrame(
            [
                {
                    "approach": approach_name(rep),
                    "model": model_name(rep),
                    "predicted_writer": res["writer"],
                    "confidence": round(res["confidence"], 4),
                }
                for rep, res in results
            ]
        )
        with st.expander("Details table"):
            st.dataframe(df, width="stretch", hide_index=True)

    st.divider()
    with st.expander(f"Run all {len(entries)} models on this page (slow on CPU)"):
        st.caption("Loads every checkpoint one at a time. Expect roughly 1–3 minutes on a laptop CPU.")
        if st.button("Run all models"):
            rows = []
            progress = st.progress(0.0, text="Starting…")
            begin = time.perf_counter()
            for i, e in enumerate(entries):
                res = predict_uncached(e, image)
                rows.append(
                    {
                        "approach": APPROACH_LABELS.get(e.approach, e.approach),
                        "architecture": ARCH_LABELS.get(e.arch, e.arch),
                        "variant": VARIANT_LABELS.get(e.variant, e.variant),
                        "predicted_writer": res["writer"],
                        "confidence": round(res["confidence"], 4),
                    }
                )
                progress.progress((i + 1) / len(entries), text=f"{i + 1}/{len(entries)} {e.file}")
            progress.empty()
            df = pd.DataFrame(rows).sort_values("confidence", ascending=False)
            st.dataframe(df, width="stretch", hide_index=True)
            st.caption(f"Finished in {time.perf_counter() - begin:.1f}s")
            st.download_button(
                "Download results CSV",
                df.to_csv(index=False).encode("utf-8"),
                file_name="all_model_comparison.csv",
                mime="text/csv",
            )

with tab_about:
    st.markdown(
        """
### How this demo works

1. **Page → 16 patches**: the page is split 4×4 using the same geometry as `01_create_patches.py`.
2. **Blank patches are dropped**: any patch with ink ratio below `0.015` is ignored, as in training.
3. **Each patch is classified**: resized to 224×224, ImageNet-normalised, and passed through the selected network.
4. **Page prediction**: per-patch softmax probabilities are averaged; the highest mean is the predicted writer. This mirrors `evaluate.py`.

### Models
All checkpoints come from `03_Transfer_learning/`: baseline (frozen backbone), partial
fine-tuning, full fine-tuning, and augmentation experiments, across AlexNet, ResNet50,
MobileNetV2 and EfficientNet-B0. Every checkpoint stores its own 40-writer label map.

### Limitations
- **Closed-set:** the model always returns one of the 40 enrolled writers (A–Z, AA–AN); it cannot say "unknown writer".
- Predictions depend on image quality, lighting and page layout. Captures that resemble the training pages work best.
        """
    )

st.divider()
st.caption(f"{PROJECT_TITLE} · runs fully offline · closed-set classification over 40 writers")
