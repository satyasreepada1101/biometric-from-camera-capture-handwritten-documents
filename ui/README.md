# Writer Identification Demo (Web UI)

A Streamlit app that identifies **which writer wrote a handwritten page**.

Upload a page (or pick a sample), choose one of the **32 trained checkpoints**, and
the app splits the page into 16 patches, classifies each patch, and combines them
into one writer prediction — the same rule used by the project's `evaluate.py`.

Everything runs **locally on CPU**. No data leaves the machine, no internet is
required after setup.

---

## What it does

1. **Page → 16 patches**
   The page is divided 4×4 using the same geometry as `01_create_patches.py`
   (row height = image height / 4; the last column and row absorb the remainder).

2. **Blank patches are dropped**
   A patch whose ink ratio is below `0.015` is skipped, exactly like training.

3. **Each patch is classified**
   Patch → resize 224×224 → ImageNet normalisation → CNN → 40-way softmax.

4. **Page prediction = mean of patch probabilities**
   The kept patches' softmax vectors are averaged; the highest mean wins.
   This mirrors `03_Transfer_learning/**/evaluate.py`.

The result screen shows the predicted writer, page confidence, a Top-5 chart,
a colour-coded patch overlay, every patch's individual prediction, and a CSV
export.

---

## Features

| Feature | Where |
|---|---|
| Predict the writer of a page | **Predict** tab |
| See per-patch predictions and which patches voted for the winner | **Predict** tab (patch overlay) |
| Top-5 writers with probabilities | **Predict** tab |
| Download per-patch predictions as CSV | **Predict** tab → *Per-patch table* |
| Compare baseline / partial / full / augmentation on the same page | **Compare approaches** tab |
| Majority vote + disagreement warning | **Compare approaches** tab |
| Run all 32 checkpoints on one page | **Compare approaches** tab → expander |
| Try a sample page without uploading | Sidebar → *…or try a sample page* |

The sample picker appears only when `ML_dataset/` is present next to `ui/`
(e.g. when running inside the project). In a deployed copy it disappears and
visitors simply upload their own page.

---

## Requirements

- Python 3.10+ (tested on 3.11, 3.13 and 3.14)
- `torch`, `torchvision` (CPU builds are fine), `streamlit`, `Pillow`,
  `pandas`, `numpy`

Already in the project environment. For a fresh environment:

```bash
pip install -r ui/requirements.txt
```

---

## Setup

The app reads models from `ui/models/` through a small `registry.json`.

If that folder is empty (or after adding/removing `.pth` files), run:

```bash
python ui/prepare_models.py
```

It scans `03_Transfer_learning/`, hard-links every checkpoint into `ui/models/`
(no extra disk used on the same drive, copies otherwise), and writes
`registry.json`. Re-running is safe.

Expected output:

```
total models  : 32
  baseline     : 4
  partial      : 4
  full         : 4
  augmentation : 20
```

---

## Run the app

From the project root:

```bash
python -m streamlit run ui/app.py
```

Then open **http://localhost:8501**.

> **Windows:** use `python -m streamlit`, not bare `streamlit` — the
> `Scripts` folder is often missing from PATH and gives
> *"streamlit is not recognized"*.
> Or just double-click **`ui/run_demo.bat`**.

Stop it with **Ctrl+C** in the terminal, or close the terminal window.

---

## Using the demo

### Predict

1. **Choose a model** in the sidebar:
   - *Approach* — All / Baseline / Partial fine-tuning / Full fine-tuning / Augmentation
   - *Architecture* — All / AlexNet / ResNet50 / MobileNetV2 / EfficientNet-B0
   - *Model* — the specific checkpoint
2. **Provide a page**:
   - upload a `jpg / png / bmp / webp / tif`, **or**
   - open *…or try a sample page* and tick *Use this sample*.
3. Read the result:
   - **Predicted writer** — one of the 40 enrolled writers
   - **Page confidence** — mean probability of that writer
   - **Patches used** — e.g. `16 / 16`
   - **Time** — inference time (cached results are ~1 ms)
4. **Patch overlay** — green boxes voted for the page winner, purple boxes voted
   for another writer, blank/grey boxes were skipped.
5. **Per-patch table** — expand for exact confidences and ink ratios, and
   download as CSV.

### Compare approaches

Pick an architecture and press **Compare approaches**. The same page is run
through four models:

| Card | Meaning |
|---|---|
| Baseline | pretrained backbone frozen, only the classifier trained |
| Partial fine-tuning | last block + classifier trained |
| Full fine-tuning | all layers trained |
| Augmentation | trained with combined augmentation (rotation, scaling, translation, brightness/contrast) |

A banner reports the majority vote, e.g. *"Approaches disagree. Majority: A
(3/4 models)."* Disagreement usually means the page is ambiguous/low-confidence
and is normal for a closed-set classifier.

**Run all models** (inside the expander) executes every checkpoint on the same
page and returns a sortable table plus CSV. On a laptop CPU this takes ~10–60 s
for 32 models.

---

## Models

All checkpoints come from `03_Transfer_learning/` and contain their own
`idx_to_writer` label map, so no separate label file is needed.

| Approach | AlexNet | ResNet50 | MobileNetV2 | EfficientNet-B0 |
|---|---|---|---|---|
| Baseline (frozen) | ✓ | ✓ | ✓ | ✓ |
| Partial fine-tuning | ✓ | ✓ | ✓ | ✓ |
| Full fine-tuning | ✓ | ✓ | ✓ | ✓ |
| Augmentation | 5 | 5 | 5 | 5 |

The augmentation group includes `brightness_contrast`, `rotation`, `scaling`,
`translation` and `combined` per architecture (AlexNet included).

**Writers (40):** `A`–`Z`, `AA`–`AN`.

Model size ranges from ~9 MB (MobileNetV2) to ~229 MB (AlexNet); the full set is
about 2.8 GB.

---

## Project layout

```
ui/
├── app.py              # Streamlit UI
├── core.py             # checkpoint loading, patching, inference, aggregation
├── prepare_models.py   # builds models/ + registry.json from 03_Transfer_learning
├── run_demo.bat        # Windows launcher (python -m streamlit)
├── requirements.txt
├── README.md
└── models/             # 32 checkpoints (hardlinks) + registry.json
```

`app.py` only presents results; all prediction logic lives in `core.py`, so the
same functions can be reused for scripts or tests.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `streamlit is not recognized` | Run `python -m streamlit run ui/app.py` |
| `No models found in ui/models/` | Run `python ui/prepare_models.py` |
| `Prediction failed: No ink-containing patches found` | The page is blank or too faint — use a clearer scan/photo |
| `Image is too small to split into patches` | Use an image at least ~100 px in each dimension |
| Slow first prediction | The model is loading; later predictions on the same model are fast |
| Very low confidence on every model | Closed-set limit: the page may not belong to the 40 enrolled writers, or quality differs from the training pages |
| `ModuleNotFoundError: streamlit` | `pip install -r ui/requirements.txt` |

---

## Deploying (optional)

**Hugging Face Spaces** is the simplest option:

1. Create a Space → SDK **Streamlit** → free CPU.
2. Upload the contents of `ui/` (including `models/`).
3. `app.py` is the entry point.

**Streamlit Community Cloud** needs extra care: GitHub rejects files over
100 MB, and AlexNet checkpoints are ~229 MB. Either host models externally and
download at startup, or deploy a smaller subset (MobileNetV2 + EfficientNet-B0,
~130 MB total).

---

## Limitations

- **Closed-set:** the model always returns one of the 40 enrolled writers; it
  cannot say "unknown writer".
- Predictions depend on image quality, lighting and page layout. Pages captured
  like the training set work best.
- CPU inference only by default; no GPU is required.
- The demo performs inference only — it does not train or fine-tune models.
