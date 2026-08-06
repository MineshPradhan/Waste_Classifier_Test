# What changed in v2 — and why

Every item below was verified by running the code, not by inspection alone.
Your trained model, all six HTML pages, the waste knowledge base, and the
overall Flask structure are unchanged — they were good.

---

## 1. Grad-CAM never worked. Now it does.

**This is the big one.** Your `classifier.html` has a "Show AI explanation
(Grad-CAM heatmap)" checkbox, and `classifier.js` has display logic for it.
That UI has been shipping a feature that could never fire.

The old code built the gradient model like this:

```python
model.get_layer("mobilenetv2_1.00_224").output
```

MobileNetV2 is created standalone and then called inside your model, so it has
two inbound nodes. Asking for `.output` on a multi-node layer is ambiguous, and
building a `Model` from it fails. Running exactly that code against your
architecture produces:

```
ValueError: Output with path `0` is not connected to `inputs`
```

`app.py` wrapped the call in `try/except`, printed to the server log, and set
`result["gradcam"] = None`. The browser then quietly hid the block. So it looked
like the feature was "off" rather than broken.

**Fix:** `utils/prediction.py` now splits the network into base → head and runs
the gradient tape across that split, which avoids the multi-node problem
entirely. Verified end to end: a real 224×224 heatmap comes back with values
spanning 0.0–0.995, and the overlay renders.

---

## 2. Dependencies: 4 packages removed, 1 version bound explained

Your `requirements.txt` had ~40 lines, most of them commented-out history, and
pinned four packages that **are not imported anywhere in the codebase**:

| Package | Status |
|---|---|
| `opencv-python-headless` | never imported — removed (~60 MB) |
| `pandas` | never imported — removed |
| `python-dotenv` | never imported — removed |
| `h5py` | pulled in by TensorFlow anyway — removed |

Training-only packages (`scikit-learn`, `matplotlib`, `seaborn`) moved to a
separate `requirements-train.txt`, so deploying the app no longer installs
plotting libraries it never uses.

**The `numpy==1.26.4` pin now carries a comment explaining that it is load-bearing.**
TensorFlow 2.15 is compiled against the NumPy 1.x ABI. If anything drags in
NumPy 2.x you get the notorious *"A module that was compiled using NumPy 1.x
cannot be run in NumPy 2.x"* crash on import. This is the most common way TF
projects break for no apparent reason.

I verified on PyPI that every pinned package publishes a **cp310 Windows wheel**,
so on your Python 3.10.11 nothing has to compile from source.

---

## 3. The `matplotlib.cm.get_cmap` time bomb

`utils/prediction.py` used `cm.get_cmap("jet")`. I tested this: it still works
on matplotlib 3.9 but emits `MatplotlibDeprecationWarning` and **is removed in
matplotlib 3.11**. Grad-CAM would break the day anything upgraded matplotlib.

**Fix:** the jet colormap is now ~4 lines of numpy. Matplotlib is no longer a
runtime dependency at all — one fewer package to install and one fewer thing
that can break.

---

## 4. Your model is locked to TensorFlow 2.15 — now with an escape hatch

I tried loading `waste_model_final.keras` on a modern TensorFlow and got:

```
ModuleNotFoundError: No module named 'keras.src.engine'
TypeError: Could not deserialize class 'Functional'
```

The file was saved by Keras 2. Keras 3 (bundled with every TF ≥ 2.16) cannot
read it. Your pin works today, but it means the first forced dependency upgrade
would make your trained model unloadable and force a full retrain.

**Fix, in two parts:**

- `utils/architecture.py` holds the architecture as code (imported by both
  training and inference, so they can't drift apart).
- `training/export_portable.py` saves the weights as `.weights.h5`. Weights are
  just arrays and load on any TF version.

`utils/prediction.py` now tries the `.keras` file first and falls back to
rebuilding from code + weights automatically. Tested by hiding the `.keras`
file entirely — prediction and Grad-CAM both still worked, with a round-trip
difference of exactly 0.0.

**Run this once:** `python training/export_portable.py`

---

## 5. An operator-precedence bug in `/api/predict`

```python
elif request.is_json and "image_data" in request.get_json(silent=True) or {}:
```

`and` binds tighter than `or`, so Python reads this as
`(is_json and "image_data" in payload) or {}`. Two consequences: the branch
evaluates to a falsy `{}` when the key is missing, and on malformed JSON
`get_json(silent=True)` returns `None`, making `"image_data" in None` raise
`TypeError` — a 500 where a 400 belonged. Split into a proper branch; a
malformed body now returns a clean 400.

---

## 6. Disk growth that would eventually kill the deploy

History was capped at 200 entries, but **the image files were never deleted**.
Worse, every upload was written to disk *before* validation, so corrupt files
were stored too. On a free hosting tier this fills the disk and takes the app
down.

**Fix:** predict first, save second; `prune_uploads()` keeps only the newest 200
files, matching the history cap.

---

## 7. Grad-CAM could have highlighted the wrong class

`app.py` did `CLASS_NAMES.index(...)` using the hardcoded list in
`waste_info.py`, while the model's real output order comes from
`class_indices.json`. They happen to agree today (both alphabetical). If your
dataset folders ever changed, the heatmap would silently explain a different
class than the one displayed. Now indexed against the model's own mapping.

---

## Accuracy and UX improvements

### Phone photos are no longer sideways
Phone cameras store rotation in an EXIF tag; PIL ignores it by default. A photo
that looked upright to you was reaching the model rotated 90°. `ImageOps.exif_transpose`
fixes this — a free accuracy win on real-world mobile uploads, which is exactly
your use case.

### Test-time augmentation
Predictions are averaged over the image and its mirror. Your training used
`horizontal_flip=True`, so the model is already flip-invariant; averaging costs
one extra forward pass and steadies borderline confidences. Toggle with the
`USE_TTA` environment variable.

### Honest uncertainty instead of a confident-looking number
A softmax always sums to 1, so a photo of a face still produces a
confident-looking "clothes 61%". The app now also computes **normalised entropy**
(how spread out the distribution is) and **top-2 margin** (the gap between first
and second place), and shows a "Low Reliability" banner naming the runner-up
when a prediction shouldn't be trusted.

This matters for your specific model. Your own evaluation files show where it
struggles:

| Class | F1 | |
|---|---|---|
| shoes | 0.986 | strongest |
| clothes | 0.982 | |
| glass | 0.874 | |
| plastic | 0.861 | |
| metal | 0.829 | |
| **trash** | **0.793** | weakest |

Overall test accuracy **91.5%**. Top confusions: glass↔metal (17), glass↔plastic
(14), cardboard↔paper (12) — the physically ambiguous pairs, which is a good
sign. The margin check specifically catches these.

---

## Training improvements (only apply if you retrain)

`training/train.py` was rewritten, but **your current model is untouched** — these
only take effect if you rerun training.

- **Fine-tune deeper:** `FINE_TUNE_AT` 100 → 80. The confused pairs are exactly
  the mid-level texture features that need to adapt away from ImageNet.
- **Freeze BatchNorm during fine-tuning.** Letting BN update running statistics
  on small batches is a classic way to destabilise transfer learning.
- **Cosine LR decay** in stage 2 instead of a flat 1e-5.
- **Label smoothing 0.05** for calibrated probabilities — which directly makes
  the new reliability warnings more accurate.
- **Consistent callback monitors.** The original checkpointed on `val_accuracy`
  but early-stopped on `val_loss`, so it could restore weights from a different
  epoch than the one it saved.
- **Separate stage-2 callbacks.** The original reused stage 1's objects.
- **Tracks top-2 accuracy**, the honest metric when glass/plastic/metal
  genuinely overlap.

### One deliberate non-change
MobileNetV2's ImageNet weights expect inputs scaled to **[-1, 1]** via
`preprocess_input`, but your pipeline uses **[0, 1]**. That likely costs you a
point or two of accuracy. I did **not** change it, because training and
inference must use identical scaling — changing one side silently destroys
accuracy, and your existing weights depend on [0, 1]. It's documented in
`train.py` as a deliberate choice for when you next retrain.

---

## Verification

All 12 integration checks pass against the real Flask app:

```
PASS health 200
PASS predict 200
PASS gradcam produced (was always None before)
PASS uncertainty metrics present
PASS tta used
PASS webcam json branch
PASS malformed json -> 400 not 500
PASS corrupt image -> 400
PASS all pages render
PASS dashboard stats
PASS history clear
PASS exif image handled
```
