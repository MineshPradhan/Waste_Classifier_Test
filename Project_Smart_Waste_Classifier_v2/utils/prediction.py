"""
utils/prediction.py
--------------------
Inference pipeline for the Smart Waste Classifier.

What changed vs. the original version
-------------------------------------
1. Grad-CAM now actually works. The original called
   `model.get_layer("mobilenetv2_1.00_224").output` — but that base model is
   called twice (once when it is built standalone, once inside our model), so
   in Keras it has multiple inbound nodes and `.output` is ill-defined. The
   exception was swallowed by app.py's try/except, so the heatmap silently
   came back as None every single time. We now split the network into
   base -> head and run the tape over that split, which is graph-safe.
2. No matplotlib at inference time. The old code used `matplotlib.cm.get_cmap`,
   which is deprecated and scheduled for removal in matplotlib 3.11. The jet
   colormap is now computed directly in numpy, so serving needs one fewer
   dependency and cannot break on a matplotlib upgrade.
3. No `layer.output_shape`. That attribute was removed in Keras 3, so the old
   layer-finding code would crash on any TensorFlow >= 2.16. We read shapes in
   a way that works on both Keras 2 and Keras 3.
4. EXIF orientation is respected. Phone photos carry a rotation flag; PIL
   ignores it by default, so a sideways photo was being fed to the model.
5. Test-time augmentation (optional) averages the prediction over the image
   and its mirror. Training used horizontal_flip, so the model is already
   flip-invariant — this costs one extra forward pass and slightly steadies
   the confidence numbers.
6. Uncertainty is measured with normalised entropy and top-2 margin, not just
   max probability. A softmax always sums to 1, so an unfamiliar object still
   produces a confident-looking number; entropy catches the "spread out and
   unsure" case that raw confidence hides.
7. Thread-safe single load, so two simultaneous requests can't both start
   loading the model.

IMPORTANT — preprocessing must not be "improved" casually:
training used `ImageDataGenerator(rescale=1/255)` with a plain squashing
resize to 224x224. Inference therefore does exactly the same. Switching to
`mobilenet_v2.preprocess_input` or a letterbox resize would silently wreck
accuracy on the *existing* weights. Those are retraining-time changes.
"""

from __future__ import annotations

import base64
import io
import json
import os
import threading

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from utils.waste_info import CLASS_NAMES, get_confidence_label, get_waste_info

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
MODEL_PATH = os.path.join(MODEL_DIR, "waste_model_final.keras")
CLASS_INDEX_PATH = os.path.join(MODEL_DIR, "class_indices.json")
IMG_SIZE = (224, 224)

# Enable/disable test-time augmentation without touching code.
USE_TTA = os.environ.get("USE_TTA", "true").lower() == "true"

WEIGHTS_PATH = os.path.join(MODEL_DIR, "waste_model.weights.h5")

_model = None
_idx_to_class = None
_gradcam_parts = None          # (feature_model, head_layers) or None
_load_lock = threading.Lock()


def _n_classes_from_index_file(default: int = 10) -> int:
    try:
        with open(CLASS_INDEX_PATH) as f:
            return len(json.load(f))
    except Exception:
        return default


def _load_model_with_fallback():
    """
    Try the serialized .keras file first; fall back to rebuilding the
    architecture from code and loading portable weights.

    The .keras file was written by Keras 2 and cannot be read by Keras 3
    (TensorFlow >= 2.16). Rather than hard-failing on a future upgrade, we
    rebuild the network from utils/architecture.py and load the weights — run
    training/export_portable.py once to produce that weights file.
    """
    first_error = None

    if os.path.exists(MODEL_PATH):
        try:
            return tf.keras.models.load_model(MODEL_PATH, compile=False)
        except Exception as exc:
            first_error = exc
            print(f"[model] .keras load failed ({type(exc).__name__}); trying portable weights.")

    if os.path.exists(WEIGHTS_PATH):
        from utils.architecture import build_model
        model, _ = build_model(num_classes=_n_classes_from_index_file(), weights=None)
        model.load_weights(WEIGHTS_PATH)
        print("[model] Loaded from portable weights.")
        return model

    raise RuntimeError(
        f"Could not load the model.\n"
        f"  .keras attempt: {first_error}\n"
        f"  No portable weights at {os.path.abspath(WEIGHTS_PATH)}.\n\n"
        "If the error mentions \"keras.src.engine\", you are running "
        "TensorFlow >= 2.16 against a model saved by Keras 2. Either install "
        "tensorflow-cpu==2.15.1, or run training/export_portable.py on a "
        "TF 2.15 environment to generate portable weights."
    )


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_model_once():
    """Load the Keras model and class mapping exactly once, safely."""
    global _model, _idx_to_class, _gradcam_parts

    if _model is not None:
        return _model

    with _load_lock:
        if _model is not None:            # another thread won the race
            return _model

        if not os.path.exists(MODEL_PATH) and not os.path.exists(WEIGHTS_PATH):
            raise FileNotFoundError(
                f"No trained model found at {os.path.abspath(MODEL_PATH)}. "
                "Run training/train.py first, or place a trained .keras file there."
            )

        model = _load_model_with_fallback()

        if os.path.exists(CLASS_INDEX_PATH):
            with open(CLASS_INDEX_PATH) as f:
                raw = json.load(f)
            idx_to_class = {int(k): v for k, v in raw.items()}
        else:
            idx_to_class = {i: name for i, name in enumerate(CLASS_NAMES)}

        n_out = int(model.output_shape[-1]) if hasattr(model, "output_shape") \
            else int(model.outputs[0].shape[-1])
        if len(idx_to_class) != n_out:
            raise ValueError(
                f"class_indices.json lists {len(idx_to_class)} classes but the "
                f"model outputs {n_out}. These must match — retrain or fix the file."
            )

        _model = model
        _idx_to_class = idx_to_class
        _gradcam_parts = _build_gradcam_parts(model)

        print(f"Model loaded ({n_out} classes). Grad-CAM ready: {_gradcam_parts is not None}")
        return _model


def get_class_names() -> list:
    """Class names in model-output order (index 0 first)."""
    load_model_once()
    return [_idx_to_class[i] for i in sorted(_idx_to_class)]


def _submodel_output_rank(layer) -> int:
    """
    Rank of a nested sub-model's own output, without touching `layer.output`.

    `layer.output` and `layer.output_shape` are defined per inbound node. The
    MobileNetV2 base is built standalone and then called inside our model, so
    depending on the Keras version it can carry more than one node — and then
    those properties are ambiguous and raise. A Functional model's `.outputs`
    always refers to its OWN graph, so it is well-defined either way.
    """
    outs = getattr(layer, "outputs", None)
    if not outs:
        return -1
    shape = getattr(outs[0], "shape", None)
    return len(shape) if shape is not None else -1


def _apply_layer(layer, tensor):
    """Call a layer in inference mode, tolerating layers that reject `training`."""
    try:
        return layer(tensor, training=False)
    except TypeError:
        return layer(tensor)


def _build_gradcam_parts(model):
    """
    Split the network into (feature_extractor, head_layers).

    We look for the nested sub-model (the MobileNetV2 base) whose own output is
    4D. Everything after it in model.layers is the classification head, applied
    as a simple chain. The base model is used directly as the feature
    extractor, so nothing has to be reconstructed and the multiple-inbound-node
    problem never arises.
    """
    base_index = None
    for i, layer in enumerate(model.layers):
        if hasattr(layer, "layers") and _submodel_output_rank(layer) == 4:
            base_index = i
            break

    if base_index is None:
        print("[Grad-CAM] No 4D sub-model found; heatmaps disabled.")
        return None

    base = model.layers[base_index]
    head_layers = model.layers[base_index + 1:]
    if not head_layers:
        print("[Grad-CAM] No head layers after the base; heatmaps disabled.")
        return None

    return base, head_layers


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def load_pil_image(image_bytes: bytes) -> Image.Image:
    """Decode bytes to an upright RGB PIL image (honouring EXIF rotation)."""
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)     # phone photos are often rotated
    return img.convert("RGB")


def preprocess_image(image_bytes: bytes):
    """
    Returns (batch_array, display_image).

    Matches training exactly: squash-resize to 224x224, scale to [0, 1].
    """
    pil_img = load_pil_image(image_bytes)
    resized = pil_img.resize(IMG_SIZE, Image.BILINEAR)
    arr = np.asarray(resized, dtype="float32") / 255.0
    return np.expand_dims(arr, axis=0), resized


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def _uncertainty_metrics(probs: np.ndarray) -> dict:
    """
    Normalised entropy and top-2 margin.

    Entropy is 0 when the model is certain and 1 when it is maximally
    confused, regardless of how many classes there are. Margin is the gap
    between first and second place — a small gap means the model is really
    choosing between two options, which raw confidence alone won't tell you.
    """
    p = np.clip(probs, 1e-12, 1.0)
    entropy = float(-(p * np.log(p)).sum() / np.log(len(p)))
    order = np.sort(probs)[::-1]
    margin = float(order[0] - order[1]) if len(order) > 1 else 1.0
    return {"entropy": round(entropy, 4), "margin": round(margin, 4)}


def predict_image(image_bytes: bytes, use_tta: bool | None = None) -> dict:
    """
    Full prediction: preprocess -> forward pass -> top-3 -> waste metadata.
    Returns a JSON-serialisable dict (same keys as before, plus extras).
    """
    model = load_model_once()
    if use_tta is None:
        use_tta = USE_TTA

    input_arr, _ = preprocess_image(image_bytes)

    if use_tta:
        batch = np.concatenate([input_arr, input_arr[:, :, ::-1, :]], axis=0)
        probs = model.predict(batch, verbose=0).mean(axis=0)
        probs = probs / probs.sum()
    else:
        probs = model.predict(input_arr, verbose=0)[0]

    n_top = min(3, len(probs))
    top_indices = np.argsort(probs)[-n_top:][::-1]
    top3 = [
        {"class": _idx_to_class[int(i)], "confidence": round(float(probs[i]) * 100, 2)}
        for i in top_indices
    ]

    best_idx = int(top_indices[0])
    best_class = _idx_to_class[best_idx]
    best_confidence = float(probs[best_idx])

    metrics = _uncertainty_metrics(probs)
    confidence_info = get_confidence_label(best_confidence)

    # An unfamiliar object (a face, a pet, a blank wall) still yields a softmax
    # that sums to 1, so flag high entropy or a thin margin as "unreliable"
    # rather than presenting a clean-looking answer the user shouldn't trust.
    unreliable = (
        best_confidence < 0.45
        or metrics["entropy"] > 0.55
        or metrics["margin"] < 0.12
    )

    waste_meta = get_waste_info(best_class)

    return {
        "predicted_class": best_class,
        "confidence": round(best_confidence * 100, 2),
        "confidence_level": confidence_info["level"],
        "confidence_message": confidence_info["message"],
        "top3": top3,
        "uncertainty": metrics,
        "unreliable": bool(unreliable),
        "tta_used": bool(use_tta),
        "waste_info": {
            "display_name": waste_meta["display_name"],
            "material": waste_meta["material"],
            "biodegradable": waste_meta["biodegradable"],
            "recyclable": waste_meta["recyclable"],
            "hazard_level": waste_meta["hazard_level"],
            "special_handling": waste_meta["special_handling"],
            "disposal": waste_meta["disposal"],
            "reuse_ideas": waste_meta["reuse_ideas"],
            "environmental_impact": waste_meta["environmental_impact"],
            "safety_warning": waste_meta["safety_warning"],
            "icon": waste_meta["icon"],
        },
    }


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------
def _jet_colormap(values: np.ndarray) -> np.ndarray:
    """
    Classic 'jet' colormap, computed in pure numpy.

    Avoids matplotlib entirely at serving time (one less dependency, and
    immune to the get_cmap removal in matplotlib 3.11).
    Input: float array in [0, 1]. Output: uint8 RGB array.
    """
    t = np.clip(values, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def compute_heatmap(image_bytes: bytes, class_index: int | None = None) -> np.ndarray | None:
    """Raw Grad-CAM heatmap in [0, 1], shape (H, W). None if unavailable."""
    load_model_once()
    if _gradcam_parts is None:
        return None

    feature_model, head_layers = _gradcam_parts
    input_arr, _ = preprocess_image(image_bytes)
    x = tf.convert_to_tensor(input_arr, dtype=tf.float32)

    with tf.GradientTape() as tape:
        features = _apply_layer(feature_model, x)
        tape.watch(features)
        h = features
        for layer in head_layers:
            h = _apply_layer(layer, h)
        if class_index is None:
            class_index = int(tf.argmax(h[0]))
        class_channel = h[:, class_index]

    grads = tape.gradient(class_channel, features)
    if grads is None:
        return None

    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(features[0] * pooled, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)

    peak = tf.reduce_max(heatmap)
    if float(peak) <= 0.0:
        return None
    heatmap = heatmap / peak

    heatmap = tf.image.resize(heatmap[..., tf.newaxis], IMG_SIZE, method="bilinear")
    return heatmap.numpy().squeeze()


def generate_gradcam(image_bytes: bytes, predicted_class_index: int | None = None,
                     alpha: float = 0.4) -> str | None:
    """
    Grad-CAM overlay as a base64 PNG data URI, or None if it can't be produced.

    This is an explainability aid, not proof the model reasoned correctly —
    it shows which regions the gradients say mattered most.
    """
    heatmap = compute_heatmap(image_bytes, predicted_class_index)
    if heatmap is None:
        return None

    _, display_img = preprocess_image(image_bytes)
    base = np.asarray(display_img, dtype=np.float32)
    colored = _jet_colormap(heatmap).astype(np.float32)

    overlay = np.clip(colored * alpha + base * (1.0 - alpha), 0, 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
