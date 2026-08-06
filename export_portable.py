"""
training/export_portable.py
----------------------------
Convert the Keras-2 model file into a version-independent weights file.

Run this ONCE, on your current TensorFlow 2.15 environment:

    python training/export_portable.py

It writes model/waste_model.weights.h5. After that, utils/prediction.py can
rebuild the network from utils/architecture.py and load those weights on ANY
TensorFlow version — so a future TF upgrade no longer means retraining.

Nothing is deleted: the original .keras file stays exactly where it is and is
still tried first.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import tensorflow as tf                                    # noqa: E402

from utils.architecture import build_model                 # noqa: E402

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
KERAS_PATH = os.path.join(MODEL_DIR, "waste_model_final.keras")
WEIGHTS_PATH = os.path.join(MODEL_DIR, "waste_model.weights.h5")
CLASS_INDEX_PATH = os.path.join(MODEL_DIR, "class_indices.json")


def _versions() -> str:
    """
    Report versions without assuming where __version__ lives.

    On TensorFlow 2.15 `tf.keras` is a lazy-loaded shim and does NOT expose
    __version__, so `tf.keras.__version__` raises AttributeError. The standalone
    `keras` package does expose it.
    """
    keras_ver = "unknown"
    try:
        import keras
        keras_ver = keras.__version__
    except Exception:
        keras_ver = getattr(tf.keras, "__version__", "unknown")
    return f"TensorFlow {tf.__version__} / Keras {keras_ver}"


def main():
    print(_versions())

    if not os.path.exists(KERAS_PATH):
        sys.exit(f"ERROR: {KERAS_PATH} not found. Train the model first.")

    print(f"Loading {KERAS_PATH} ...")
    try:
        model = tf.keras.models.load_model(KERAS_PATH, compile=False)
    except Exception as exc:
        sys.exit(
            f"ERROR: could not load the model: {exc}\n\n"
            "If this says \"No module named 'keras.src.engine'\", you are on "
            "TensorFlow >= 2.16. Run this script on TensorFlow 2.15.1 "
            "(pip install tensorflow-cpu==2.15.1), which is what the model "
            "was saved with."
        )

    n_classes = int(model.output_shape[-1])
    print(f"Loaded. Output classes: {n_classes}")

    model.save_weights(WEIGHTS_PATH)
    print(f"Weights written to {WEIGHTS_PATH}")

    # Verify the round trip: rebuild from code, load the weights, compare.
    print("Verifying round-trip ...")
    rebuilt, _ = build_model(num_classes=n_classes, weights=None)
    rebuilt.load_weights(WEIGHTS_PATH)

    import numpy as np
    probe = np.random.rand(1, 224, 224, 3).astype("float32")
    a = model.predict(probe, verbose=0)
    b = rebuilt.predict(probe, verbose=0)
    diff = float(np.abs(a - b).max())

    if diff < 1e-4:
        print(f"OK — rebuilt model matches original (max diff {diff:.2e})")
    else:
        print(f"WARNING — outputs differ by {diff:.2e}. Check architecture.py "
              "matches how the model was actually trained.")

    if os.path.exists(CLASS_INDEX_PATH):
        with open(CLASS_INDEX_PATH) as f:
            print("Classes:", list(json.load(f).values()))

    print("\nDone. utils/prediction.py will now fall back to these weights "
          "automatically if the .keras file ever fails to load.")


if __name__ == "__main__":
    main()
