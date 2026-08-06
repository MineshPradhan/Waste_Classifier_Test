"""
training/train.py
------------------
Two-stage transfer-learning trainer for the waste classifier.

Improvements over the original trainer
--------------------------------------
1. Deeper fine-tuning. FINE_TUNE_AT 100 -> 80 unfreezes more of the top
   blocks, which matters because waste textures (crumpled paper vs. cardboard,
   clear glass vs. clear plastic) are exactly the mid-level features that need
   to adapt away from generic ImageNet features. Those are also the pairs the
   current model confuses most.
2. BatchNorm layers stay frozen during fine-tuning. Letting BN update its
   running statistics on small batches is a classic way to destabilise
   transfer learning and is easy to miss.
3. Cosine learning-rate decay in stage 2 instead of a flat 1e-5, so the model
   anneals into a minimum rather than bouncing around it.
4. Label smoothing (0.05). Softmax networks are systematically overconfident;
   smoothing produces better-calibrated probabilities, which directly improves
   the reliability warnings the app now shows.
5. Consistent callback monitors. The original checkpointed on val_accuracy but
   early-stopped on val_loss, so it could restore weights from a different
   epoch than the one it saved to disk.
6. Stage 2 gets its own callbacks and checkpoint path; the original reused
   stage 1's objects.
7. Tracks top-2 accuracy, which is the honest metric for a task where
   glass/plastic/metal genuinely overlap.
8. Saves BOTH the .keras file and portable .weights.h5 — see
   utils/architecture.py for why that matters.

NOTE ON PREPROCESSING
---------------------
This keeps rescale=1/255 to stay consistent with utils/prediction.py.
MobileNetV2's ImageNet weights were actually trained on [-1, 1] inputs
(`mobilenet_v2.preprocess_input`), and switching to that typically buys a
further accuracy point or two. It is left as a deliberate, documented choice
rather than a silent change, because training and inference MUST use the same
scaling — changing one without the other silently destroys accuracy. If you
switch, change it in training/preprocessing.py AND utils/prediction.py
together, then retrain.

Run:
    python training/train.py
"""

import datetime
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np                                          # noqa: E402
import tensorflow as tf                                     # noqa: E402
from tensorflow.keras import callbacks, optimizers          # noqa: E402

from preprocessing import get_data_generators, CLASS_NAMES  # noqa: E402
from utils.architecture import build_model                  # noqa: E402

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
os.makedirs(MODEL_DIR, exist_ok=True)

STAGE1_EPOCHS = 15
STAGE2_EPOCHS = 20
FINE_TUNE_AT = 80          # unfreeze base layers from this index onward
STAGE1_LR = 1e-3
STAGE2_LR = 2e-5
LABEL_SMOOTHING = 0.05

STAGE1_PATH = os.path.join(MODEL_DIR, "waste_model_stage1.keras")
FINAL_PATH = os.path.join(MODEL_DIR, "waste_model_final.keras")
WEIGHTS_PATH = os.path.join(MODEL_DIR, "waste_model.weights.h5")


def make_callbacks(checkpoint_path, patience=6):
    """
    Every callback monitors val_accuracy, so the epoch that gets checkpointed
    and the epoch that gets restored are guaranteed to be the same one.
    """
    return [
        callbacks.ModelCheckpoint(
            checkpoint_path, monitor="val_accuracy", mode="max",
            save_best_only=True, verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=patience,
            restore_best_weights=True, verbose=1,
        ),
        callbacks.CSVLogger(
            os.path.join(MODEL_DIR, "training_log.csv"), append=True
        ),
    ]


def main():
    print(f"TensorFlow {tf.__version__}")
    print("Loading data generators...")
    train_gen, val_gen = get_data_generators()

    class_indices = train_gen.class_indices
    idx_to_class = {v: k for k, v in class_indices.items()}
    with open(os.path.join(MODEL_DIR, "class_indices.json"), "w") as f:
        json.dump(idx_to_class, f, indent=2)
    print("Class indices:", class_indices)

    from sklearn.utils.class_weight import compute_class_weight
    y_train = train_gen.classes
    weights_arr = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    class_weights = {i: float(w) for i, w in enumerate(weights_arr)}
    print("Class weights:", {k: round(v, 3) for k, v in class_weights.items()})

    model, base_model = build_model(num_classes=len(CLASS_NAMES))

    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING)
    metrics = [
        "accuracy",
        tf.keras.metrics.TopKCategoricalAccuracy(k=2, name="top2_accuracy"),
    ]

    # ---------------- Stage 1: train the head only ----------------
    model.compile(optimizer=optimizers.Adam(STAGE1_LR), loss=loss, metrics=metrics)
    model.summary()

    print("\n=== STAGE 1: training classification head (base frozen) ===")
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=STAGE1_EPOCHS,
        class_weight=class_weights,
        callbacks=make_callbacks(STAGE1_PATH, patience=5) + [
            callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1
            )
        ],
    )

    # ---------------- Stage 2: fine-tune the top of the base ----------------
    print("\n=== STAGE 2: fine-tuning top layers of MobileNetV2 ===")
    base_model.trainable = True
    for layer in base_model.layers[:FINE_TUNE_AT]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    trainable = sum(1 for l in base_model.layers if l.trainable)
    print(f"Unfrozen base layers: {trainable}/{len(base_model.layers)}")

    steps_per_epoch = max(1, len(train_gen))
    schedule = optimizers.schedules.CosineDecay(
        initial_learning_rate=STAGE2_LR,
        decay_steps=STAGE2_EPOCHS * steps_per_epoch,
        alpha=0.02,
    )
    model.compile(optimizer=optimizers.Adam(schedule), loss=loss, metrics=metrics)

    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=STAGE2_EPOCHS,
        class_weight=class_weights,
        callbacks=make_callbacks(FINAL_PATH, patience=7),
    )

    # ---------------- Save ----------------
    model.save(FINAL_PATH)
    model.save_weights(WEIGHTS_PATH)
    print(f"\nSaved model   -> {FINAL_PATH}")
    print(f"Saved weights -> {WEIGHTS_PATH}  (loadable on any TF version)")

    def merge(key):
        return [float(v) for v in history1.history.get(key, [])] + \
               [float(v) for v in history2.history.get(key, [])]

    combined = {
        "accuracy": merge("accuracy"),
        "val_accuracy": merge("val_accuracy"),
        "loss": merge("loss"),
        "val_loss": merge("val_loss"),
        "top2_accuracy": merge("top2_accuracy"),
        "val_top2_accuracy": merge("val_top2_accuracy"),
        "stage1_epochs": len(history1.history.get("accuracy", [])),
        "trained_at": datetime.datetime.now().isoformat(),
    }
    with open(os.path.join(MODEL_DIR, "training_history.json"), "w") as f:
        json.dump(combined, f, indent=2)

    best = max(combined["val_accuracy"]) if combined["val_accuracy"] else 0
    print(f"Best validation accuracy: {best:.4f}")
    print("\nTraining complete. Run training/evaluate.py next.")


if __name__ == "__main__":
    main()
