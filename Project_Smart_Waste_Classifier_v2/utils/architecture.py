"""
utils/architecture.py
----------------------
Single source of truth for the model architecture.

Why this file exists
--------------------
`model/waste_model_final.keras` was saved by Keras 2 (TensorFlow 2.15). Keras 3
— which ships with every TensorFlow from 2.16 onward — cannot deserialize it:

    ModuleNotFoundError: No module named 'keras.src.engine'
    TypeError: Could not deserialize class 'Functional'

That means the original project is permanently pinned to TensorFlow 2.15. It
works, but it is a dead end: the day a dependency forces a TF upgrade, the
trained model becomes unloadable and has to be retrained from scratch.

The fix is to keep the *architecture* as code and the *weights* as data.
Weights files are just arrays — far more portable across versions than a
serialized graph. `build_model()` below reconstructs the exact same network,
so `build_model(); model.load_weights(...)` works on any TensorFlow version.

Both training and inference import this function, so the architecture can
never drift between the two.
"""

import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SIZE = (224, 224)
NUM_CLASSES = 10
DENSE_UNITS = 256
DROPOUT_RATE = 0.3


def build_model(num_classes: int = NUM_CLASSES, weights: str | None = "imagenet"):
    """
    Rebuild the exact architecture used in training.

    Parameters
    ----------
    num_classes : number of output classes.
    weights     : "imagenet" when training from scratch, or None when the
                  weights are about to be loaded from a checkpoint (skips a
                  pointless download).

    Returns (model, base_model).
    """
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights=weights,
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    x = layers.Dense(DENSE_UNITS, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs, outputs), base_model
