"""
training/preprocessing.py
--------------------------
Handles dataset loading, splitting, augmentation, duplicate detection, and
class-distribution analysis for the Smart Waste Classification project.

Expected dataset layout (matches the Kaggle "garbage-classification-v2" set):

    dataset/
        battery/
            img001.jpg
            ...
        biological/
        cardboard/
        clothes/
        glass/
        metal/
        paper/
        plastic/
        shoes/
        trash/

Run this file directly to get a quick report on your dataset before training:
    python training/preprocessing.py
"""

import os
import hashlib
import json
from collections import defaultdict

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = (224, 224)          # standard input size for MobileNetV2 / EfficientNetB0
BATCH_SIZE = 32
DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset")
CLASS_NAMES = [
    "battery", "biological", "cardboard", "clothes", "glass",
    "metal", "paper", "plastic", "shoes", "trash",
]


def analyze_class_distribution(dataset_dir: str = DATASET_DIR) -> dict:
    """Count images per class and flag heavy imbalance."""
    counts = {}
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(dataset_dir, cls)
        if os.path.isdir(cls_dir):
            counts[cls] = len([
                f for f in os.listdir(cls_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])
        else:
            counts[cls] = 0

    total = sum(counts.values())
    print("\n=== Class distribution ===")
    for cls, n in counts.items():
        pct = (n / total * 100) if total else 0
        print(f"  {cls:12s}: {n:5d} images  ({pct:5.1f}%)")
    print(f"  {'TOTAL':12s}: {total:5d} images")

    if total > 0:
        max_count, min_count = max(counts.values()), min([c for c in counts.values() if c > 0] or [0])
        if min_count > 0 and max_count / min_count > 3:
            print("\n  WARNING: Significant class imbalance detected "
                  f"(largest class is {max_count / min_count:.1f}x the smallest). "
                  "Consider class weighting during training.")
    return counts


def find_duplicate_images(dataset_dir: str = DATASET_DIR) -> dict:
    """
    Detect exact duplicate images (by file hash) across the dataset.
    Duplicates across train/val/test splits cause data leakage, so it's
    important to catch and remove them before splitting.
    """
    hashes = defaultdict(list)
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(dataset_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        for fname in os.listdir(cls_dir):
            fpath = os.path.join(cls_dir, fname)
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            try:
                with open(fpath, "rb") as f:
                    file_hash = hashlib.md5(f.read()).hexdigest()
                hashes[file_hash].append(fpath)
            except Exception as e:
                print(f"  Could not hash {fpath}: {e}")

    duplicates = {h: paths for h, paths in hashes.items() if len(paths) > 1}
    print(f"\n=== Duplicate check ===")
    if duplicates:
        print(f"  Found {len(duplicates)} sets of duplicate images.")
        for h, paths in list(duplicates.items())[:10]:
            print(f"   - {paths}")
        if len(duplicates) > 10:
            print(f"   ... and {len(duplicates) - 10} more sets")
    else:
        print("  No exact duplicates found.")
    return duplicates


def get_data_generators(dataset_dir: str = DATASET_DIR,
                         img_size=IMG_SIZE,
                         batch_size=BATCH_SIZE,
                         val_split=0.15):
    """
    Build train/validation generators from a single labeled folder using an
    80/15 (train/val) split with a further held-out test set expected to
    live in a separate `dataset_test/` folder OR sliced from train here.

    Augmentation is applied ONLY to the training generator to avoid leaking
    augmented validation data into the accuracy metric.
    """
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        validation_split=val_split,
    )

    # Validation data must NOT be augmented — only rescaled.
    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=val_split,
    )

    train_gen = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        classes=CLASS_NAMES,
        shuffle=True,
        seed=42,
    )

    val_gen = val_datagen.flow_from_directory(
        dataset_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        classes=CLASS_NAMES,
        shuffle=False,
        seed=42,
    )

    return train_gen, val_gen


def get_test_generator(test_dir: str, img_size=IMG_SIZE, batch_size=BATCH_SIZE):
    """
    Build a generator for a held-out test set that was NEVER seen during
    training or validation (recommended: split off ~10% of raw images into
    dataset_test/<class>/ before you ever call get_data_generators()).
    """
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)
    return test_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASS_NAMES,
        shuffle=False,
    )


if __name__ == "__main__":
    print("Analyzing dataset at:", os.path.abspath(DATASET_DIR))
    analyze_class_distribution()
    find_duplicate_images()
