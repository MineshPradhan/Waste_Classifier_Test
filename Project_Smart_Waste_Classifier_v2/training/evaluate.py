"""
training/evaluate.py
---------------------
Generates all evaluation artifacts required for the academic report:
  - training/validation accuracy curves
  - training/validation loss curves
  - confusion matrix
  - full classification report (precision/recall/F1 per class)
  - identification of most-confused class pairs

Run AFTER training/train.py has produced model/waste_model_final.keras
    python training/evaluate.py
Outputs are written to model/evaluation/
"""

import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

from preprocessing import get_test_generator, CLASS_NAMES, get_data_generators

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
OUT_DIR = os.path.join(MODEL_DIR, "evaluation")
os.makedirs(OUT_DIR, exist_ok=True)


def plot_training_curves():
    history_path = os.path.join(MODEL_DIR, "training_history.json")
    if not os.path.exists(history_path):
        print("No training_history.json found — skipping curve plots.")
        return
    with open(history_path) as f:
        h = json.load(f)

    epochs = range(1, len(h["accuracy"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, h["accuracy"], label="Training Accuracy")
    plt.plot(epochs, h["val_accuracy"], label="Validation Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(OUT_DIR, "accuracy_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, h["loss"], label="Training Loss")
    plt.plot(epochs, h["val_loss"], label="Validation Loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(OUT_DIR, "loss_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print("Saved accuracy_curve.png and loss_curve.png")


def evaluate_on_test_set(test_dir=None):
    """
    If you created a held-out dataset_test/ folder, pass its path.
    Otherwise this falls back to the validation split (less rigorous,
    but still useful — note this clearly in your report).
    """
    model_path = os.path.join(MODEL_DIR, "waste_model_final.keras")
    if not os.path.exists(model_path):
        print("No trained model found at", model_path)
        return
    model = tf.keras.models.load_model(model_path)

    if test_dir and os.path.isdir(test_dir):
        gen = get_test_generator(test_dir)
        print(f"Evaluating on held-out test set: {test_dir}")
    else:
        print("WARNING: No separate test set provided — evaluating on the "
              "validation split instead. For a rigorous academic report, "
              "create dataset_test/<class>/ with images never used in "
              "training or validation.")
        _, gen = get_data_generators()

    y_true = gen.classes
    y_pred_probs = model.predict(gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    labels = [gen.class_indices[c] for c in CLASS_NAMES if c in gen.class_indices]
    label_names = [c for c in CLASS_NAMES if c in gen.class_indices]

    # Classification report
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=label_names,
        output_dict=True, zero_division=0,
    )
    with open(os.path.join(OUT_DIR, "classification_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred, labels=labels, target_names=label_names, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_names, yticklabels=label_names)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved confusion_matrix.png")

    # Most-confused class pairs (off-diagonal hotspots)
    confused_pairs = []
    for i in range(len(cm)):
        for j in range(len(cm)):
            if i != j and cm[i][j] > 0:
                confused_pairs.append((label_names[i], label_names[j], int(cm[i][j])))
    confused_pairs.sort(key=lambda x: -x[2])

    print("\n=== Most commonly confused class pairs ===")
    for true_cls, pred_cls, count in confused_pairs[:10]:
        print(f"  {true_cls:12s} misclassified as {pred_cls:12s}: {count} times")

    with open(os.path.join(OUT_DIR, "confused_pairs.json"), "w") as f:
        json.dump(confused_pairs[:20], f, indent=2)

    overall_acc = report["accuracy"]
    print(f"\nOverall accuracy: {overall_acc*100:.2f}%")

    return report


if __name__ == "__main__":
    plot_training_curves()
    test_dir = os.path.join(MODEL_DIR, "..", "dataset_test")
    evaluate_on_test_set(test_dir if os.path.isdir(test_dir) else None)
