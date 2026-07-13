"""
evaluate.py
===========
Loads a trained model, runs it over the test set, and reports/saves:
  - test loss & accuracy
  - classification report (precision/recall/F1)
  - confusion matrix heatmap

Usage:
    python -m src.evaluate --model models/densenet_parkinson.keras \
        --test_dir /path/to/test --threshold 0.5
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

from src.preprocessing import load_test_dataset, prepare_dataset
from src.model import focal_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the Parkinson's classifier")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--test_dir", type=str, required=True)
    parser.add_argument("--img_size", type=int, nargs=2, default=(224, 224))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.5,
                         help="Decision threshold; can be loaded from models/threshold.json")
    parser.add_argument("--output_dir", type=str, default="results")
    return parser.parse_args()


def load_threshold(threshold_arg, threshold_file="models/threshold.json"):
    """Use CLI threshold unless the calibrated threshold file exists and CLI is default."""
    if threshold_arg != 0.5:
        return threshold_arg
    if os.path.exists(threshold_file):
        with open(threshold_file) as f:
            data = json.load(f)
        return data.get("threshold", 0.5)
    return threshold_arg


def main():
    args = parse_args()
    img_size = tuple(args.img_size)
    threshold = load_threshold(args.threshold)
    print(f"Using decision threshold: {threshold}")

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading model...")
    model = keras.models.load_model(
        args.model, custom_objects={"focal_loss_fn": focal_loss()}
    )

    print("Loading test data...")
    test_ds = load_test_dataset(args.test_dir, img_size=img_size, batch_size=args.batch_size)
    test_ds = prepare_dataset(test_ds)

    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")

    y_true, y_pred_probs = [], []
    for images, labels in test_ds:
        y_true.extend(labels.numpy())
        preds = model.predict(images, verbose=0)
        y_pred_probs.extend(preds.flatten())

    y_pred = [1 if p > threshold else 0 for p in y_pred_probs]

    report = classification_report(y_true, y_pred, target_names=["Healthy", "Parkinson"])
    print("\nClassification Report:\n", report)
    with open(os.path.join(args.output_dir, "classification_report.txt"), "w") as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=["Healthy", "Parkinson"],
                yticklabels=["Healthy", "Parkinson"])
    plt.title("Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "confusion_matrix.png"), dpi=150)
    print(f"Confusion matrix saved to {args.output_dir}/confusion_matrix.png")


if __name__ == "__main__":
    main()
