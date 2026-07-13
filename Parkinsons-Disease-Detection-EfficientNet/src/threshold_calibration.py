"""
threshold_calibration.py
=========================
The original script used a fixed 0.5 decision threshold. This module finds
a calibrated threshold on the validation set (maximizing F1) and saves it
to models/threshold.json for evaluate.py / inference.py to reuse. It also
plots the ROC and precision-recall curves.

Usage:
    python -m src.threshold_calibration --model models/densenet_parkinson.keras \
        --train_dir /path/to/train
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve, auc, f1_score
from tensorflow import keras

from src.preprocessing import load_train_val_datasets, prepare_dataset
from src.model import focal_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Calibrate decision threshold on validation data")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--train_dir", type=str, required=True,
                         help="Same directory used for training; the validation split is re-derived")
    parser.add_argument("--img_size", type=int, nargs=2, default=(224, 224))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--models_dir", type=str, default="models")
    return parser.parse_args()


def find_best_threshold(y_true, y_pred_probs):
    """Sweep thresholds and return the one maximizing F1 score."""
    thresholds = np.linspace(0.05, 0.95, 91)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        preds = (np.array(y_pred_probs) > t).astype(int)
        f1 = f1_score(y_true, preds)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1


def main():
    args = parse_args()
    img_size = tuple(args.img_size)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.models_dir, exist_ok=True)

    print("Loading model...")
    model = keras.models.load_model(
        args.model, custom_objects={"focal_loss_fn": focal_loss()}
    )

    print("Loading validation data...")
    _, val_ds = load_train_val_datasets(args.train_dir, img_size=img_size, batch_size=args.batch_size)
    val_ds = prepare_dataset(val_ds)

    y_true, y_pred_probs = [], []
    for images, labels in val_ds:
        y_true.extend(labels.numpy())
        preds = model.predict(images, verbose=0)
        y_pred_probs.extend(preds.flatten())

    y_true = np.array(y_true)
    y_pred_probs = np.array(y_pred_probs)

    best_t, best_f1 = find_best_threshold(y_true, y_pred_probs)
    print(f"Best threshold: {best_t:.2f} (F1 = {best_f1:.4f})")

    with open(os.path.join(args.models_dir, "threshold.json"), "w") as f:
        json.dump({"threshold": float(best_t), "f1_at_threshold": float(best_f1)}, f, indent=2)

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "roc_curve.png"), dpi=150)
    plt.close()

    # Precision-Recall curve
    precision, recall, _ = precision_recall_curve(y_true, y_pred_probs)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "precision_recall_curve.png"), dpi=150)
    plt.close()

    print(f"Curves saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
