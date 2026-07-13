"""
train.py
========
Entry point for training the Parkinson's detection model end-to-end:
  Phase 1: train the classification head with the backbone frozen.
  Phase 2: unfreeze the top backbone layers and fine-tune at a low LR.

Usage:
    python -m src.train --train_dir /path/to/train --test_dir /path/to/test
"""

import argparse
import os

from tensorflow import keras

from src.dataset import get_datasets, compute_class_weights
from src.model import build_model, compile_model, unfreeze_top_layers


def parse_args():
    parser = argparse.ArgumentParser(description="Train Parkinson's DenseNet121 classifier")
    parser.add_argument("--train_dir", type=str, required=True)
    parser.add_argument("--test_dir", type=str, required=True)
    parser.add_argument("--img_size", type=int, nargs=2, default=(224, 224))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs_phase1", type=int, default=25)
    parser.add_argument("--epochs_phase2", type=int, default=15)
    parser.add_argument("--patience_phase1", type=int, default=6)
    parser.add_argument("--patience_phase2", type=int, default=4)
    parser.add_argument("--unfreeze_layers", type=int, default=30)
    parser.add_argument("--lr_phase1", type=float, default=1e-3)
    parser.add_argument("--lr_phase2", type=float, default=1e-5)
    parser.add_argument("--output", type=str, default="models/densenet_parkinson.keras")
    return parser.parse_args()


def main():
    args = parse_args()
    img_size = tuple(args.img_size)

    print("Loading data...")
    train_ds, val_ds, test_ds = get_datasets(
        args.train_dir, args.test_dir, img_size=img_size, batch_size=args.batch_size,
    )

    class_weight = compute_class_weights(args.train_dir)
    print(f"Class weights: {class_weight}")

    print("Building model...")
    model, base_model = build_model(input_shape=img_size + (3,))
    compile_model(model, learning_rate=args.lr_phase1)

    print("Phase 1: training classification head...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_phase1,
        class_weight=class_weight,
        callbacks=[keras.callbacks.EarlyStopping(patience=args.patience_phase1,
                                                   restore_best_weights=True)],
    )

    print("Phase 2: fine-tuning top backbone layers...")
    unfreeze_top_layers(base_model, num_trainable_from_end=args.unfreeze_layers)
    compile_model(model, learning_rate=args.lr_phase2)

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_phase2,
        class_weight=class_weight,
        callbacks=[keras.callbacks.EarlyStopping(patience=args.patience_phase2,
                                                   restore_best_weights=True)],
    )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    model.save(args.output)
    print(f"Model saved to {args.output}")


if __name__ == "__main__":
    main()
