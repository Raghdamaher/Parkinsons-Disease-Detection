"""
dataset.py
==========
High-level dataset assembly: wires together preprocessing.py to produce
ready-to-train train/val/test tf.data.Datasets, and computes class weights
to correct for imbalance between healthy and patient samples.
"""

import os

from src.preprocessing import (
    load_train_val_datasets,
    load_test_dataset,
    prepare_dataset,
)


def get_datasets(train_dir, test_dir, img_size=(224, 224), batch_size=32,
                  validation_split=0.2, seed=123):
    """Build the train, validation, and test tf.data.Datasets."""
    train_ds, val_ds = load_train_val_datasets(
        train_dir, img_size=img_size, batch_size=batch_size,
        validation_split=validation_split, seed=seed,
    )
    test_ds = load_test_dataset(test_dir, img_size=img_size, batch_size=batch_size, seed=seed)

    train_ds = prepare_dataset(train_ds)
    val_ds = prepare_dataset(val_ds)
    test_ds = prepare_dataset(test_ds)

    return train_ds, val_ds, test_ds


def compute_class_weights(train_dir,
                           healthy_folder="healthy_train_all",
                           patient_folder="patient_train_all"):
    """Compute inverse-frequency class weights to counter class imbalance.

    Returns a dict: {0: weight_for_healthy, 1: weight_for_patient}
    """
    healthy_count = len(os.listdir(os.path.join(train_dir, healthy_folder)))
    patient_count = len(os.listdir(os.path.join(train_dir, patient_folder)))
    total = healthy_count + patient_count

    class_weight = {
        0: total / (2.0 * healthy_count),
        1: total / (2.0 * patient_count),
    }
    return class_weight
