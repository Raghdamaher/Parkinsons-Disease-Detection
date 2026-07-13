"""
preprocessing.py
================
Loading raw image folders into tf.data.Dataset objects and normalizing labels.

Expected directory layout (per split):
    <TRAIN_DIR>/healthy_train_all/*.png
    <TRAIN_DIR>/patient_train_all/*.png

    <TEST_DIR>/healthy_test_all/*.png
    <TEST_DIR>/patient_test_all/*.png
"""

import tensorflow as tf


def load_train_val_datasets(train_dir, img_size=(224, 224), batch_size=32,
                             validation_split=0.2, seed=123):
    """Load the training directory and split it into train/val tf.data.Datasets."""
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=validation_split,
        subset="training",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        class_names=["healthy_train_all", "patient_train_all"],
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=validation_split,
        subset="validation",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        class_names=["healthy_train_all", "patient_train_all"],
    )

    return train_ds, val_ds


def load_test_dataset(test_dir, img_size=(224, 224), batch_size=32, seed=123):
    """Load the held-out test directory."""
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        class_names=["healthy_test_all", "patient_test_all"],
    )
    return test_ds


def map_labels(image, label):
    """Binarize labels: 0 stays 0 (healthy), anything else becomes 1 (patient)."""
    return image, tf.where(label == 0, 0, 1)


def prepare_dataset(ds, shuffle_buffer=None, augment_fn=None, batch_prefetch=True):
    """Apply label mapping, optional shuffling/augmentation, and prefetch."""
    ds = ds.map(map_labels, num_parallel_calls=tf.data.AUTOTUNE)

    if shuffle_buffer:
        ds = ds.shuffle(shuffle_buffer)

    if augment_fn is not None:
        ds = ds.map(lambda x, y: (augment_fn(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)

    if batch_prefetch:
        ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds
