"""
augmentation.py
================
Keras preprocessing layers used for on-the-fly training augmentation.
Kept separate so it can be swapped/extended without touching model.py.
"""

from tensorflow import keras
from tensorflow.keras import layers


def build_augmentation_pipeline():
    """Return a Sequential block of augmentation layers.

    These layers are inert during inference (training=False), so it's safe
    to bake them directly into the model graph.
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
        ],
        name="data_augmentation",
    )
