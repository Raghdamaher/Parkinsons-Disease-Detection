"""
inference.py
============
Reusable helpers for running the trained model on a single image (or a
directory of images) at inference time. Backs demo/predict_image.py.
"""

import json
import os

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.model import focal_loss


DEFAULT_THRESHOLD = 0.5


def load_model(model_path):
    return keras.models.load_model(
        model_path, custom_objects={"focal_loss_fn": focal_loss()}
    )


def load_threshold(models_dir="models"):
    threshold_path = os.path.join(models_dir, "threshold.json")
    if os.path.exists(threshold_path):
        with open(threshold_path) as f:
            return json.load(f).get("threshold", DEFAULT_THRESHOLD)
    return DEFAULT_THRESHOLD


def preprocess_image(image_path, img_size=(224, 224)):
    """Load and resize a single image into a batch-of-1 tensor.

    Note: model.py already bakes densenet.preprocess_input into the graph,
    so raw [0, 255] pixel values are passed in here.
    """
    img = keras.utils.load_img(image_path, target_size=img_size)
    arr = keras.utils.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    return arr


def predict(model, image_path, img_size=(224, 224), threshold=DEFAULT_THRESHOLD):
    """Return (label, probability) for a single image."""
    x = preprocess_image(image_path, img_size=img_size)
    prob = float(model.predict(x, verbose=0)[0][0])
    label = "Parkinson" if prob > threshold else "Healthy"
    return label, prob
