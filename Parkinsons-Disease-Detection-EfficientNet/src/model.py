"""
model.py
========
Model definition: DenseNet121 backbone (ImageNet-pretrained) + classification
head, and the focal loss used to train it.

Note: despite the repo's folder name referencing EfficientNet, the backbone
implemented here is DenseNet121, matching the original training script.
Swap `build_model()`'s base_model line if you want to switch backbones.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import DenseNet121

from src.augmentation import build_augmentation_pipeline


def focal_loss(gamma=2.0, alpha=0.25):
    """Binary focal loss factory.

    Down-weights easy (well-classified) examples so the model focuses on
    hard, often minority-class, examples during training.
    """
    def focal_loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)

        p_t = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
        loss = -alpha * tf.pow(1. - p_t, gamma) * tf.math.log(p_t)
        return tf.reduce_mean(loss)

    return focal_loss_fn


def build_model(input_shape=(224, 224, 3)):
    """Build the DenseNet121-based binary classifier.

    Returns (model, base_model) so callers can toggle base_model.trainable
    during fine-tuning phases.
    """
    data_augmentation = build_augmentation_pipeline()

    base_model = DenseNet121(weights="imagenet", include_top=False, input_shape=input_shape)
    base_model.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = data_augmentation(inputs)
    x = keras.applications.densenet.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs, name="densenet121_parkinson")
    return model, base_model


def compile_model(model, learning_rate=1e-3, gamma=2.0, alpha=0.25):
    """Compile (or re-compile) the model with focal loss and Adam."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=focal_loss(gamma=gamma, alpha=alpha),
        metrics=["accuracy"],
    )
    return model


def unfreeze_top_layers(base_model, num_trainable_from_end=30):
    """Unfreeze the last `num_trainable_from_end` layers of base_model for
    fine-tuning, keeping everything before that frozen."""
    base_model.trainable = True
    for layer in base_model.layers[:-num_trainable_from_end]:
        layer.trainable = False
    return base_model
