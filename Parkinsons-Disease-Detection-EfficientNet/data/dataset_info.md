# Dataset Info

## Classes

| Label | Folder name(s)                          | Meaning        |
|-------|------------------------------------------|-----------------|
| 0     | `healthy_train_all`, `healthy_test_all`   | Healthy control |
| 1     | `patient_train_all`, `patient_test_all`   | Parkinson's patient |

## Preprocessing

- Images are resized to 224x224 (see `IMG_SIZE` in `src/train.py`).
- Pixel values are passed through `keras.applications.densenet.preprocess_input`
  inside the model graph (`src/model.py`), so raw `[0, 255]` images should be
  fed in — no manual normalization is needed upstream.
- Labels are binarized via `src/preprocessing.py::map_labels` (anything
  non-zero becomes class 1).

## Class imbalance

`src/dataset.py::compute_class_weights` computes inverse-frequency weights
from the training folder counts, applied during `model.fit(..., class_weight=...)`
in both training phases. Focal loss (`src/model.py::focal_loss`) is used on
top of this to further emphasize hard/minority examples.

## Splits

- Train/validation: `train_dir`, split 80/20 (`validation_split=0.2`,
  `seed=123`) inside `src/preprocessing.py`.
- Test: a fully separate `test_dir`, held out and untouched during training.
