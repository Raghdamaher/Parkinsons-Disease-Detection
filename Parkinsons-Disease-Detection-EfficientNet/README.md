# Parkinson's Disease Detection

Binary image classifier (Healthy vs. Parkinson's) built on a **DenseNet121**
backbone pretrained on ImageNet, with focal loss and class-weighted training
to handle class imbalance.

> **Naming note:** this repo's folder name references EfficientNet, but the
> implemented backbone is DenseNet121 (matching the original training
> script). See `src/model.py` if you want to swap in EfficientNet instead.

## Project Structure

```
├── data/                     # Dataset docs (data itself is not versioned)
├── notebooks/                 # Exploratory / analysis notebooks
├── src/                       # Core library code
│   ├── preprocessing.py       # Dataset loading, label mapping
│   ├── augmentation.py        # Keras augmentation layers
│   ├── dataset.py             # Dataset assembly + class weights
│   ├── model.py                # DenseNet121 architecture + focal loss
│   ├── train.py                # Two-phase training (head, then fine-tune)
│   ├── evaluate.py             # Test-set metrics, confusion matrix
│   ├── threshold_calibration.py# Optimal decision threshold, ROC/PR curves
│   └── inference.py            # Single-image prediction helpers
├── models/                    # Saved model + calibrated threshold
├── results/                   # Generated plots and reports
├── demo/predict_image.py      # CLI demo for one image
└── examples/                  # Sample prediction output
```

## Setup

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### 1. Train

```bash
python -m src.train --train_dir /path/to/train --test_dir /path/to/test
```

Trains in two phases: (1) frozen backbone, head-only; (2) fine-tunes the top
30 backbone layers at a lower learning rate. Saves to
`models/densenet_parkinson.keras`.

### 2. Calibrate decision threshold (optional but recommended)

```bash
python -m src.threshold_calibration --model models/densenet_parkinson.keras \
    --train_dir /path/to/train
```

Finds the threshold that maximizes F1 on the validation split and writes
`models/threshold.json`. Also saves ROC and precision-recall curves to `results/`.

### 3. Evaluate

```bash
python -m src.evaluate --model models/densenet_parkinson.keras --test_dir /path/to/test
```

Prints a classification report and saves a confusion matrix to `results/`.

### 4. Predict a single image

```bash
python demo/predict_image.py --image path/to/scan.png
```

## Data

See `data/README.md` and `data/dataset_info.md` for expected directory
layout and class definitions. Raw images are not committed to this repo.

## License

MIT — see `LICENSE`.
