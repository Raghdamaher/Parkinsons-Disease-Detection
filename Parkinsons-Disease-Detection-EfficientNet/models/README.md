# models/

Generated artifacts land here after running the scripts:

- `densenet_parkinson.keras` — produced by `python -m src.train ...`
- `threshold.json` — produced by `python -m src.threshold_calibration ...`

(The original tree names the model file `efficientnet_parkinson.keras`; it's
renamed here to `densenet_parkinson.keras` since the backbone is DenseNet121 —
see the note in the root README.)
