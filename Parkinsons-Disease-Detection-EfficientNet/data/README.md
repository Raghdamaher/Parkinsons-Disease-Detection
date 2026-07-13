# Data

Raw image data is **not** committed to this repository. Populate this
directory locally (or point `--train_dir` / `--test_dir` at wherever your
data actually lives) using the layout below.

```
split_data/
├── train/
│   ├── healthy_train_all/
│   └── patient_train_all/
└── test/
    ├── healthy_test_all/
    └── patient_test_all/
```

See `dataset_info.md` for class definitions and preprocessing notes.
