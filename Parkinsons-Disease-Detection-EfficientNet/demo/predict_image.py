"""
predict_image.py
=================
Small CLI demo: run the trained model on one image and print the result.

Usage:
    python demo/predict_image.py --image path/to/image.png \
        --model models/densenet_parkinson.keras
"""

import argparse
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.inference import load_model, load_threshold, predict


def parse_args():
    parser = argparse.ArgumentParser(description="Predict Parkinson's vs Healthy for one image")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--model", type=str, default="models/densenet_parkinson.keras")
    parser.add_argument("--img_size", type=int, nargs=2, default=(224, 224))
    return parser.parse_args()


def main():
    args = parse_args()
    model = load_model(args.model)
    threshold = load_threshold()

    label, prob = predict(model, args.image, img_size=tuple(args.img_size), threshold=threshold)
    print(f"Image: {args.image}")
    print(f"Prediction: {label}  (probability of Parkinson = {prob:.4f}, threshold = {threshold:.2f})")


if __name__ == "__main__":
    main()
