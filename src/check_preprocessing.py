from pathlib import Path
import pandas as pd

from preprocessing.pipeline import (
    build_preprocessor,
    FEATURES
)

ROOT = Path(__file__).resolve().parents[1]

train = pd.read_csv(
    ROOT / "data/processed/train.csv"
)

X_train = train[FEATURES]
y_train = train["y"]

scaled = build_preprocessor(scale=True)
X_scaled = scaled.fit_transform(X_train)

unscaled = build_preprocessor(scale=False)
X_unscaled = unscaled.fit_transform(X_train)

print("===== PREPROCESSING CHECK =====")

print("Original shape:", X_train.shape)
print("Scaled shape:", X_scaled.shape)
print("Unscaled shape:", X_unscaled.shape)

print("\n===== SELECTED INPUT FEATURES =====")
print(FEATURES)

print("\n===== ENCODED FEATURES =====")
print(scaled.get_feature_names_out())

print("\nPreprocessing completed successfully.")