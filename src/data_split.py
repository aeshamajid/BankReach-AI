
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "bank.csv"
OUTPUT_DIR = ROOT / "data" / "processed"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Load dataset
df = pd.read_csv(DATA_PATH, sep=";")

# Remove leakage feature
df = df.drop(columns=["duration"])

# Encode target
df["y"] = df["y"].map({"no": 0, "yes": 1})

# Stratified train-test split
train_df, test_df = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df["y"]
)

# Save datasets
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_df.to_csv(
    OUTPUT_DIR / "train.csv", index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test.csv", index=False
)

# Display split information
print("===== DATA SPLIT =====")
print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)

print("\n===== TRAIN CLASS DISTRIBUTION =====")
print(train_df["y"].value_counts())

print("\n===== TEST CLASS DISTRIBUTION =====")
print(test_df["y"].value_counts())

print("\n===== LEAKAGE PREVENTION =====")
print("Duration feature removed.")

print("\nDatasets saved successfully.")
