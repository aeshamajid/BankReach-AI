
from pathlib import Path
import pandas as pd

# Load dataset
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "bank.csv"

df = pd.read_csv(DATA_PATH, sep=";")

print("\n===== DATASET SHAPE =====")
print("Records:", df.shape[0])
print("Input features:", df.shape[1] - 1)

print("\n===== FIRST 5 RECORDS =====")
print(df.head())

print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== UNKNOWN VALUES =====")
print(df.eq("unknown").sum())

print("\n===== DUPLICATE RECORDS =====")
print(df.duplicated().sum())

print("\n===== CLASS DISTRIBUTION =====")
print(df["y"].value_counts())

print("\n===== CLASS PERCENTAGES =====")
print(df["y"].value_counts(normalize=True) * 100)

print("\n===== NUMERICAL STATISTICS =====")
print(df.describe().T)
