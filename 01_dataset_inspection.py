
import pandas as pd
import os

# Current project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Search for CSV files inside the project
csv_files = []

for root, dirs, files in os.walk(BASE_DIR):

    # Ignore virtual environment and Git folders
    dirs[:] = [
        d for d in dirs
        if d not in [".venv", ".git", "__pycache__"]
    ]

    for file in files:
        if file.endswith(".csv"):
            csv_files.append(os.path.join(root, file))

print("\n========== AVAILABLE DATASETS ==========")

for i, file in enumerate(csv_files, 1):
    print(f"{i}. {file}")

if not csv_files:
    print("No CSV files found in the project!")
    raise SystemExit

# Load first CSV file for inspection
file_path = csv_files[0]

df = pd.read_csv(file_path)

print("\n========== DATASET INSPECTION ==========")

print("\nSelected file:", file_path)

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset information:")
df.info()
