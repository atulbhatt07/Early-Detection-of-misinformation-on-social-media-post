
import pandas as pd
import re
from pathlib import Path

# ---------------------------------------
# 1. Load combined dataset
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "combined_buzzfeed.csv")

print("Original dataset shape:", df.shape)

# ---------------------------------------
# 2. Handle missing article text
# ---------------------------------------

df["text"] = df["text"].fillna("")
df["title"] = df["title"].fillna("")

# ---------------------------------------
# 3. Remove duplicate article texts
# ---------------------------------------

before = len(df)

df = df.drop_duplicates(
    subset=["text"],
    keep="first"
).copy()

after = len(df)

print("\n========== DUPLICATE REMOVAL ==========")
print("Before:", before)
print("After:", after)
print("Removed:", before - after)

# ---------------------------------------
# 4. Extract timestamps
# ---------------------------------------

def extract_timestamp(value):

    if pd.isna(value):
        return None

    match = re.search(r"(\d{13})", str(value))

    if match:
        return int(match.group(1))

    return None


df["timestamp_ms"] = df["publish_date"].apply(
    extract_timestamp
)

# ---------------------------------------
# 5. Convert timestamps to datetime
# ---------------------------------------

df["publish_date_parsed"] = pd.to_datetime(
    df["timestamp_ms"],
    unit="ms",
    errors="coerce",
    utc=True
)

print("\n========== DATE CONVERSION ==========")

print(
    "Valid dates:",
    df["publish_date_parsed"].notna().sum()
)

print(
    "Missing dates:",
    df["publish_date_parsed"].isna().sum()
)

print("\nFirst 10 converted dates:")

print(
    df[["publish_date", "publish_date_parsed"]]
    .head(10)
    .to_string(index=False)
)

# ---------------------------------------
# 6. Final dataset statistics
# ---------------------------------------

print("\n========== FINAL DATASET ==========")

print("Total records:", len(df))

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

# ---------------------------------------
# 7. Save cleaned dataset
# ---------------------------------------

output_path = BASE_DIR / "cleaned_buzzfeed.csv"

df.to_csv(output_path, index=False)

print("\nCleaned dataset saved successfully!")
print(output_path)
