
import pandas as pd
from pathlib import Path

# Load combined dataset
BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "combined_buzzfeed.csv")

# ----------------------------------
# 1. Duplicate investigation
# ----------------------------------

print("\n========== DUPLICATE INVESTIGATION ==========")

duplicate_text = df[
    df["text"].duplicated(keep=False)
].sort_values("text")

print("Duplicate article records:", len(duplicate_text))

print(
    duplicate_text[["id", "label", "title"]].to_string(
        index=False
    )
)

# Check whether duplicate text has conflicting labels
label_counts = (
    duplicate_text.groupby("text")["label"].nunique()
)

print("\nDuplicate texts with conflicting labels:")
print(label_counts[label_counts > 1].shape[0])

# ----------------------------------
# 2. Publication date investigation
# ----------------------------------

print("\n========== DATE INVESTIGATION ==========")

print("\nFirst 20 raw date values:")

print(
    df["publish_date"].dropna().head(20).to_string(
        index=False
    )
)

print("\nDate value types:")
print(df["publish_date"].dropna().map(type).value_counts())

print("\nUnique date formats (first 20 values):")

for value in df["publish_date"].dropna().unique()[:20]:
    print(repr(value))

# ----------------------------------
# 3. Text quality
# ----------------------------------

print("\n========== TEXT QUALITY ==========")

print("Empty article texts:",
      (df["text"].fillna("").str.strip() == "").sum())

print("Empty titles:",
      (df["title"].fillna("").str.strip() == "").sum())

# ----------------------------------
# 4. Dataset summary
# ----------------------------------

print("\n========== FINAL SUMMARY ==========")

print("Total records:", len(df))
print("Total fake:", (df["label"] == "FAKE").sum())
print("Total real:", (df["label"] == "REAL").sum())

print("\nAnalysis completed!")
