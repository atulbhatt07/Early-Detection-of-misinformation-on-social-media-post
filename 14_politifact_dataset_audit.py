
import pandas as pd
from pathlib import Path

# Search locations
search_locations = [
    Path.cwd(),
    Path.home() / "Downloads",
    Path.home() / "Desktop"
]

# Required files
required_files = {
    "fake": "PolitiFact_fake_news_content.csv",
    "real": "PolitiFact_real_news_content.csv"
}

found_files = {}

# Automatically locate files
for label, filename in required_files.items():
    for folder in search_locations:
        matches = list(folder.rglob(filename))

        if matches:
            found_files[label] = matches[0]
            break

# Check whether both files exist
if len(found_files) != 2:
    print("ERROR: Could not find both PolitiFact CSV files.")

    for label, filename in required_files.items():
        print(f"{label.upper()}: {found_files.get(label, 'NOT FOUND')}")

    print("\nPlease place both CSV files in your project folder.")
    raise SystemExit

# Load datasets
fake_df = pd.read_csv(found_files["fake"])
real_df = pd.read_csv(found_files["real"])

print("\n========== FILE INFORMATION ==========")
print("Fake file:", found_files["fake"])
print("Real file:", found_files["real"])

print("\nFake dataset shape:", fake_df.shape)
print("Real dataset shape:", real_df.shape)

print("\nFake columns:", fake_df.columns.tolist())
print("Real columns:", real_df.columns.tolist())

# Check required columns
required_columns = {"id", "title", "text"}

for name, df in [("FAKE", fake_df), ("REAL", real_df)]:
    missing = required_columns - set(df.columns)

    if missing:
        print(f"\n{name} dataset missing columns:", missing)
        raise SystemExit

# Assign source labels for inspection only
fake_df["source_label"] = "FAKE"
real_df["source_label"] = "REAL"

# Combine
df = pd.concat([fake_df, real_df], ignore_index=True)

# Normalize text for duplicate checking
df["normalized_text"] = (
    df["text"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Dataset statistics
print("\n========== DATASET STATISTICS ==========")
print("Total articles:", len(df))
print("FAKE rows:", len(fake_df))
print("REAL rows:", len(real_df))

print("\n========== DUPLICATE ANALYSIS ==========")

print(
    "Duplicate IDs:",
    df["id"].duplicated().sum()
)

print(
    "Duplicate normalized texts:",
    df["normalized_text"].duplicated().sum()
)

# Check articles appearing under both labels
nonempty = df[df["normalized_text"] != ""]

label_counts = nonempty.groupby(
    "normalized_text"
)["source_label"].nunique()

conflicting_texts = label_counts[label_counts > 1]

print(
    "Texts appearing under both labels:",
    len(conflicting_texts)
)

# Inspect ID prefixes
print("\n========== ID LABEL CHECK ==========")

for name, data in [("FAKE", fake_df), ("REAL", real_df)]:
    ids = data["id"].fillna("").astype(str)

    real_ids = ids.str.contains("Real", case=False).sum()
    fake_ids = ids.str.contains("Fake", case=False).sum()

    print(f"\n{name} CSV:")
    print("IDs containing Real:", real_ids)
    print("IDs containing Fake:", fake_ids)

# Missing values
print("\n========== MISSING VALUES ==========")
print(df[["id", "title", "text"]].isnull().sum())

# Show examples of conflicting articles
if len(conflicting_texts) > 0:
    print("\n========== CONFLICTING ARTICLE EXAMPLES ==========")

    examples = nonempty[
        nonempty["normalized_text"].isin(
            conflicting_texts.index
        )
    ][["id", "title", "source_label"]]

    print(examples.head(10).to_string(index=False))

print("\nAudit completed.")
