
import pandas as pd
import re
import html
import unicodedata
from pathlib import Path

# ----------------------------------
# 1. Load cleaned dataset
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "cleaned_buzzfeed.csv")

print("Original dataset:", df.shape)

# ----------------------------------
# 2. Create preprocessing function
# ----------------------------------

def preprocess_text(text):

    if pd.isna(text):
        return ""

    # Convert to string
    text = str(text)

    # Decode HTML entities
    text = html.unescape(text)

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Convert to lowercase
    text = text.lower()

    # Remove special characters but retain
    # letters, digits, whitespace and apostrophes
    text = re.sub(r"[^\w\s']", " ", text)

    # Normalize multiple spaces
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing spaces
    text = text.strip()

    return text


# ----------------------------------
# 3. Apply preprocessing
# ----------------------------------

df["clean_text"] = df["text"].apply(
    preprocess_text
)

df["clean_title"] = df["title"].apply(
    preprocess_text
)

# ----------------------------------
# 4. Compare original and clean text
# ----------------------------------

print("\n========== TEXT COMPARISON ==========")

for i in range(3):

    print("\nOriginal:")
    print(df["text"].iloc[i][:300])

    print("\nCleaned:")
    print(df["clean_text"].iloc[i][:300])

    print("-" * 60)


# ----------------------------------
# 5. Calculate word counts
# ----------------------------------

df["original_word_count"] = (
    df["text"].fillna("").str.split().str.len()
)

df["clean_word_count"] = (
    df["clean_text"].str.split().str.len()
)

print("\n========== WORD COUNT ==========")

print(
    df.groupby("label")[
        ["original_word_count", "clean_word_count"]
    ].mean().round(2)
)


# ----------------------------------
# 6. Check empty cleaned texts
# ----------------------------------

print("\nEmpty cleaned articles:")

print(
    (df["clean_text"].str.strip() == "").sum()
)


# ----------------------------------
# 7. Save processed dataset
# ----------------------------------

output_path = BASE_DIR / "preprocessed_buzzfeed.csv"

df.to_csv(output_path, index=False)

print("\nPreprocessed dataset saved successfully!")
print(output_path)
