
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# --------------------------------
# 1. Load datasets
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

fake_path = BASE_DIR / "BuzzFeed_fake_news_content.csv"
real_path = BASE_DIR / "BuzzFeed_real_news_content.csv"

fake_df = pd.read_csv(fake_path)
real_df = pd.read_csv(real_path)

# --------------------------------
# 2. Add labels
# --------------------------------

fake_df["label"] = "FAKE"
real_df["label"] = "REAL"

# --------------------------------
# 3. Combine datasets
# --------------------------------

df = pd.concat(
    [fake_df, real_df],
    ignore_index=True
)

print("\n========== COMBINED DATASET ==========")
print("Total records:", len(df))
print("Total columns:", len(df.columns))

# --------------------------------
# 4. Class distribution
# --------------------------------

print("\n========== CLASS DISTRIBUTION ==========")
print(df["label"].value_counts())

# --------------------------------
# 5. Missing values
# --------------------------------

print("\n========== MISSING VALUES ==========")

missing = pd.DataFrame({
    "Missing Count": df.isnull().sum(),
    "Missing Percentage": (
        df.isnull().mean() * 100
    ).round(2)
})

print(missing)

# --------------------------------
# 6. Duplicate analysis
# --------------------------------

print("\n========== DUPLICATES ==========")

print("Duplicate IDs:", df["id"].duplicated().sum())
print("Duplicate articles:", df["text"].duplicated().sum())

# --------------------------------
# 7. Text analysis
# --------------------------------

df["text"] = df["text"].fillna("")
df["title"] = df["title"].fillna("")

df["word_count"] = df["text"].apply(
    lambda x: len(str(x).split())
)

print("\n========== WORD COUNT ==========")

print(
    df.groupby("label")["word_count"].describe()
)

# --------------------------------
# 8. Publication date analysis
# --------------------------------

df["publish_date_parsed"] = pd.to_datetime(
    df["publish_date"],
    errors="coerce",
    utc=True
)

print("\nValid publication dates:")
print(df["publish_date_parsed"].notna().sum())

# --------------------------------
# 9. Visualizations
# --------------------------------

sns.set_theme(style="whitegrid")

# Chart 1: Fake vs Real distribution

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="label",
    hue="label",
    legend=False
)

plt.title("Fake vs Real News Distribution")
plt.xlabel("News Category")
plt.ylabel("Number of Articles")
plt.tight_layout()
plt.savefig("class_distribution.png")
plt.show()

# Chart 2: Word count distribution

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="label",
    y="word_count",
    hue="label",
    legend=False
)

plt.title("Article Word Count Distribution")
plt.xlabel("News Category")
plt.ylabel("Word Count")
plt.tight_layout()
plt.savefig("word_count_distribution.png")
plt.show()

# Chart 3: Missing values

plt.figure(figsize=(10, 5))

missing["Missing Percentage"].plot(
    kind="bar"
)

plt.title("Missing Values by Column")
plt.ylabel("Missing Percentage (%)")
plt.xlabel("Columns")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("missing_values.png")
plt.show()

# --------------------------------
# 10. Save combined dataset
# --------------------------------

output_path = BASE_DIR / "combined_buzzfeed.csv"

df.to_csv(output_path, index=False)

print("\nCombined dataset saved successfully!")
print("Location:", output_path)
