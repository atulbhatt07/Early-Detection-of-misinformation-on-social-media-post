
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Load preprocessed dataset
BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE_DIR / "preprocessed_buzzfeed.csv"
)

# 2. Combine title and article text
df["combined_text"] = (
    df["clean_title"].fillna("")
    + " "
    + df["clean_text"].fillna("")
)

# 3. Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

# 4. Convert text into numerical features
X = vectorizer.fit_transform(df["combined_text"])

# 5. Display results
print("\n========== TF-IDF RESULTS ==========")

print("Number of articles:", X.shape[0])
print("Number of features:", X.shape[1])

print("\nFirst 20 vocabulary words:")

print(
    list(vectorizer.get_feature_names_out()[:20])
)

print("\nTF-IDF matrix:")

print(X.shape)

print("\nFirst article numerical representation:")

print(X[0].toarray()[0][:20])

print("\nTF-IDF completed successfully!")
