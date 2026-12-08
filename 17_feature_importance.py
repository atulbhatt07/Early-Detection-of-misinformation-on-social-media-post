
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

# Load data
df = pd.read_csv("cleaned_buzzfeed.csv")

X = df["title"].fillna("") + " " + df["text"].fillna("")
y = df["label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Build model
pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
    ),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        )
    )
])

# Train
print("Training Random Forest...")
pipeline.fit(X_train, y_train)

# Extract trained components
vectorizer = pipeline.named_steps["tfidf"]
classifier = pipeline.named_steps["classifier"]

# Extract feature names and importance
feature_names = vectorizer.get_feature_names_out()
importances = classifier.feature_importances_

importance_df = pd.DataFrame({
    "Word or Phrase": feature_names,
    "Importance": importances
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== TOP 20 FEATURES ==========")
print(importance_df.head(20).to_string(index=False))

# Plot
top_features = importance_df.head(20).sort_values(
    "Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Word or Phrase"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.title("Random Forest - Top 20 TF-IDF Features")
plt.tight_layout()

plt.savefig("feature_importance.png", dpi=300)
plt.show()

importance_df.to_csv(
    "feature_importance.csv",
    index=False
)

print("\nSaved feature_importance.png")
print("Saved feature_importance.csv")
