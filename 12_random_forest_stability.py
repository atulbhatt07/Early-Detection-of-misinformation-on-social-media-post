
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

# Load data
df = pd.read_csv("cleaned_buzzfeed.csv")

X = df["title"].fillna("") + " " + df["text"].fillna("")
y = df["label"]

# Five-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Random Forest pipeline
model = Pipeline([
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

# Evaluate each fold
scores = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring=["accuracy", "f1_macro"],
    n_jobs=-1
)

print("\n========== RANDOM FOREST STABILITY ==========")

for i, score in enumerate(scores["test_accuracy"], start=1):
    print(f"Fold {i} Accuracy: {score * 100:.2f}%")

print("\nAverage Accuracy:",
      round(scores["test_accuracy"].mean() * 100, 2), "%")

print("Accuracy Standard Deviation:",
      round(scores["test_accuracy"].std() * 100, 2), "%")

print("\nAverage Macro F1:",
      round(scores["test_f1_macro"].mean(), 3))
