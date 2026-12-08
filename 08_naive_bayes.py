
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE_DIR / "cleaned_buzzfeed.csv"
)

# 2. Prepare input and output
X = (
    df["title"].fillna("")
    + " "
    + df["text"].fillna("")
)

y = df["label"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Create Naive Bayes pipeline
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
        MultinomialNB(alpha=1.0)
    )
])

# 5. Train model
print("Training Naive Bayes...")

model.fit(X_train, y_train)

print("Training completed!")

# 6. Predict
y_pred = model.predict(X_test)

# 7. Evaluate
print("\n========== NAIVE BAYES RESULTS ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, y_pred) * 100, 2),
    "%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# 8. Confusion matrix
print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=["FAKE", "REAL"]
    )
)

print("\nNaive Bayes experiment completed!")
