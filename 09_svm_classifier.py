
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
df = pd.read_csv("cleaned_buzzfeed.csv")

# 2. Prepare features and labels
X = df["title"].fillna("") + " " + df["text"].fillna("")
y = df["label"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Create SVM pipeline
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
        LinearSVC(C=1.0, random_state=42)
    )
])

# 5. Train model
print("Training SVM...")
model.fit(X_train, y_train)
print("Training completed!")

# 6. Predictions
predictions = model.predict(X_test)

# 7. Evaluation
print("\n========== SVM RESULTS ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=["FAKE", "REAL"]))
