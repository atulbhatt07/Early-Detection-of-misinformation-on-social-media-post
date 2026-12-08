
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Load dataset
df = pd.read_csv("cleaned_buzzfeed.csv")

X = df["title"].fillna("") + " " + df["text"].fillna("")
y = df["label"].map({"REAL": 0, "FAKE": 1})

# First separate the final test set
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Divide remaining data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

# Build model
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

# Train
print("Training Random Forest...")
model.fit(X_train, y_train)

# Use validation data to choose threshold
val_probabilities = model.predict_proba(X_val)[:, 1]

print("\n========== VALIDATION RESULTS ==========")

for threshold in [0.30, 0.40, 0.50, 0.60, 0.70]:

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    print(f"\nThreshold: {threshold}")

    print(
        "Accuracy:",
        round(accuracy_score(y_val, val_predictions), 3)
    )

    print(
        "Fake Precision:",
        round(precision_score(
            y_val, val_predictions, zero_division=0
        ), 3)
    )

    print(
        "Fake Recall:",
        round(recall_score(
            y_val, val_predictions, zero_division=0
        ), 3)
    )

    print(
        "Fake F1:",
        round(f1_score(
            y_val, val_predictions, zero_division=0
        ), 3)
    )

# Evaluate on untouched test set using default threshold
test_probabilities = model.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= 0.50).astype(int)

print("\n========== FINAL TEST RESULTS ==========")
print("Threshold used: 0.50")
print("Test Accuracy:", round(
    accuracy_score(y_test, test_predictions) * 100, 2
), "%")
print("Test Fake Recall:", round(
    recall_score(y_test, test_predictions), 3
))
print("Test Fake F1:", round(
    f1_score(y_test, test_predictions), 3
))
