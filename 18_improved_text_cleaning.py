
import pandas as pd
import re
import html

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load data
df = pd.read_csv("cleaned_buzzfeed.csv")

# Remove common website boilerplate
boilerplate_patterns = [
    r"story continued",
    r"continued below",
    r"story highlights",
    r"read more",
    r"facebook twitter",
]

def remove_boilerplate(text):
    text = html.unescape(str(text))
    text = text.lower()

    for pattern in boilerplate_patterns:
        text = re.sub(pattern, " ", text)

    text = re.sub(r"\s+", " ", text).strip()
    return text

# Combine title and text
X = (
    df["title"].fillna("") + " " +
    df["text"].fillna("")
).apply(remove_boilerplate)

y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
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
print("Training improved Random Forest...")
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
print("\n========== IMPROVED CLEANING RESULTS ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save feature importance
vectorizer = model.named_steps["tfidf"]
classifier = model.named_steps["classifier"]

importance_df = pd.DataFrame({
    "Feature": vectorizer.get_feature_names_out(),
    "Importance": classifier.feature_importances_
})

importance_df = importance_df.sort_values(
    "Importance", ascending=False
)

print("\nTop 20 Features:")
print(importance_df.head(20).to_string(index=False))

importance_df.to_csv(
    "improved_feature_importance.csv",
    index=False
)
