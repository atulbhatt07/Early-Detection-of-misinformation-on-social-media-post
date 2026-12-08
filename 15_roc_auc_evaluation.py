
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    accuracy_score,
    classification_report
)

# Load dataset
df = pd.read_csv("cleaned_buzzfeed.csv")

X = df["title"].fillna("") + " " + df["text"].fillna("")
y = df["label"].map({"REAL": 0, "FAKE": 1})

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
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

# Train
print("Training Random Forest...")
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Fake-news probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Metrics
accuracy = accuracy_score(y_test, predictions)
auc = roc_auc_score(y_test, probabilities)

print("\n========== ROC-AUC RESULTS ==========")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("ROC-AUC:", round(auc, 4))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["REAL", "FAKE"]
    )
)

# ROC curve
fpr, tpr, thresholds = roc_curve(
    y_test,
    probabilities
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {auc:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random baseline"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Fake News Detection")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig("roc_curve.png", dpi=300)
plt.show()

print("\nROC curve saved as roc_curve.png")
