
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ----------------------------------
# 1. Load cleaned dataset
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE_DIR / "cleaned_buzzfeed.csv"
)

# Combine headline and article content
df["combined_text"] = (
    df["title"].fillna("")
    + " "
    + df["text"].fillna("")
)

X = df["combined_text"]
y = df["label"]

print("Dataset shape:", df.shape)

# ----------------------------------
# 2. Split training and testing data
# ----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLIT ==========")

print("Training articles:", len(X_train))
print("Testing articles:", len(X_test))

print("\nTraining labels:")
print(y_train.value_counts())

print("\nTesting labels:")
print(y_test.value_counts())

# ----------------------------------
# 3. Create ML pipeline
# ----------------------------------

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
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )
])

# ----------------------------------
# 4. Train model
# ----------------------------------

print("\nTraining Logistic Regression...")

model.fit(X_train, y_train)

print("Model training completed!")

# ----------------------------------
# 5. Make predictions
# ----------------------------------

y_pred = model.predict(X_test)

# ----------------------------------
# 6. Evaluate model
# ----------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# ----------------------------------
# 7. Confusion matrix
# ----------------------------------

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["FAKE", "REAL"]
)

print("\nConfusion Matrix:")
print(cm)

# ----------------------------------
# 8. Test a new article
# ----------------------------------

sample_news = [
    "A new report claims that scientists have "
    "discovered an important breakthrough."
]

prediction = model.predict(sample_news)

probabilities = model.predict_proba(sample_news)[0]

print("\n========== SAMPLE PREDICTION ==========")

print("Predicted class:", prediction[0])

for label, probability in zip(
    model.classes_,
    probabilities
):
    print(
        f"{label} probability: "
        f"{probability * 100:.2f}%"
    )

print("\nModel experiment completed!")
