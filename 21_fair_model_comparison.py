
import pandas as pd
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

# 1. Configuration
RANDOM_STATE = 42
MODEL_PATH = "distilbert_fake_news_model"
BATCH_SIZE = 4

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("Using device:", DEVICE)

# 2. Load and prepare data
df = pd.read_csv("cleaned_buzzfeed.csv")

df["combined_text"] = (
    df["title"].fillna("").astype(str)
    + " "
    + df["text"].fillna("").astype(str)
).str.strip()

df = df[df["combined_text"] != ""].copy()

label_map = {"REAL": 0, "FAKE": 1}

X = df["combined_text"].tolist()
y = df["label"].map(label_map).tolist()

# 3. Reproduce the exact DistilBERT splits
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y_train_val
)

print("\nTraining articles:", len(X_train))
print("Validation articles:", len(X_val))
print("Test articles:", len(X_test))

# 4. Train Random Forest on the same training data
print("\nTraining Random Forest...")

rf_model = Pipeline([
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

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)
rf_probabilities = rf_model.predict_proba(X_test)[:, 1]

# 5. Load saved DistilBERT
print("\nLoading trained DistilBERT...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

bert_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

bert_model.to(DEVICE)
bert_model.eval()

# 6. Prepare DistilBERT test data
class NewsDataset(Dataset):

    def __init__(self, texts, labels):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt"
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }
        item["labels"] = self.labels[index]
        return item


test_dataset = NewsDataset(X_test, y_test)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE
)

# 7. DistilBERT predictions
print("\nEvaluating DistilBERT...")

bert_predictions = []
bert_probabilities = []

with torch.no_grad():

    for batch in test_loader:

        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)

        outputs = bert_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        bert_predictions.extend(predictions.cpu().numpy())
        bert_probabilities.extend(
            probabilities[:, 1].cpu().numpy()
        )

# 8. Compare metrics
def calculate_metrics(name, predictions, probabilities):

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "FAKE Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "FAKE Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "Macro F1": f1_score(
            y_test, predictions, average="macro"
        ),
        "ROC-AUC": roc_auc_score(
            y_test, probabilities
        )
    }


results = [
    calculate_metrics(
        "Random Forest",
        rf_predictions,
        rf_probabilities
    ),
    calculate_metrics(
        "DistilBERT",
        bert_predictions,
        bert_probabilities
    )
]

results_df = pd.DataFrame(results)

print("\n========== FAIR MODEL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

print("\n========== RANDOM FOREST REPORT ==========")
print(classification_report(
    y_test,
    rf_predictions,
    labels=[0, 1],
    target_names=["REAL", "FAKE"],
    zero_division=0
))

print("\n========== DISTILBERT REPORT ==========")
print(classification_report(
    y_test,
    bert_predictions,
    labels=[0, 1],
    target_names=["REAL", "FAKE"],
    zero_division=0
))

results_df.to_csv("fair_model_comparison.csv", index=False)

print("\nComparison saved: fair_model_comparison.csv")
