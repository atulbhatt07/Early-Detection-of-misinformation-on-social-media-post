
import os
import random
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_NAME = "distilbert-base-uncased"

MAX_LENGTH = 256
BATCH_SIZE = 4
EPOCHS = 3
LEARNING_RATE = 2e-5

RANDOM_STATE = 42

# Reproducibility
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

# Select device
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("Using device:", DEVICE)

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv("cleaned_buzzfeed.csv")

df = df.dropna(subset=["label"]).copy()

# Combine title and article text
df["combined_text"] = (
    df["title"].fillna("").astype(str)
    + " "
    + df["text"].fillna("").astype(str)
).str.strip()

# Remove empty articles
df = df[df["combined_text"] != ""].copy()

# Label mapping
label_map = {
    "REAL": 0,
    "FAKE": 1
}

df["label_id"] = df["label"].map(label_map)
df = df.dropna(subset=["label_id"]).copy()
df["label_id"] = df["label_id"].astype(int)

X = df["combined_text"].tolist()
y = df["label_id"].tolist()

print("\nDataset size:", len(df))
print("Label distribution:")
print(df["label"].value_counts())

# ==========================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ==========================================

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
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

# ==========================================
# 4. LOAD TOKENIZER
# ==========================================

print("\nLoading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# ==========================================
# 5. CREATE PYTORCH DATASET
# ==========================================

class NewsDataset(Dataset):

    def __init__(self, texts, labels, tokenizer):

        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        self.labels = torch.tensor(
            labels,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }

        item["labels"] = self.labels[index]

        return item


train_dataset = NewsDataset(X_train, y_train, tokenizer)
val_dataset = NewsDataset(X_val, y_val, tokenizer)
test_dataset = NewsDataset(X_test, y_test, tokenizer)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE
)

# ==========================================
# 6. LOAD DISTILBERT MODEL
# ==========================================

print("\nLoading pretrained DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={0: "REAL", 1: "FAKE"},
    label2id={"REAL": 0, "FAKE": 1}
)

model.to(DEVICE)

# ==========================================
# 7. OPTIMIZER
# ==========================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

# ==========================================
# 8. EVALUATION FUNCTION
# ==========================================

def evaluate_model(loader):

    model.eval()

    total_loss = 0
    predictions = []
    actual_labels = []

    with torch.no_grad():

        for batch in loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            total_loss += outputs.loss.item()

            predicted = torch.argmax(
                outputs.logits,
                dim=1
            )

            predictions.extend(
                predicted.cpu().numpy()
            )

            actual_labels.extend(
                labels.cpu().numpy()
            )

    average_loss = total_loss / len(loader)

    accuracy = accuracy_score(
        actual_labels,
        predictions
    )

    macro_f1 = f1_score(
        actual_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    return average_loss, accuracy, macro_f1


# ==========================================
# 9. TRAINING LOOP
# ==========================================

best_val_f1 = -1

os.makedirs("distilbert_fake_news_model", exist_ok=True)

print("\n========== DISTILBERT TRAINING ==========")

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0

    for batch in train_loader:

        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        loss.backward()

        optimizer.step()

        total_train_loss += loss.item()

    average_train_loss = (
        total_train_loss / len(train_loader)
    )

    val_loss, val_accuracy, val_f1 = evaluate_model(
        val_loader
    )

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    print("Training Loss:", round(average_train_loss, 4))
    print("Validation Loss:", round(val_loss, 4))
    print("Validation Accuracy:", round(val_accuracy, 4))
    print("Validation Macro F1:", round(val_f1, 4))

    # Save best model using validation macro F1
    if val_f1 > best_val_f1:

        best_val_f1 = val_f1

        model.save_pretrained(
            "distilbert_fake_news_model"
        )

        tokenizer.save_pretrained(
            "distilbert_fake_news_model"
        )

        print("Best model saved!")

# ==========================================
# 10. FINAL TEST EVALUATION
# ==========================================

print("\n========== FINAL TEST EVALUATION ==========")

# Reload the best validation checkpoint
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert_fake_news_model"
)

model.to(DEVICE)

test_loss, test_accuracy, test_f1 = evaluate_model(
    test_loader
)

print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("Test Macro F1:", round(test_f1, 4))

# Detailed classification report
model.eval()

all_predictions = []
all_actual = []

with torch.no_grad():

    for batch in test_loader:

        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        predictions = torch.argmax(
            outputs.logits,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_actual.extend(
            labels.cpu().numpy()
        )

print("\nClassification Report:")

print(
    classification_report(
        all_actual,
        all_predictions,
        labels=[0, 1],
        target_names=["REAL", "FAKE"],
        zero_division=0
    )
)

print("\nDistilBERT training completed!")
print("Saved model: distilbert_fake_news_model/")