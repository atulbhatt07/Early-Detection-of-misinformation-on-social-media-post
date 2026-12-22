"""
TruthGuard AI - Validation Context Experiment

Compares title-only, first-256-token, and full-article chunk-average
predictions on the VALIDATION split only.

Reproduces the split used by the training workflow:
1) 80% development / 20% test, stratified, random_state=42
2) 75% train / 25% validation within the 80% development portion,
   stratified, random_state=42

The held-out test set is not evaluated or used by this script.

Run from the project root:
    python 23_validation_context_experiment.py
"""

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from transformers import AutoTokenizer, AutoModelForSequenceClassification


DATASET_PATH = "cleaned_buzzfeed.csv"
MODEL_PATH = "distilbert_fake_news_model"
MAX_LENGTH = 256
BATCH_SIZE = 8
RANDOM_STATE = 42
LABEL_MAP = {"REAL": 0, "FAKE": 1}


def choose_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_validation_data():
    df = pd.read_csv(DATASET_PATH)

    # Match the training script's preprocessing and label mapping.
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["combined_text"] = (df["title"] + " " + df["text"]).str.strip()
    df = df[df["combined_text"] != ""].copy()

    df["label_id"] = df["label"].map(LABEL_MAP)
    df = df.dropna(subset=["label_id"]).copy()
    df["label_id"] = df["label_id"].astype(int)

    # First split: reserve the held-out test set (20%).
    development_df, _test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["label_id"],
    )

    # Second split: 25% of the remaining 80% becomes validation (20% overall).
    _train_df, validation_df = train_test_split(
        development_df,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=development_df["label_id"],
    )

    return validation_df.reset_index(drop=True)


def predict_texts(model, tokenizer, texts, device):
    all_probabilities = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[start:start + BATCH_SIZE]
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.inference_mode():
            logits = model(**inputs).logits
            probabilities = torch.softmax(logits, dim=1)

        all_probabilities.extend(probabilities.detach().cpu().numpy())

    return np.asarray(all_probabilities)


def predict_full_article_by_chunks(model, tokenizer, texts, device):
    article_probabilities = []
    chunk_size = MAX_LENGTH - tokenizer.num_special_tokens_to_add(pair=False)

    for article_number, text in enumerate(texts, start=1):
        # Tokenize without adding special tokens, then split into safe chunks.
        token_ids = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(text))
        chunks = [
            token_ids[i:i + chunk_size]
            for i in range(0, len(token_ids), chunk_size)
        ]
        if not chunks:
            chunks = [[]]

        chunk_probabilities = []

        for start in range(0, len(chunks), BATCH_SIZE):
            batch_chunks = chunks[start:start + BATCH_SIZE]
            features = []

            for chunk in batch_chunks:
                # DistilBERT format: [CLS] content tokens [SEP].
                ids = [tokenizer.cls_token_id] + chunk + [tokenizer.sep_token_id]
                mask = [1] * len(ids)
                padding_length = MAX_LENGTH - len(ids)

                if padding_length < 0:
                    raise ValueError("Chunk exceeds MAX_LENGTH")

                ids += [tokenizer.pad_token_id] * padding_length
                mask += [0] * padding_length
                features.append({
                    "input_ids": ids,
                    "attention_mask": mask,
                })

            input_ids = torch.tensor(
                [feature["input_ids"] for feature in features],
                dtype=torch.long,
                device=device,
            )
            attention_mask = torch.tensor(
                [feature["attention_mask"] for feature in features],
                dtype=torch.long,
                device=device,
            )

            with torch.inference_mode():
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).logits
                probabilities = torch.softmax(logits, dim=1)

            chunk_probabilities.extend(probabilities.detach().cpu().numpy())

        article_probabilities.append(
            np.mean(np.asarray(chunk_probabilities), axis=0)
        )

        if article_number % 10 == 0:
            print(
                f"Processed {article_number}/{len(texts)} validation "
                "articles for chunk-based evaluation..."
            )

    return np.asarray(article_probabilities)


def evaluate(name, probabilities, y_true):
    predictions = np.argmax(probabilities, axis=1)
    fake_probabilities = probabilities[:, LABEL_MAP["FAKE"]]

    metrics = {
        "Approach": name,
        "Accuracy": accuracy_score(y_true, predictions),
        "FAKE Precision": precision_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "FAKE Recall": recall_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "Macro F1": f1_score(
            y_true, predictions, average="macro", zero_division=0
        ),
    }

    try:
        metrics["ROC-AUC"] = roc_auc_score(y_true, fake_probabilities)
    except ValueError:
        metrics["ROC-AUC"] = float("nan")

    print(f"\n{'=' * 65}")
    print(name)
    print(f"{'=' * 65}")
    print("Accuracy:", f"{metrics['Accuracy']:.4f}")
    print("FAKE Precision:", f"{metrics['FAKE Precision']:.4f}")
    print("FAKE Recall:", f"{metrics['FAKE Recall']:.4f}")
    print("Macro F1:", f"{metrics['Macro F1']:.4f}")
    print("ROC-AUC:", f"{metrics['ROC-AUC']:.4f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=["REAL", "FAKE"],
            zero_division=0,
        )
    )
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_true, predictions, labels=[0, 1]))

    return metrics


def main():
    print("========== TRUTHGUARD VALIDATION CONTEXT EXPERIMENT ==========")
    device = choose_device()
    print("Device:", device)

    validation_df = load_validation_data()
    y_validation = validation_df["label_id"].to_numpy()
    titles = validation_df["title"].tolist()
    full_articles = validation_df["combined_text"].tolist()

    print("Validation articles:", len(validation_df))
    print("REAL articles:", int((y_validation == 0).sum()))
    print("FAKE articles:", int((y_validation == 1).sum()))
    print("Held-out test set: NOT evaluated")

    print("\nLoading existing tokenizer and trained model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()

    print("\n1/3 Evaluating title-only input...")
    title_probabilities = predict_texts(model, tokenizer, titles, device)

    print("\n2/3 Evaluating first 256 tokens...")
    first_256_probabilities = predict_texts(
        model, tokenizer, full_articles, device
    )

    print("\n3/3 Evaluating full articles using chunks...")
    chunk_probabilities = predict_full_article_by_chunks(
        model, tokenizer, full_articles, device
    )

    results = [
        evaluate("Title only", title_probabilities, y_validation),
        evaluate("First 256 tokens", first_256_probabilities, y_validation),
        evaluate(
            "Full article (chunk average)",
            chunk_probabilities,
            y_validation,
        ),
    ]

    results_df = pd.DataFrame(results)
    results_df.to_csv("validation_context_experiment_results.csv", index=False)

    print("\n========== VALIDATION COMPARISON ==========")
    print(results_df.round(4).to_string(index=False))
    print("\nSaved results to: validation_context_experiment_results.csv")
    print(
        "\nUse these validation results for model-selection decisions. "
        "The held-out test set has not been evaluated by this script."
    )


if __name__ == "__main__":
    main()
