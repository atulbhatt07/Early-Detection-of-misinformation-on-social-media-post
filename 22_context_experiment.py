"""
TruthGuard AI - Context Length Experiment
Compares:
1. Title-only DistilBERT predictions
2. First 256 tokens (current-style inference)
3. Chunk-based predictions over the full article

Uses the existing trained checkpoint and reproduces the original
stratified 80/20 train-test split (random_state=42).

Run from the project root:
    python 22_context_experiment.py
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


def load_data():
    df = pd.read_csv(DATASET_PATH)

    # Match the preprocessing used by the training script.
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)

    df["combined_text"] = (
        df["title"] + " " + df["text"]
    ).str.strip()

    df = df[df["combined_text"] != ""].copy()
    df["label_id"] = df["label"].map(LABEL_MAP)
    df = df.dropna(subset=["label_id"]).copy()
    df["label_id"] = df["label_id"].astype(int)

    # Same first stratified split as the training/comparison scripts.
    _, X_test, _, y_test = train_test_split(
        df["combined_text"],
        df["label_id"],
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["label_id"],
    )

    # Recover the matching title rows by using the same positional split.
    # Split the dataframe itself so titles and article text stay aligned.
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["label_id"],
    )

    # The second split in the training workflow is only train/validation;
    # it does not change the held-out test rows.
    return test_df.reset_index(drop=True)


def predict_texts(model, tokenizer, texts, device):
    """Predict a list of texts, truncating each to MAX_LENGTH."""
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
    """
    Split each full article into token chunks of at most 254 content tokens.
    DistilBERT adds [CLS] and [SEP], making each input at most 256 tokens.
    Average chunk probabilities to obtain one article-level probability.
    """
    article_probabilities = []

    for article_number, text in enumerate(texts, start=1):
        token_ids = tokenizer.convert_tokens_to_ids(
            tokenizer.tokenize(text)
        )

        # Reserve two positions for [CLS] and [SEP].
        chunk_size = MAX_LENGTH - tokenizer.num_special_tokens_to_add(
            pair=False
        )

        chunks = [
            token_ids[i:i + chunk_size]
            for i in range(0, len(token_ids), chunk_size)
        ]

        if not chunks:
            chunks = [[]]

        chunk_probabilities = []

        for start in range(0, len(chunks), BATCH_SIZE):
            batch_chunks = chunks[start:start + BATCH_SIZE]

            # Build special tokens and padding manually for
            # compatibility with different Transformers versions.
            features = []

            for chunk in batch_chunks:
                # DistilBERT input format: [CLS] tokens [SEP]
                ids = (
                    [tokenizer.cls_token_id]
                    + chunk
                    + [tokenizer.sep_token_id]
                )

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

            chunk_probabilities.extend(
                probabilities.detach().cpu().numpy()
            )

        # Equal-weight average of the chunk-level class probabilities.
        article_probabilities.append(
            np.mean(np.asarray(chunk_probabilities), axis=0)
        )

        if article_number % 10 == 0:
            print(
                f"Processed {article_number}/{len(texts)} articles "
                "for chunk-based evaluation..."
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
        metrics["ROC-AUC"] = roc_auc_score(
            y_true, fake_probabilities
        )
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
    print("========== TRUTHGUARD CONTEXT EXPERIMENT ==========")

    device = choose_device()
    print("Device:", device)

    test_df = load_data()
    y_test = test_df["label_id"].to_numpy()

    titles = test_df["title"].tolist()
    full_articles = test_df["combined_text"].tolist()

    print("Held-out test articles:", len(test_df))
    print("REAL articles:", int((y_test == 0).sum()))
    print("FAKE articles:", int((y_test == 1).sum()))

    print("\nLoading existing tokenizer and trained model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()

    print("\n1/3 Evaluating title-only input...")
    title_probabilities = predict_texts(
        model, tokenizer, titles, device
    )

    print("\n2/3 Evaluating first 256 tokens...")
    first_256_probabilities = predict_texts(
        model, tokenizer, full_articles, device
    )

    print("\n3/3 Evaluating full articles using chunks...")
    chunk_probabilities = predict_full_article_by_chunks(
        model, tokenizer, full_articles, device
    )

    results = []
    results.append(
        evaluate("Title only", title_probabilities, y_test)
    )
    results.append(
        evaluate("First 256 tokens", first_256_probabilities, y_test)
    )
    results.append(
        evaluate("Full article (chunk average)", chunk_probabilities, y_test)
    )

    results_df = pd.DataFrame(results)
    results_df.to_csv("context_experiment_results.csv", index=False)

    print("\n========== FINAL COMPARISON ==========")
    print(results_df.round(4).to_string(index=False))
    print("\nSaved results to: context_experiment_results.csv")
    print(
        "\nNote: This is an exploratory comparison on the held-out test set. "
        "Do not use these test results to tune or select a final model. "
        "Use validation data for model-selection decisions."
    )


if __name__ == "__main__":
    main()
