"""
TruthGuard AI - Validation Error Analysis

Identifies validation articles misclassified by:
1. Title-only input
2. First 256 tokens
3. Full-article chunk-average input

Reproduces the original training workflow's validation split.
Does NOT evaluate the held-out test set and does NOT modify the model.

Run from the project root:
    python 24_model_error_analysis.py
"""

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification


DATASET_PATH = "cleaned_buzzfeed.csv"
MODEL_PATH = "distilbert_fake_news_model"
MAX_LENGTH = 256
BATCH_SIZE = 8
RANDOM_STATE = 42
LABEL_MAP = {"REAL": 0, "FAKE": 1}
ID_TO_LABEL = {0: "REAL", 1: "FAKE"}


def choose_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_validation_data():
    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["combined_text"] = (df["title"] + " " + df["text"]).str.strip()
    df = df[df["combined_text"] != ""].copy()

    df["label_id"] = df["label"].map(LABEL_MAP)
    df = df.dropna(subset=["label_id"]).copy()
    df["label_id"] = df["label_id"].astype(int)

    development_df, _test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["label_id"],
    )
    _train_df, validation_df = train_test_split(
        development_df,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=development_df["label_id"],
    )
    return validation_df.reset_index(drop=True)


def predict_texts(model, tokenizer, texts, device):
    probabilities = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=1)
        probabilities.extend(probs.detach().cpu().numpy())
    return np.asarray(probabilities)


def predict_chunked(model, tokenizer, texts, device):
    all_article_probs = []
    chunk_size = MAX_LENGTH - tokenizer.num_special_tokens_to_add(pair=False)

    for article_idx, text in enumerate(texts, start=1):
        token_ids = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(text))
        chunks = [
            token_ids[i:i + chunk_size]
            for i in range(0, len(token_ids), chunk_size)
        ]
        if not chunks:
            chunks = [[]]

        chunk_probs = []
        for start in range(0, len(chunks), BATCH_SIZE):
            batch_chunks = chunks[start:start + BATCH_SIZE]
            input_rows, mask_rows = [], []

            for chunk in batch_chunks:
                ids = [tokenizer.cls_token_id] + chunk + [tokenizer.sep_token_id]
                mask = [1] * len(ids)
                pad_len = MAX_LENGTH - len(ids)
                if pad_len < 0:
                    raise ValueError("Chunk exceeds MAX_LENGTH")
                ids += [tokenizer.pad_token_id] * pad_len
                mask += [0] * pad_len
                input_rows.append(ids)
                mask_rows.append(mask)

            input_ids = torch.tensor(input_rows, dtype=torch.long, device=device)
            attention_mask = torch.tensor(mask_rows, dtype=torch.long, device=device)

            with torch.inference_mode():
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).logits
                probs = torch.softmax(logits, dim=1)

            chunk_probs.extend(probs.detach().cpu().numpy())

        all_article_probs.append(np.mean(np.asarray(chunk_probs), axis=0))

        if article_idx % 10 == 0:
            print(f"Processed {article_idx}/{len(texts)} articles for chunk analysis...")

    return np.asarray(all_article_probs)


def add_method_errors(rows, method, probabilities, validation_df):
    y_true = validation_df["label_id"].to_numpy()
    predictions = np.argmax(probabilities, axis=1)

    for idx, (actual, predicted) in enumerate(zip(y_true, predictions)):
        if actual != predicted:
            rows.append({
                "validation_row": idx + 1,
                "method": method,
                "title": validation_df.iloc[idx]["title"],
                "actual_label": ID_TO_LABEL[int(actual)],
                "predicted_label": ID_TO_LABEL[int(predicted)],
                "confidence_in_prediction_pct": round(
                    float(probabilities[idx, predicted] * 100), 2
                ),
                "real_probability_pct": round(
                    float(probabilities[idx, 0] * 100), 2
                ),
                "fake_probability_pct": round(
                    float(probabilities[idx, 1] * 100), 2
                ),
                "article_word_count": len(
                    validation_df.iloc[idx]["combined_text"].split()
                ),
                "article_text_preview": validation_df.iloc[idx]["combined_text"][:500],
            })


def main():
    print("========== TRUTHGUARD VALIDATION ERROR ANALYSIS ==========")
    device = choose_device()
    print("Device:", device)

    validation_df = load_validation_data()
    y = validation_df["label_id"].to_numpy()
    titles = validation_df["title"].tolist()
    articles = validation_df["combined_text"].tolist()

    print("Validation articles:", len(validation_df))
    print("REAL:", int((y == 0).sum()), "| FAKE:", int((y == 1).sum()))
    print("Held-out test set: NOT evaluated")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()

    print("\nPredicting title-only...")
    title_probs = predict_texts(model, tokenizer, titles, device)

    print("Predicting first 256 tokens...")
    first_probs = predict_texts(model, tokenizer, articles, device)

    print("Predicting full article in chunks...")
    chunk_probs = predict_chunked(model, tokenizer, articles, device)

    error_rows = []
    add_method_errors(error_rows, "Title only", title_probs, validation_df)
    add_method_errors(error_rows, "First 256 tokens", first_probs, validation_df)
    add_method_errors(error_rows, "Full article (chunk average)", chunk_probs, validation_df)

    columns = [
        "validation_row", "method", "title", "actual_label",
        "predicted_label", "confidence_in_prediction_pct",
        "real_probability_pct", "fake_probability_pct",
        "article_word_count", "article_text_preview",
    ]
    errors_df = pd.DataFrame(error_rows, columns=columns)
    errors_df.to_csv("validation_error_analysis.csv", index=False)

    print("\n========== ERROR COUNTS ==========")
    for method in [
        "Title only",
        "First 256 tokens",
        "Full article (chunk average)",
    ]:
        subset = errors_df[errors_df["method"] == method]
        real_to_fake = int(
            ((subset["actual_label"] == "REAL") &
             (subset["predicted_label"] == "FAKE")).sum()
        )
        fake_to_real = int(
            ((subset["actual_label"] == "FAKE") &
             (subset["predicted_label"] == "REAL")).sum()
        )
        print(
            f"{method}: {len(subset)} total errors | "
            f"REAL→FAKE: {real_to_fake} | FAKE→REAL: {fake_to_real}"
        )

    print("\n========== MISCLASSIFIED VALIDATION ARTICLES ==========")
    if errors_df.empty:
        print("No misclassified validation articles.")
    else:
        for method in [
            "Title only",
            "First 256 tokens",
            "Full article (chunk average)",
        ]:
            subset = errors_df[errors_df["method"] == method]
            print(f"\n--- {method} ({len(subset)} errors) ---")
            if subset.empty:
                print("No errors.")
                continue
            for _, row in subset.iterrows():
                print(
                    f"\nValidation row: {row['validation_row']}\n"
                    f"Title: {row['title']}\n"
                    f"Actual: {row['actual_label']} | "
                    f"Predicted: {row['predicted_label']} | "
                    f"Confidence: {row['confidence_in_prediction_pct']}%\n"
                    f"REAL probability: {row['real_probability_pct']}% | "
                    f"FAKE probability: {row['fake_probability_pct']}%\n"
                    f"Article words: {row['article_word_count']}\n"
                    f"Preview: {row['article_text_preview']}"
                )

    print("\nSaved detailed results to: validation_error_analysis.csv")
    print(
        "Interpret errors as examples to investigate, not proof of a "
        "specific dataset bias or model failure cause."
    )


if __name__ == "__main__":
    main()
