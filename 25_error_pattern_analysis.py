"""
TruthGuard AI - Advanced Validation Error Pattern Analysis

Recreates the same train/validation/test split used by the training script.
Evaluates ONLY the validation set with:
- Title only
- First 256 tokens
- Full article (chunk-average probabilities)

Outputs:
- validation_all_predictions.csv
- validation_error_patterns.csv
- validation_error_summary.txt

No model training or test-set evaluation is performed.
Run from the project root:
    python 25_error_pattern_analysis.py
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
HIGH_CONFIDENCE_THRESHOLD = 80.0


def get_device():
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

    development, _test = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["label_id"],
    )
    _train, validation = train_test_split(
        development,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=development["label_id"],
    )
    validation = validation.copy()
    validation["source_row"] = validation.index
    return validation.reset_index(drop=True)


def predict_regular(model, tokenizer, texts, device):
    outputs = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.inference_mode():
            probs = torch.softmax(model(**encoded).logits, dim=1)
        outputs.extend(probs.detach().cpu().numpy())
    return np.asarray(outputs)


def predict_full_article(model, tokenizer, texts, device):
    all_probs = []
    chunk_size = MAX_LENGTH - tokenizer.num_special_tokens_to_add(pair=False)

    for number, article in enumerate(texts, start=1):
        token_ids = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(article))
        chunks = [
            token_ids[i:i + chunk_size]
            for i in range(0, len(token_ids), chunk_size)
        ] or [[]]

        chunk_probs = []
        for start in range(0, len(chunks), BATCH_SIZE):
            batch_chunks = chunks[start:start + BATCH_SIZE]
            ids_batch, masks_batch = [], []

            for chunk in batch_chunks:
                ids = [tokenizer.cls_token_id] + chunk + [tokenizer.sep_token_id]
                mask = [1] * len(ids)
                padding = MAX_LENGTH - len(ids)
                ids += [tokenizer.pad_token_id] * padding
                mask += [0] * padding
                ids_batch.append(ids)
                masks_batch.append(mask)

            input_ids = torch.tensor(ids_batch, dtype=torch.long, device=device)
            attention_mask = torch.tensor(masks_batch, dtype=torch.long, device=device)

            with torch.inference_mode():
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).logits
                probs = torch.softmax(logits, dim=1)
            chunk_probs.extend(probs.detach().cpu().numpy())

        all_probs.append(np.mean(np.asarray(chunk_probs), axis=0))
        if number % 10 == 0:
            print(f"Chunked articles processed: {number}/{len(texts)}")

    return np.asarray(all_probs)


def add_method_columns(df, method_key, probabilities):
    predictions = np.argmax(probabilities, axis=1)
    df[f"{method_key}_predicted"] = [ID_TO_LABEL[int(x)] for x in predictions]
    df[f"{method_key}_real_pct"] = np.round(probabilities[:, 0] * 100, 2)
    df[f"{method_key}_fake_pct"] = np.round(probabilities[:, 1] * 100, 2)
    df[f"{method_key}_confidence_pct"] = np.round(
        np.max(probabilities, axis=1) * 100, 2
    )
    df[f"{method_key}_correct"] = predictions == df["actual_label_id"].to_numpy()


def main():
    print("========== TRUTHGUARD ADVANCED ERROR PATTERN ANALYSIS ==========")
    device = get_device()
    print("Device:", device)

    validation = load_validation_data()
    validation["actual_label_id"] = validation["label_id"].astype(int)
    validation["actual_label"] = validation["actual_label_id"].map(ID_TO_LABEL)
    validation["word_count"] = validation["combined_text"].str.split().str.len()

    print(
        f"Validation set: {len(validation)} articles | "
        f"REAL: {(validation['actual_label'] == 'REAL').sum()} | "
        f"FAKE: {(validation['actual_label'] == 'FAKE').sum()}"
    )
    print("Held-out test set will NOT be evaluated.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()

    titles = validation["title"].tolist()
    articles = validation["combined_text"].tolist()

    print("\nRunning title-only predictions...")
    title_probs = predict_regular(model, tokenizer, titles, device)

    print("Running first-256-token predictions...")
    first_probs = predict_regular(model, tokenizer, articles, device)

    print("Running full-article chunk-average predictions...")
    chunk_probs = predict_full_article(model, tokenizer, articles, device)

    results = validation[
        ["source_row", "title", "actual_label_id", "actual_label", "word_count"]
    ].copy()
    add_method_columns(results, "title", title_probs)
    add_method_columns(results, "first256", first_probs)
    add_method_columns(results, "chunk", chunk_probs)

    method_correct_cols = ["title_correct", "first256_correct", "chunk_correct"]
    results["number_of_methods_correct"] = results[method_correct_cols].sum(axis=1)
    results["number_of_methods_wrong"] = 3 - results["number_of_methods_correct"]

    def error_methods(row):
        methods = []
        for key, label in [
            ("title", "Title only"),
            ("first256", "First 256 tokens"),
            ("chunk", "Full article chunks"),
        ]:
            if not bool(row[f"{key}_correct"]):
                methods.append(label)
        return "; ".join(methods) if methods else "None"

    results["methods_misclassifying"] = results.apply(error_methods, axis=1)
    results["all_three_wrong"] = results["number_of_methods_wrong"] == 3
    results["all_three_correct"] = results["number_of_methods_correct"] == 3
    results["methods_disagree"] = results[
        ["title_predicted", "first256_predicted", "chunk_predicted"]
    ].nunique(axis=1) > 1

    confidence_cols = [
        "title_confidence_pct", "first256_confidence_pct", "chunk_confidence_pct"
    ]
    results["max_confidence_pct"] = results[confidence_cols].max(axis=1)
    results["any_wrong_high_confidence"] = (
        (~results[method_correct_cols]).to_numpy()
        & (results[confidence_cols].to_numpy() >= HIGH_CONFIDENCE_THRESHOLD)
    ).any(axis=1)

    # Include a short text preview for manual review without dumping full articles.
    results["article_preview"] = validation["combined_text"].str.slice(0, 350)

    all_predictions_path = "validation_all_predictions.csv"
    patterns_path = "validation_error_patterns.csv"
    results.to_csv(all_predictions_path, index=False)

    errors = results[results["number_of_methods_wrong"] > 0].copy()
    errors.to_csv(patterns_path, index=False)

    print("\n========== OVERLAP OF ERRORS ==========")
    print("Wrong in all 3 methods:", int(results["all_three_wrong"].sum()))
    print("Wrong in exactly 2 methods:", int((results["number_of_methods_wrong"] == 2).sum()))
    print("Wrong in exactly 1 method:", int((results["number_of_methods_wrong"] == 1).sum()))
    print("Correct in all 3 methods:", int(results["all_three_correct"].sum()))
    print("Prediction disagreement between methods:", int(results["methods_disagree"].sum()))

    print("\n========== HIGH-CONFIDENCE ERRORS ==========")
    high_errors = []
    for key, label in [
        ("title", "Title only"),
        ("first256", "First 256 tokens"),
        ("chunk", "Full article chunks"),
    ]:
        wrong = results[~results[f"{key}_correct"]]
        high = wrong[wrong[f"{key}_confidence_pct"] >= HIGH_CONFIDENCE_THRESHOLD]
        print(
            f"{label}: {len(high)} errors at or above "
            f"{HIGH_CONFIDENCE_THRESHOLD:.0f}% confidence"
        )
        for _, row in high.iterrows():
            high_errors.append({
                "method": label,
                "title": row["title"],
                "actual": row["actual_label"],
                "predicted": row[f"{key}_predicted"],
                "confidence_pct": row[f"{key}_confidence_pct"],
                "word_count": row["word_count"],
            })

    if high_errors:
        print("\nHigh-confidence error examples:")
        for item in high_errors:
            print(
                f"- [{item['method']}] {item['title']} | "
                f"{item['actual']}→{item['predicted']} | "
                f"{item['confidence_pct']}% | {item['word_count']} words"
            )
    else:
        print("No errors reached the high-confidence threshold.")

    print("\n========== ERROR RATE BY ARTICLE LENGTH ==========")
    bins = [0, 100, 300, 600, 1000, float("inf")]
    labels = ["1-100", "101-300", "301-600", "601-1000", "1000+"]
    results["length_group"] = pd.cut(
        results["word_count"], bins=bins, labels=labels, include_lowest=True
    )
    length_summary = results.groupby("length_group", observed=False).agg(
        articles=("title", "size"),
        title_errors=("title_correct", lambda x: int((~x).sum())),
        first256_errors=("first256_correct", lambda x: int((~x).sum())),
        chunk_errors=("chunk_correct", lambda x: int((~x).sum())),
    )
    print(length_summary.to_string())

    print("\n========== SHARED ERROR ARTICLES ==========")
    shared = results[results["all_three_wrong"]]
    if shared.empty:
        print("No article was misclassified by all three methods.")
    else:
        for _, row in shared.iterrows():
            print(
                f"- {row['title']}\n"
                f"  Actual: {row['actual_label']} | "
                f"Title: {row['title_predicted']} "
                f"({row['title_confidence_pct']}%) | "
                f"First256: {row['first256_predicted']} "
                f"({row['first256_confidence_pct']}%) | "
                f"Chunks: {row['chunk_predicted']} "
                f"({row['chunk_confidence_pct']}%)"
            )

    summary_lines = [
        "TRUTHGUARD AI - VALIDATION ERROR PATTERN SUMMARY",
        f"Validation articles: {len(results)}",
        f"Wrong in all 3 methods: {int(results['all_three_wrong'].sum())}",
        f"Wrong in exactly 2 methods: {int((results['number_of_methods_wrong'] == 2).sum())}",
        f"Wrong in exactly 1 method: {int((results['number_of_methods_wrong'] == 1).sum())}",
        f"Correct in all 3 methods: {int(results['all_three_correct'].sum())}",
        f"Prediction disagreement: {int(results['methods_disagree'].sum())}",
        f"Any high-confidence error (>= {HIGH_CONFIDENCE_THRESHOLD:.0f}%): "
        f"{int(results['any_wrong_high_confidence'].sum())}",
        "",
        "Length-group error counts:",
        length_summary.to_string(),
        "",
        "Note: Validation findings are exploratory and based on a small sample.",
        "Do not interpret confidence as calibrated probability or causal evidence.",
    ]
    with open("validation_error_summary.txt", "w", encoding="utf-8") as file:
        file.write("\n".join(summary_lines))

    print("\n========== FILES SAVED ==========")
    print(all_predictions_path)
    print(patterns_path)
    print("validation_error_summary.txt")
    print(
        "\nAnalysis complete. These are validation diagnostics only; "
        "the held-out test set remains untouched."
    )


if __name__ == "__main__":
    main()
