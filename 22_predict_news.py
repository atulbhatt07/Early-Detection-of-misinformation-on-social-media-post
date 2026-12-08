
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "distilbert_fake_news_model"
MAX_LENGTH = 256

# ==========================================
# SELECT DEVICE
# ==========================================

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

print("Loading DistilBERT model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(device)
model.eval()

print("Model loaded successfully!")


# ==========================================
# NEWS PREDICTION FUNCTION
# ==========================================

def predict_news(title, article_text):

    combined_text = (title + " " + article_text).strip()

    if not combined_text:
        raise ValueError("Please provide a title or article text.")

    # Convert text into model input
    inputs = tokenizer(
        combined_text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    # Move input tensors to selected device
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Generate prediction
    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    predicted_id = int(torch.argmax(probabilities).item())

    labels = {
        0: "REAL",
        1: "FAKE"
    }

    predicted_label = labels[predicted_id]

    return {
        "prediction": predicted_label,
        "real_score": float(probabilities[0].item()),
        "fake_score": float(probabilities[1].item())
    }


# ==========================================
# INTERACTIVE NEWS TESTING
# ==========================================

if __name__ == "__main__":

    print("\n========== NEWS PREDICTION SYSTEM ==========")

    # Get article title
    title = input("\nEnter article title: ").strip()

    # Get multiline article text
    print("\nPaste the complete article text.")
    print("Press Enter on an empty line when finished:\n")

    lines = []

    while True:
        try:
            line = input()

            if not line.strip():
                break

            lines.append(line)

        except EOFError:
            break

    article_text = "\n".join(lines)

    # Check input
    if not title and not article_text:
        print("\nError: Please enter a title or article text.")

    else:

        try:
            result = predict_news(title, article_text)

            print("\n========== PREDICTION RESULT ==========")

            print(
                "Model assessment:",
                result["prediction"]
            )

            print(
                "REAL score:",
                round(result["real_score"] * 100, 2),
                "%"
            )

            print(
                "FAKE score:",
                round(result["fake_score"] * 100, 2),
                "%"
            )

            print(
                "\nNote: This is an ML model prediction, "
                "not verified fact-checking."
            )

        except Exception as error:
            print("\nPrediction failed:", error)
