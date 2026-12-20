
import streamlit as st
import pandas as pd
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="TruthGuard AI | Fake News Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "cleaned_buzzfeed.csv"

MODEL_REPO = "Atulbhatt07/truthguard-distilbert"

MAX_LENGTH = 256

# =====================================================
# 2. DEVICE CONFIGURATION
# =====================================================

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")


# =====================================================
# 3. LOAD MODEL FROM HUGGING FACE
# =====================================================

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_REPO
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_REPO
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


# =====================================================
# 4. LOAD DATASET
# =====================================================

@st.cache_data
def load_dataset():

    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    return pd.DataFrame()


# =====================================================
# 5. PREDICTION FUNCTION
# =====================================================

def predict_news(headline, article_text):

    tokenizer, model = load_model()

    combined_text = headline.strip() + " " + article_text.strip()

    inputs = tokenizer(
        combined_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    real_score = probabilities[0].item() * 100
    fake_score = probabilities[1].item() * 100

    predicted_class = torch.argmax(probabilities).item()

    if predicted_class == 0:
        prediction = "REAL"
    else:
        prediction = "FAKE"

    return prediction, real_score, fake_score


# =====================================================
# 6. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.main {
    background-color: #0e1117;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #ffffff;
}

.subtitle {
    font-size: 17px;
    color: #aab2c0;
}

.metric-card {
    background-color: #1c2333;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    border: 1px solid #30394b;
}

.metric-value {
    font-size: 30px;
    font-weight: bold;
    color: #ffffff;
}

.metric-label {
    color: #aab2c0;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 7. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🛡️ TruthGuard AI")

st.sidebar.caption("AI-Powered Misinformation Detection")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Detect News",
        "Dataset Explorer",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.write("**Model:** DistilBERT")
st.sidebar.write("**Dataset:** BuzzFeed")
st.sidebar.write(f"**Device:** {DEVICE.type.upper()}")


# =====================================================
# 8. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">TruthGuard AI Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Early Detection of Misinformation '
        'Using Artificial Intelligence</div>',
        unsafe_allow_html=True
    )

    st.divider()

    df = load_dataset()

    if not df.empty:

        total_articles = len(df)

        label_column = next(
            (
                col for col in df.columns
                if col.lower() in ["label", "class", "target"]
            ),
            None
        )

        if label_column:
            labels = df[label_column].astype(str).str.upper()

            fake_count = labels.isin(
                ["FAKE", "1", "FALSE"]
            ).sum()

            real_count = labels.isin(
                ["REAL", "0", "TRUE"]
            ).sum()
        else:
            fake_count = 0
            real_count = 0

    else:
        total_articles = 0
        fake_count = 0
        real_count = 0

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Articles", total_articles)

    with col2:
        st.metric("Real Articles", real_count)

    with col3:
        st.metric("Fake Articles", fake_count)

    st.divider()

    st.subheader("Project Overview")

    st.write("""
    TruthGuard AI is an AI-based misinformation detection system
    designed to classify news articles as REAL or FAKE.

    It uses a fine-tuned DistilBERT transformer model to analyze
    the textual content of news articles and generate predictions.
    """)

    st.info(
        "Use the Detect News section to analyze a headline and article."
    )


# =====================================================
# 9. DETECT NEWS
# =====================================================

elif page == "Detect News":

    st.title("🔍 Fake News Detection")

    st.write(
        "Enter a news headline and article to analyze its authenticity."
    )

    headline = st.text_input(
        "News Headline",
        placeholder="Enter the news headline..."
    )

    article_text = st.text_area(
        "News Article",
        placeholder="Paste the complete news article here...",
        height=220
    )

    if st.button("Analyze News", type="primary", width="stretch"):

        if not headline.strip() or not article_text.strip():

            st.warning(
                "Please enter both the headline and article text."
            )

        else:

            with st.spinner(
                "Analyzing news using DistilBERT..."
            ):

                try:

                    prediction, real_score, fake_score = predict_news(
                        headline,
                        article_text
                    )

                    st.divider()

                    st.subheader("Prediction Result")

                    if prediction == "REAL":

                        st.success("Prediction: REAL NEWS")

                    else:

                        st.error("Prediction: FAKE NEWS")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric(
                            "Real Score",
                            f"{real_score:.2f}%"
                        )

                    with col2:
                        st.metric(
                            "Fake Score",
                            f"{fake_score:.2f}%"
                        )

                    results = pd.DataFrame({
                        "Category": ["REAL", "FAKE"],
                        "Score": [real_score, fake_score]
                    })

                    st.bar_chart(
                        results.set_index("Category"),
                        y="Score",
                        width="stretch"
                    )

                    st.caption(
                        "These scores represent the model's output, "
                        "not independent fact-checking or proof of truth."
                    )

                    if "history" not in st.session_state:
                        st.session_state.history = []

                    st.session_state.history.append({
                        "Headline": headline,
                        "Prediction": prediction,
                        "Real Score": round(real_score, 2),
                        "Fake Score": round(fake_score, 2),
                        "Date": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                    })

                except Exception as e:

                    st.error(
                        f"Prediction failed: {str(e)}"
                    )


# =====================================================
# 10. DATASET EXPLORER
# =====================================================

elif page == "Dataset Explorer":

    st.title("📊 Dataset Explorer")

    df = load_dataset()

    if df.empty:

        st.warning(
            "Dataset file cleaned_buzzfeed.csv was not found. "
            "Please add it to the project folder."
        )

    else:

        st.success("Dataset loaded successfully!")

        st.subheader("Dataset Information")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Total Rows", df.shape[0])

        with col2:
            st.metric("Total Columns", df.shape[1])

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(20),
            width="stretch"
        )

        st.subheader("Dataset Statistics")

        st.write(df.describe(include="all"))

        st.subheader("Missing Values")

        missing = df.isnull().sum()

        st.dataframe(
            missing.rename("Missing Values"),
            width="stretch"
        )

        st.subheader("Download Dataset")

        st.download_button(
            label="Download CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_buzzfeed.csv",
            mime="text/csv",
            width="stretch"
        )


# =====================================================
# 11. MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.title("📈 Model Performance")

    st.write(
        "Performance results from the project's recorded test evaluation."
    )

    st.warning(
        "These are the previously recorded evaluation results, "
        "not a live evaluation of the deployed model."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("DistilBERT Accuracy", "72.22%")

    with col2:
        st.metric("Macro F1 Score", "71.43%")

    with col3:
        st.metric("ROC-AUC", "0.8148")

    st.divider()

    st.subheader("Model Comparison")

    comparison = pd.DataFrame({
        "Model": ["DistilBERT", "Random Forest"],
        "Accuracy": [72.22, 69.44],
        "Macro F1": [71.43, 69.23],
        "ROC-AUC": [81.48, 77.01]
    })

    st.dataframe(
        comparison,
        hide_index=True,
        width="stretch"
    )

    st.subheader("Accuracy Comparison")

    chart_data = comparison.set_index("Model")[["Accuracy"]]

    st.bar_chart(
        chart_data,
        width="stretch"
    )

    st.subheader("Evaluation Details")

    st.write("""
    - Dataset: BuzzFeed Fake and Real News
    - DistilBERT test accuracy: 72.22%
    - DistilBERT macro F1: 71.43%
    - DistilBERT ROC-AUC: 0.8148
    - Random Forest test accuracy: 69.44%
    - Test set size: 36 articles
    """)


# =====================================================
# 12. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.title("ℹ️ About TruthGuard AI")

    st.subheader("Project Title")

    st.write(
        "Early Detection of Misinformation Using Machine Learning"
    )

    st.subheader("Objective")

    st.write("""
    The objective of TruthGuard AI is to develop an intelligent
    system that analyzes news text and identifies potentially
    misleading or fake news articles.
    """)

    st.subheader("Technologies Used")

    technologies = [
        "Python",
        "Streamlit",
        "PyTorch",
        "Hugging Face Transformers",
        "DistilBERT",
        "Pandas",
        "Matplotlib",
        "BuzzFeed Fake News Dataset"
    ]

    for technology in technologies:
        st.write(f"• {technology}")

    st.subheader("Model Information")

    st.write("Model: Fine-tuned DistilBERT")
    st.write(f"Hugging Face Repository: {MODEL_REPO}")
    st.write(f"Maximum Input Length: {MAX_LENGTH} tokens")

    st.subheader("Important Limitation")

    st.write("""
    This application performs text-based REAL/FAKE classification.
    It does not independently verify claims against trusted sources,
    and it does not establish when misinformation first appeared
    on social media.
    """)

    st.divider()

    st.caption(
        "TruthGuard AI | Academic Machine Learning Project"
    )
