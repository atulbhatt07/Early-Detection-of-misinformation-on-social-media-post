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

=====================================================

1. PAGE CONFIGURATION

=====================================================

st.set_page_config(
page_title="TruthGuard AI | Fake News Detection",
page_icon="🛡️",
layout="wide",
initial_sidebar_state="expanded"
)

BASE_DIR = Path(file).resolve().parent

DATA_PATH = BASE_DIR / "cleaned_buzzfeed.csv"

MODEL_REPO = "Atulbhatt07/truthguard-distilbert"

MAX_LENGTH = 256

=====================================================

2. DEVICE CONFIGURATION

=====================================================

if torch.backends.mps.is_available():
DEVICE = torch.device("mps")
elif torch.cuda.is_available():
DEVICE = torch.device("cuda")
else:
DEVICE = torch.device("cpu")

=====================================================

3. LOAD MODEL FROM HUGGING FACE

=====================================================

@st.cache_resource
def load_model():

Code
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_REPO
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_REPO
)

model.to(DEVICE)
model.eval()

return tokenizer, model
=====================================================

4. LOAD DATASET

=====================================================

@st.cache_data
def load_dataset():

Code
if DATA_PATH.exists():
    return pd.read_csv(DATA_PATH)

return pd.DataFrame()
=====================================================

5. PREDICTION FUNCTION

=====================================================

def predict_news(headline, article_text):

Code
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
=====================================================

6. CUSTOM CSS

=====================================================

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

=====================================================

7. SIDEBAR NAVIGATION

=====================================================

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

st.sidebar.write("Model: DistilBERT")
st.sidebar.write("Dataset: BuzzFeed")
st.sidebar.write(f"Device: {DEVICE.type.upper()}")

=====================================================

8. DASHBOARD

=====================================================

if page == "Dashboard":

Code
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
=====================================================

9. DETECT NEWS

=====================================================

elif page == "Detect News":

Code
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
=====================================================

10. DATASET EXPLORER

=====================================================

elif page == "Dataset Explorer":

Code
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
=====================================================

11. MODEL PERFORMANCE

=====================================================

elif page == "Model Performance":

Code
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
=====================================================

12. ABOUT PROJECT

=====================================================

elif page == "About Project":

Code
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
Gemini Helium
Ran for 55s

Worked for 54s
Here is the updated streamlit_app.py with interactive Plotly charts, dynamic sidebar filters, KPI cards, live word-frequency analysis, prediction gauge, and a cleaner dark dashboard layout.

Python
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="TruthGuard AI | Fake News Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "cleaned_buzzfeed.csv"
MODEL_REPO = "Atulbhatt07/truthguard-distilbert"
MAX_LENGTH = 256

# Color palette
COLORS = {
    "REAL": "#10b981",
    "FAKE": "#ef4444",
    "OTHER": "#64748b",
    "PRIMARY": "#3b82f6",
    "ACCENT": "#8b5cf6",
    "AMBER": "#f59e0b",
    "TEXT": "#e2e8f0",
    "MUTED": "#94a3b8",
    "GRID": "rgba(148, 163, 184, 0.14)",
    "CARD": "#111827",
}

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "all", "can", "will", "just",
    "more", "when", "one", "out", "about", "who", "get", "which", "would",
    "make", "like", "time", "their", "they", "them", "been", "said", "says",
    "also", "into", "over", "than", "then", "only", "new", "after", "could",
    "some", "other", "your", "his", "her", "she", "him", "our", "you", "its",
    "two", "first", "last", "many", "most", "even", "now", "because", "people",
    "going", "know", "very", "there", "where", "how", "while", "before",
    "being", "through", "during", "between", "does", "did", "don", "doesn",
    "didn", "won", "isn", "aren", "wasn", "weren", "here", "back", "still",
    "may", "might", "much", "should", "those", "these", "such", "each", "own",
    "same", "both", "way", "well", "down", "years", "year", "day", "days",
    "week", "told", "according", "report", "news", "article", "just",
}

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
# 3. CUSTOM CSS
# =====================================================

st.markdown(
    """
    <style>
    /* Global layout polish */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
    }

    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #1e293b;
    }

    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }

    /* Hero header */
    .hero-box {
        background: linear-gradient(135deg, #111827 0%, #172036 100%);
        border: 1px solid #1f2937;
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
    }

    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0;
        line-height: 1.2;
        letter-spacing: -0.02em;
    }

    .hero-subtitle {
        font-size: 0.98rem;
        color: #94a3b8;
        margin-top: 0.35rem;
        margin-bottom: 0.7rem;
    }

    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }

    .badge {
        display: inline-block;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: rgba(59, 130, 246, 0.14);
        color: #93c5fd;
        border: 1px solid rgba(59, 130, 246, 0.28);
    }

    .badge-green {
        background: rgba(16, 185, 129, 0.14);
        color: #6ee7b7;
        border-color: rgba(16, 185, 129, 0.3);
    }

    /* KPI cards */
    .kpi-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        height: 100%;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }

    .kpi-card:hover {
        border-color: #334155;
        transform: translateY(-1px);
    }

    .kpi-accent-blue   { border-top: 3px solid #3b82f6; }
    .kpi-accent-green  { border-top: 3px solid #10b981; }
    .kpi-accent-red    { border-top: 3px solid #ef4444; }
    .kpi-accent-purple { border-top: 3px solid #8b5cf6; }

    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 0.45rem;
    }

    .kpi-value {
        font-size: 1.9rem;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.15;
    }

    .kpi-sub {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 0.35rem;
    }

    /* Chart / content containers */
    .panel-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
    }

    .section-heading {
        font-size: 1.05rem;
        font-weight: 700;
        color: #f1f5f9;
        margin: 0 0 0.25rem 0;
    }

    .section-caption {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-bottom: 0.6rem;
    }

    .verdict-real {
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.4);
        color: #6ee7b7;
        padding: 0.9rem 1.1rem;
        border-radius: 12px;
        font-size: 1.15rem;
        font-weight: 700;
        text-align: center;
    }

    .verdict-fake {
        background: rgba(239, 68, 68, 0.14);
        border: 1px solid rgba(239, 68, 68, 0.4);
        color: #fca5a5;
        padding: 0.9rem 1.1rem;
        border-radius: 12px;
        font-size: 1.15rem;
        font-weight: 700;
        text-align: center;
    }

    .sidebar-brand {
        font-size: 1.35rem;
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 0.1rem;
    }

    .sidebar-sub {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================
# 4. HELPERS & DATA LOADING
# =====================================================

def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {col.lower().strip(): col for col in df.columns}
    for name in candidates:
        if name in lower_map:
            return lower_map[name]
    return None


def standardize_label(value) -> str:
    s = str(value).strip().upper()
    if s in {"REAL", "0", "TRUE", "RELIABLE"}:
        return "REAL"
    if s in {"FAKE", "1", "FALSE", "UNRELIABLE"}:
        return "FAKE"
    return "OTHER"


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_REPO)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


@st.cache_data
def load_dataset() -> tuple[pd.DataFrame, dict]:
    if not DATA_PATH.exists():
        return pd.DataFrame(), {}

    raw_df = pd.read_csv(DATA_PATH)
    df = raw_df.copy()

    label_col = find_column(df, ["label", "class", "target", "type", "category", "verdict"])
    title_col = find_column(df, ["title", "headline", "subject"])
    text_col = find_column(df, ["text", "article", "content", "body", "news", "clean_text"])
    source_col = find_column(df, ["source", "author", "publisher", "site", "domain"])
    date_col = find_column(df, ["date", "published", "timestamp", "created_at"])

    if label_col:
        df["_label"] = df[label_col].apply(standardize_label)
    else:
        df["_label"] = "OTHER"

    df["_title"] = df[title_col].fillna("").astype(str) if title_col else ""
    df["_text"] = df[text_col].fillna("").astype(str) if text_col else ""
    df["_combined"] = (df["_title"].str.strip() + " " + df["_text"].str.strip()).str.strip()

    df["_title_words"] = df["_title"].apply(lambda s: len(s.split()))
    df["_word_count"] = df["_text"].apply(lambda s: len(s.split()))
    if (df["_word_count"] == 0).all() and not (df["_combined"] == "").all():
        df["_word_count"] = df["_combined"].apply(lambda s: len(s.split()))

    df["_char_count"] = df["_combined"].str.len()

    valid_dates = False
    if date_col:
        parsed = pd.to_datetime(df[date_col], errors="coerce")
        if parsed.notna().sum() >= 2:
            df["_date"] = parsed
            valid_dates = True

    meta = {
        "raw_columns": list(raw_df.columns),
        "label_col": label_col,
        "title_col": title_col,
        "text_col": text_col,
        "source_col": source_col,
        "date_col": date_col if valid_dates else None,
    }
    return df, meta


def get_word_frequencies(text_series: pd.Series, top_n: int = 12) -> pd.DataFrame:
    tokens = []
    for doc in text_series.dropna().astype(str):
        words = re.findall(r"\b[a-zA-Z]{3,}\b", doc.lower())
        tokens.extend(w for w in words if w not in STOPWORDS)
    if not tokens:
        return pd.DataFrame(columns=["Word", "Count"])
    most_common = Counter(tokens).most_common(top_n)
    return pd.DataFrame(most_common, columns=["Word", "Count"]).iloc[::-1]


def style_plotly(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["TEXT"], size=12),
        margin=dict(l=18, r=18, t=36, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title=None,
            font=dict(size=11),
        ),
        hoverlabel=dict(
            bgcolor="#0f172a",
            bordercolor="#334155",
            font=dict(color="#f8fafc", size=12),
        ),
    )
    fig.update_xaxes(gridcolor=COLORS["GRID"], zerolinecolor=COLORS["GRID"])
    fig.update_yaxes(gridcolor=COLORS["GRID"], zerolinecolor=COLORS["GRID"])
    return fig


def render_kpi_card(label: str, value: str, sub: str, accent: str = "blue"):
    st.markdown(
        f"""
        <div class="kpi-card kpi-accent-{accent}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, badges: list[tuple[str, bool]] | None = None):
    badge_html = ""
    if badges:
        items = [
            f'<span class="badge {"badge-green" if is_green else ""}">{text}</span>'
            for text, is_green in badges
        ]
        badge_html = f'<div class="badge-row">{"".join(items)}</div>'

    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# =====================================================
# 5. PREDICTION FUNCTION
# =====================================================

def predict_news(headline: str, article_text: str) -> tuple[str, float, float]:
    tokenizer, model = load_model()
    combined_text = f"{headline.strip()} {article_text.strip()}".strip()

    inputs = tokenizer(
        combined_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
    )
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    real_score = probabilities[0].item() * 100
    fake_score = probabilities[1].item() * 100
    predicted_class = torch.argmax(probabilities).item()
    prediction = "REAL" if predicted_class == 0 else "FAKE"
    return prediction, real_score, fake_score


# =====================================================
# 6. LOAD DATA & SIDEBAR (NAV + FILTERS)
# =====================================================

df_full, data_meta = load_dataset()

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.markdown('<div class="sidebar-brand">🛡️ TruthGuard AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">Misinformation Detection Studio</div>', unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Detect News",
            "Dataset Explorer",
            "Model Performance",
            "About Project",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    # Dynamic filters for data-driven pages
    df_filtered = df_full.copy()
    active_filters = 0

    if not df_full.empty and page in {"Dashboard", "Dataset Explorer"}:
        st.markdown("### 🎛️ Filters")

        # Class filter
        available_labels = sorted(df_full["_label"].unique().tolist())
        selected_labels = st.multiselect(
            "Article Label",
            options=available_labels,
            default=available_labels,
            help="Filter dashboard metrics and charts by article class.",
        )
        if selected_labels:
            df_filtered = df_filtered[df_filtered["_label"].isin(selected_labels)]
            if len(selected_labels) < len(available_labels):
                active_filters += 1
        else:
            df_filtered = df_filtered.iloc[0:0]
            active_filters += 1

        # Keyword filter
        keyword = st.text_input(
            "Search Keyword",
            placeholder="e.g. election, climate...",
            help="Matches text inside headline or article body.",
        ).strip()
        if keyword:
            mask = df_filtered["_combined"].str.contains(keyword, case=False, na=False, regex=False)
            df_filtered = df_filtered[mask]
            active_filters += 1

        # Word count slider (guarded against min == max)
        min_wc = int(df_full["_word_count"].min())
        max_wc = int(df_full["_word_count"].max())
        if max_wc > min_wc:
            wc_range = st.slider(
                "Word Count Range",
                min_value=min_wc,
                max_value=max_wc,
                value=(min_wc, max_wc),
            )
            df_filtered = df_filtered[
                (df_filtered["_word_count"] >= wc_range[0])
                & (df_filtered["_word_count"] <= wc_range[1])
            ]
            if wc_range != (min_wc, max_wc):
                active_filters += 1

        # Optional Source filter (auto-enabled if column exists)
        source_col = data_meta.get("source_col")
        if source_col:
            sources = sorted(df_full[source_col].dropna().astype(str).unique().tolist())
            if 1 < len(sources) <= 50:
                selected_sources = st.multiselect(
                    "Source / Publisher",
                    options=sources,
                    default=[],
                    placeholder="All sources",
                )
                if selected_sources:
                    df_filtered = df_filtered[df_filtered[source_col].astype(str).isin(selected_sources)]
                    active_filters += 1

        # Optional Date range filter (auto-enabled if valid date column exists)
        date_col = data_meta.get("date_col")
        if date_col and "_date" in df_full.columns:
            min_date = df_full["_date"].min().date()
            max_date = df_full["_date"].max().date()
            if max_date > min_date:
                picked = st.date_input(
                    "Date Range",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date,
                )
                if isinstance(picked, tuple) and len(picked) == 2:
                    start_d, end_d = picked
                    df_filtered = df_filtered[
                        (df_filtered["_date"].dt.date >= start_d)
                        & (df_filtered["_date"].dt.date <= end_d)
                    ]
                    if (start_d, end_d) != (min_date, max_date):
                        active_filters += 1

        st.caption(
            f"Showing **{len(df_filtered):,}** of **{len(df_full):,}** articles"
            + (f" · {active_filters} active filter(s)" if active_filters else "")
        )
        st.divider()

    st.caption(f"**Model:** DistilBERT")
    st.caption(f"**Dataset:** BuzzFeed")
    st.caption(f"**Device:** `{DEVICE.type.upper()}`")
    st.caption(f"**Session Checks:** {len(st.session_state.history)}")


# =====================================================
# 7. DASHBOARD PAGE
# =====================================================

if page == "Dashboard":
    render_hero(
        "TruthGuard AI Dashboard",
        "Interactive analytics for misinformation exploration and DistilBERT-powered article classification.",
        badges=[
            ("Model: DistilBERT", False),
            ("Dataset: BuzzFeed", False),
            (f"Device: {DEVICE.type.upper()}", True),
        ],
    )

    if df_full.empty:
        st.warning(
            "Dataset file `cleaned_buzzfeed.csv` was not found in the project folder. "
            "Add it to unlock live charts and filters, or go to **Detect News** to analyze an article."
        )
    else:
        total_all = len(df_full)
        total_filtered = len(df_filtered)
        real_count = int((df_filtered["_label"] == "REAL").sum())
        fake_count = int((df_filtered["_label"] == "FAKE").sum())
        avg_words = int(df_filtered["_word_count"].mean()) if total_filtered > 0 else 0

        real_pct = (real_count / total_filtered * 100) if total_filtered else 0.0
        fake_pct = (fake_count / total_filtered * 100) if total_filtered else 0.0
        shown_pct = (total_filtered / total_all * 100) if total_all else 0.0

        # KPI row
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Filtered Articles",
                f"{total_filtered:,}",
                f"{shown_pct:.1f}% of {total_all:,} total",
                accent="blue",
            )
        with k2:
            render_kpi_card(
                "Real Articles",
                f"{real_count:,}",
                f"{real_pct:.1f}% of current view",
                accent="green",
            )
        with k3:
            render_kpi_card(
                "Fake Articles",
                f"{fake_count:,}",
                f"{fake_pct:.1f}% of current view",
                accent="red",
            )
        with k4:
            render_kpi_card(
                "Avg. Article Length",
                f"{avg_words:,} words",
                f"{len(st.session_state.history)} live checks this session",
                accent="purple",
            )

        st.write("")

        if df_filtered.empty:
            st.info("No articles match your current sidebar filters. Try broadening the filters.")
        else:
            # Row 1: Class distribution donut + Word count histogram
            c1, c2 = st.columns([1, 1.35])

            with c1:
                st.markdown('<div class="section-heading">Label Distribution</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-caption">Proportion of REAL vs. FAKE articles in the filtered view</div>', unsafe_allow_html=True)

                dist_df = (
                    df_filtered["_label"]
                    .value_counts()
                    .rename_axis("Label")
                    .reset_index(name="Count")
                )
                fig_donut = px.pie(
                    dist_df,
                    names="Label",
                    values="Count",
                    hole=0.6,
                    color="Label",
                    color_discrete_map=COLORS,
                )
                fig_donut.update_traces(
                    textposition="outside",
                    textinfo="percent+label",
                    hovertemplate="<b>%{label}</b><br>Articles: %{value:,}<br>Share: %{percent}<extra></extra>",
                    marker=dict(line=dict(color="#0b0f19", width=3)),
                )
                fig_donut.add_annotation(
                    text=f"<b>{total_filtered:,}</b><br><span style='font-size:11px;color:#94a3b8'>Articles</span>",
                    showarrow=False,
                    font=dict(size=20, color="#f8fafc"),
                )
                style_plotly(fig_donut, height=340)
                fig_donut.update_layout(showlegend=False, margin=dict(l=16, r=16, t=24, b=16))
                st.plotly_chart(fig_donut, width="stretch", config={"displayModeBar": False})

            with c2:
                st.markdown('<div class="section-heading">Article Length Distribution</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-caption">Word count spread comparing REAL and FAKE articles</div>', unsafe_allow_html=True)

                fig_hist = px.histogram(
                    df_filtered,
                    x="_word_count",
                    color="_label",
                    nbins=28,
                    barmode="overlay",
                    opacity=0.72,
                    color_discrete_map=COLORS,
                    labels={"_word_count": "Word Count", "_label": "Label"},
                )
                fig_hist.update_traces(
                    hovertemplate="Words: %{x}<br>Articles: %{y}<extra></extra>"
                )
                style_plotly(fig_hist, height=340)
                fig_hist.update_layout(yaxis_title="Article Count")
                st.plotly_chart(fig_hist, width="stretch", config={"displayModeBar": False})

            st.write("")

            # Row 2: Top keywords + (Source breakdown OR Timeline OR Scatter)
            c3, c4 = st.columns([1.15, 1.15])

            with c3:
                kw_head, kw_ctrl = st.columns([1.4, 1])
                with kw_head:
                    st.markdown('<div class="section-heading">Top Frequent Terms</div>', unsafe_allow_html=True)
                    st.markdown('<div class="section-caption">Most common keywords (stopwords removed)</div>', unsafe_allow_html=True)
                with kw_ctrl:
                    kw_scope = st.segmented_control(
                        "Scope",
                        options=["ALL", "REAL", "FAKE"],
                        default="ALL",
                        label_visibility="collapsed",
                    )

                if kw_scope in {"REAL", "FAKE"}:
                    kw_series = df_filtered[df_filtered["_label"] == kw_scope]["_combined"]
                    bar_color = COLORS[kw_scope]
                else:
                    kw_series = df_filtered["_combined"]
                    bar_color = COLORS["PRIMARY"]

                freq_df = get_word_frequencies(kw_series, top_n=12)
                if freq_df.empty:
                    st.info("Not enough text in this subset to extract keywords.")
                else:
                    fig_kw = px.bar(
                        freq_df,
                        x="Count",
                        y="Word",
                        orientation="h",
                        color_discrete_sequence=[bar_color],
                    )
                    fig_kw.update_traces(
                        hovertemplate="<b>%{y}</b><br>Occurrences: %{x:,}<extra></extra>",
                        marker=dict(cornerradius=5),
                    )
                    style_plotly(fig_kw, height=360)
                    fig_kw.update_layout(showlegend=False, xaxis_title="Frequency", yaxis_title=None)
                    st.plotly_chart(fig_kw, width="stretch", config={"displayModeBar": False})

            with c4:
                source_col = data_meta.get("source_col")
                date_col = data_meta.get("date_col")

                if source_col and df_filtered[source_col].nunique() > 1:
                    st.markdown('<div class="section-heading">Top Sources Breakdown</div>', unsafe_allow_html=True)
                    st.markdown('<div class="section-caption">REAL vs. FAKE volume across top publishers</div>', unsafe_allow_html=True)

                    top_sources = df_filtered[source_col].astype(str).value_counts().head(10).index
                    src_df = (
                        df_filtered[df_filtered[source_col].astype(str).isin(top_sources)]
                        .groupby([source_col, "_label"])
                        .size()
                        .reset_index(name="Count")
                    )
                    fig_src = px.bar(
                        src_df,
                        x=source_col,
                        y="Count",
                        color="_label",
                        barmode="stack",
                        color_discrete_map=COLORS,
                        labels={"_label": "Label"},
                    )
                    style_plotly(fig_src, height=360)
                    fig_src.update_layout(xaxis_title=None, yaxis_title="Articles")
                    st.plotly_chart(fig_src, width="stretch", config={"displayModeBar": False})

                elif date_col and "_date" in df_filtered.columns:
                    st.markdown('<div class="section-heading">Articles Over Time</div>', unsafe_allow_html=True)
                    st.markdown('<div class="section-caption">Daily volume trend by classification label</div>', unsafe_allow_html=True)

                    trend_df = (
                        df_filtered.assign(_day=df_filtered["_date"].dt.date)
                        .groupby(["_day", "_label"])
                        .size()
                        .reset_index(name="Count")
                    )
                    fig_trend = px.area(
                        trend_df,
                        x="_day",
                        y="Count",
                        color="_label",
                        color_discrete_map=COLORS,
                        labels={"_day": "Date", "_label": "Label"},
                    )
                    style_plotly(fig_trend, height=360)
                    fig_trend.update_layout(xaxis_title=None, yaxis_title="Articles")
                    st.plotly_chart(fig_trend, width="stretch", config={"displayModeBar": False})

                else:
                    st.markdown('<div class="section-heading">Headline vs. Article Length</div>', unsafe_allow_html=True)
                    st.markdown('<div class="section-caption">Hover any point to inspect the article headline</div>', unsafe_allow_html=True)

                    scatter_df = df_filtered.copy()
                    scatter_df["_hover_title"] = scatter_df["_title"].str.slice(0, 75)
                    fig_scatter = px.scatter(
                        scatter_df,
                        x="_title_words",
                        y="_word_count",
                        color="_label",
                        color_discrete_map=COLORS,
                        opacity=0.8,
                        hover_name="_hover_title",
                        labels={
                            "_title_words": "Headline Word Count",
                            "_word_count": "Article Word Count",
                            "_label": "Label",
                        },
                    )
                    fig_scatter.update_traces(marker=dict(size=9, line=dict(width=1, color="#0b0f19")))
                    style_plotly(fig_scatter, height=360)
                    st.plotly_chart(fig_scatter, width="stretch", config={"displayModeBar": False})

            st.write("")

            # Row 3: Tabbed quick views
            tab_preview, tab_history, tab_overview = st.tabs(
                ["📄 Filtered Articles", "🕒 Session Predictions", "ℹ️ Project Overview"]
            )

            with tab_preview:
                display_cols = [c for c in data_meta.get("raw_columns", []) if c in df_filtered.columns]
                st.dataframe(
                    df_filtered[display_cols].head(25),
                    width="stretch",
                    hide_index=True,
                )

            with tab_history:
                if st.session_state.history:
                    hist_df = pd.DataFrame(st.session_state.history)
                    st.dataframe(hist_df.iloc[::-1], width="stretch", hide_index=True)
                else:
                    st.info("No articles analyzed in this session yet. Open **Detect News** to run DistilBERT.")

            with tab_overview:
                st.write(
                    """
                    **TruthGuard AI** is a misinformation detection system designed to classify news articles
                    as **REAL** or **FAKE** using a fine-tuned **DistilBERT** transformer model.
                    Use the sidebar filters to explore the BuzzFeed dataset interactively, or navigate to
                    **Detect News** to score any custom headline and article in real time.
                    """
                )


# =====================================================
# 8. DETECT NEWS PAGE
# =====================================================

elif page == "Detect News":
    render_hero(
        "🔍 Fake News Detection",
        "Analyze a headline and article body using the fine-tuned DistilBERT classifier.",
        badges=[
            (f"Max Tokens: {MAX_LENGTH}", False),
            (f"Device: {DEVICE.type.upper()}", True),
        ],
    )

    col_in, col_out = st.columns([1.25, 1])

    with col_in:
        headline = st.text_input(
            "News Headline",
            placeholder="Enter the news headline...",
        )
        article_text = st.text_area(
            "News Article",
            placeholder="Paste the complete news article text here...",
            height=260,
        )

        combined_words = len(f"{headline} {article_text}".split())
        if combined_words > 0:
            approx_note = f"Input length: **{combined_words} words**"
            if combined_words > 200:
                approx_note += " · Longer texts will be truncated to 256 tokens."
            st.caption(approx_note)

        analyze_clicked = st.button("Analyze News", type="primary", width="stretch")

    with col_out:
        if analyze_clicked:
            if not headline.strip() or not article_text.strip():
                st.warning("Please enter both the headline and article text.")
            else:
                with st.spinner("Analyzing news using DistilBERT..."):
                    try:
                        prediction, real_score, fake_score = predict_news(headline, article_text)

                        verdict_class = "verdict-real" if prediction == "REAL" else "verdict-fake"
                        verdict_icon = "✅" if prediction == "REAL" else "🚨"
                        st.markdown(
                            f'<div class="{verdict_class}">{verdict_icon} Prediction: {prediction} NEWS</div>',
                            unsafe_allow_html=True,
                        )

                        # Plotly gauge for fake probability
                        fig_gauge = go.Figure(
                            go.Indicator(
                                mode="gauge+number",
                                value=fake_score,
                                number={"suffix": "%", "font": {"size": 34, "color": "#f8fafc"}},
                                title={"text": "Model Fake Probability", "font": {"size": 14, "color": "#94a3b8"}},
                                gauge={
                                    "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                                    "bar": {"color": COLORS["FAKE"] if prediction == "FAKE" else COLORS["REAL"]},
                                    "bgcolor": "#1e293b",
                                    "borderwidth": 0,
                                    "steps": [
                                        {"range": [0, 35], "color": "rgba(16, 185, 129, 0.2)"},
                                        {"range": [35, 65], "color": "rgba(245, 158, 11, 0.2)"},
                                        {"range": [65, 100], "color": "rgba(239, 68, 68, 0.2)"},
                                    ],
                                },
                            )
                        )
                        style_plotly(fig_gauge, height=230)
                        fig_gauge.update_layout(margin=dict(l=24, r=24, t=42, b=10))
                        st.plotly_chart(fig_gauge, width="stretch", config={"displayModeBar": False})

                        m1, m2 = st.columns(2)
                        with m1:
                            st.metric("Real Score", f"{real_score:.2f}%")
                        with m2:
                            st.metric("Fake Score", f"{fake_score:.2f}%")

                        st.caption(
                            "These scores represent the model's probability output, "
                            "not independent fact-checking or proof of truth."
                        )

                        st.session_state.history.append(
                            {
                                "Headline": headline.strip(),
                                "Prediction": prediction,
                                "Real Score (%)": round(real_score, 2),
                                "Fake Score (%)": round(fake_score, 2),
                                "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            }
                        )
                    except Exception as e:
                        st.error(f"Prediction failed: {e}")
        else:
            st.markdown(
                """
                <div class="panel-card" style="text-align:center; padding: 3rem 1.5rem;">
                    <div style="font-size:2.4rem; margin-bottom:0.5rem;">🛡️</div>
                    <div class="section-heading">Ready to Analyze</div>
                    <div class="section-caption">
                        Enter a headline and article on the left, then click <b>Analyze News</b>
                        to view the model verdict and confidence gauge.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.session_state.history:
        st.divider()
        h_left, h_right = st.columns([3, 1])
        with h_left:
            st.subheader("Recent Predictions")
        with h_right:
            if st.button("Clear History", width="stretch"):
                st.session_state.history = []
                st.rerun()

        hist_df = pd.DataFrame(st.session_state.history).iloc[::-1]
        st.dataframe(hist_df, width="stretch", hide_index=True)


# =====================================================
# 9. DATASET EXPLORER PAGE
# =====================================================

elif page == "Dataset Explorer":
    render_hero(
        "📊 Dataset Explorer",
        "Inspect, filter, audit missing values, and export the BuzzFeed dataset.",
        badges=[(f"File: {DATA_PATH.name}", False)],
    )

    if df_full.empty:
        st.warning(
            "Dataset file `cleaned_buzzfeed.csv` was not found. "
            "Please add it to the project folder."
        )
    else:
        display_cols = [c for c in data_meta.get("raw_columns", []) if c in df_filtered.columns]
        missing_total = int(df_filtered[display_cols].isnull().sum().sum()) if display_cols else 0
        dup_count = int(df_filtered[display_cols].duplicated().sum()) if display_cols else 0

        e1, e2, e3, e4 = st.columns(4)
        with e1:
            render_kpi_card("Filtered Rows", f"{len(df_filtered):,}", f"of {len(df_full):,} total", "blue")
        with e2:
            render_kpi_card("Columns", f"{len(display_cols)}", "original CSV schema", "purple")
        with e3:
            render_kpi_card("Missing Cells", f"{missing_total:,}", "across filtered view", "green" if missing_total == 0 else "red")
        with e4:
            render_kpi_card("Duplicate Rows", f"{dup_count:,}", "exact row matches", "green" if dup_count == 0 else "red")

        st.write("")

        tab_data, tab_stats, tab_missing, tab_export = st.tabs(
            ["Preview", "Summary Statistics", "Missing Values", "Download"]
        )

        with tab_data:
            st.dataframe(df_filtered[display_cols], width="stretch", hide_index=True)

        with tab_stats:
            if not df_filtered.empty:
                st.dataframe(df_filtered[display_cols].describe(include="all").astype(str), width="stretch")
            else:
                st.info("No rows match the current filters.")

        with tab_missing:
            missing_df = (
                df_filtered[display_cols]
                .isnull()
                .sum()
                .rename("Missing Values")
                .reset_index()
                .rename(columns={"index": "Column"})
            )
            if missing_df["Missing Values"].sum() > 0:
                fig_miss = px.bar(
                    missing_df,
                    x="Column",
                    y="Missing Values",
                    color_discrete_sequence=[COLORS["AMBER"]],
                )
                style_plotly(fig_miss, height=300)
                st.plotly_chart(fig_miss, width="stretch", config={"displayModeBar": False})
            else:
                st.success("No missing values detected in the filtered dataset.")
            st.dataframe(missing_df, width="stretch", hide_index=True)

        with tab_export:
            ex1, ex2 = st.columns(2)
            with ex1:
                st.download_button(
                    label=f"Download Filtered CSV ({len(df_filtered):,} rows)",
                    data=df_filtered[display_cols].to_csv(index=False).encode("utf-8"),
                    file_name="filtered_buzzfeed.csv",
                    mime="text/csv",
                    type="primary",
                    width="stretch",
                )
            with ex2:
                st.download_button(
                    label=f"Download Full CSV ({len(df_full):,} rows)",
                    data=df_full[display_cols].to_csv(index=False).encode("utf-8"),
                    file_name="cleaned_buzzfeed.csv",
                    mime="text/csv",
                    width="stretch",
                )


# =====================================================
# 10. MODEL PERFORMANCE PAGE
# =====================================================

elif page == "Model Performance":
    render_hero(
        "📈 Model Performance",
        "Comparison of recorded test evaluation metrics for DistilBERT vs. Random Forest.",
        badges=[("Test Set: 36 Articles", False), ("Recorded Evaluation", True)],
    )

    st.warning(
        "These are the previously recorded evaluation results, "
        "not a live evaluation of the deployed model."
    )

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        render_kpi_card("DistilBERT Accuracy", "72.22%", "+2.78 pts vs Random Forest", "blue")
    with p2:
        render_kpi_card("Macro F1 Score", "71.43%", "+2.20 pts vs Random Forest", "green")
    with p3:
        render_kpi_card("ROC-AUC", "0.8148", "+0.0447 vs Random Forest", "purple")
    with p4:
        render_kpi_card("Test Set Size", "36", "BuzzFeed held-out split", "red")

    st.write("")

    comparison = pd.DataFrame(
        {
            "Model": ["DistilBERT", "Random Forest"],
            "Accuracy": [72.22, 69.44],
            "Macro F1": [71.43, 69.23],
            "ROC-AUC": [81.48, 77.01],
        }
    )

    pc1, pc2 = st.columns([1.25, 1])

    with pc1:
        st.markdown('<div class="section-heading">Metric Comparison</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Percentage scores across all recorded evaluation metrics</div>', unsafe_allow_html=True)

        melted = comparison.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig_comp = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text_auto=".2f",
            color_discrete_map={"DistilBERT": COLORS["PRIMARY"], "Random Forest": "#64748b"},
        )
        fig_comp.update_traces(textposition="outside", marker=dict(cornerradius=6))
        style_plotly(fig_comp, height=360)
        fig_comp.update_layout(yaxis=dict(range=[0, 100], title="Score (%)"), xaxis_title=None)
        st.plotly_chart(fig_comp, width="stretch", config={"displayModeBar": False})

    with pc2:
        st.markdown('<div class="section-heading">Profile Radar</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Visual shape of model strengths</div>', unsafe_allow_html=True)

        categories = ["Accuracy", "Macro F1", "ROC-AUC"]
        fig_radar = go.Figure()
        for _, row in comparison.iterrows():
            vals = [row["Accuracy"], row["Macro F1"], row["ROC-AUC"]]
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=categories + [categories[0]],
                    fill="toself",
                    name=row["Model"],
                    line=dict(
                        color=COLORS["PRIMARY"] if row["Model"] == "DistilBERT" else "#94a3b8",
                        width=2,
                    ),
                )
            )
        style_plotly(fig_radar, height=360)
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[50, 90], gridcolor=COLORS["GRID"]),
                angularaxis=dict(gridcolor=COLORS["GRID"]),
            )
        )
        st.plotly_chart(fig_radar, width="stretch", config={"displayModeBar": False})

    st.subheader("Comparison Table")
    diff_table = comparison.copy()
    diff_table["Accuracy"] = diff_table["Accuracy"].map(lambda v: f"{v:.2f}%")
    diff_table["Macro F1"] = diff_table["Macro F1"].map(lambda v: f"{v:.2f}%")
    diff_table["ROC-AUC"] = diff_table["ROC-AUC"].map(lambda v: f"{v:.2f}%")
    st.dataframe(diff_table, hide_index=True, width="stretch")


# =====================================================
# 11. ABOUT PROJECT PAGE
# =====================================================

elif page == "About Project":
    render_hero(
        "ℹ️ About TruthGuard AI",
        "Early Detection of Misinformation Using Machine Learning",
        badges=[("Academic ML Project", False), ("DistilBERT Transformer", True)],
    )

    a1, a2 = st.columns([1.2, 1])

    with a1:
        st.markdown(
            """
            <div class="panel-card">
                <div class="section-heading">Objective</div>
                <p style="color:#cbd5e1; margin-top:0.4rem;">
                    TruthGuard AI analyzes news headlines and article text to identify potentially
                    misleading or fake news articles using a fine-tuned transformer model.
                </p>
                <div class="section-heading" style="margin-top:1.1rem;">Important Limitation</div>
                <p style="color:#cbd5e1; margin-top:0.4rem; margin-bottom:0;">
                    This application performs text-based REAL/FAKE classification. It does not
                    independently verify claims against trusted sources, and it does not establish
                    when misinformation first appeared on social media.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with a2:
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="section-heading">Model Information</div>
                <ul style="color:#cbd5e1; margin-top:0.5rem; padding-left:1.2rem;">
                    <li><b>Architecture:</b> Fine-tuned DistilBERT</li>
                    <li><b>Repository:</b> <code>{MODEL_REPO}</code></li>
                    <li><b>Max Input Length:</b> {MAX_LENGTH} tokens</li>
                    <li><b>Dataset:</b> BuzzFeed Fake News Dataset</li>
                    <li><b>Active Device:</b> {DEVICE.type.upper()}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="panel-card">
            <div class="section-heading">Technologies Used</div>
            <div class="badge-row" style="margin-top:0.65rem;">
                <span class="badge">Python</span>
                <span class="badge">Streamlit</span>
                <span class="badge">Plotly</span>
                <span class="badge">PyTorch</span>
                <span class="badge">Hugging Face Transformers</span>
                <span class="badge">DistilBERT</span>
                <span class="badge">Pandas</span>
                <span class="badge">BuzzFeed Fake News Dataset</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption("TruthGuard AI | Academic Machine Learning Project")
Make sure plotly is installed before running (pip install plotly streamlit), and keep cleaned_buzzfeed.csv in the same folder as streamlit_app.py. The sidebar filters automatically adapt to your CSV columns (label, keyword, word count, plus publisher/source and date range if those columns exist).
give me the updated code os streamlit_ap.py
Gemini Helium
Ran for 39s

Worked for 39s
Here is the complete, ready-to-paste streamlit_app.py (it uses interactive Plotly charts automatically and falls back cleanly to built-in Streamlit charts if Plotly is not installed):

Python
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

try:
    import plotly.express as px
    import plotly.graph_objects as go

    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="TruthGuard AI | Fake News Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "cleaned_buzzfeed.csv"
MODEL_REPO = "Atulbhatt07/truthguard-distilbert"
MAX_LENGTH = 256

COLORS = {
    "REAL": "#10b981",
    "FAKE": "#ef4444",
    "OTHER": "#64748b",
    "PRIMARY": "#3b82f6",
    "ACCENT": "#8b5cf6",
    "AMBER": "#f59e0b",
    "TEXT": "#e2e8f0",
    "GRID": "rgba(148, 163, 184, 0.14)",
}

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "all", "can", "will", "just",
    "more", "when", "one", "out", "about", "who", "get", "which", "would",
    "make", "like", "time", "their", "they", "them", "been", "said", "says",
    "also", "into", "over", "than", "then", "only", "new", "after", "could",
    "some", "other", "your", "his", "her", "she", "him", "our", "you", "its",
    "two", "first", "last", "many", "most", "even", "now", "because", "people",
    "going", "know", "very", "there", "where", "how", "while", "before",
    "being", "through", "during", "between", "does", "did", "don", "doesn",
    "didn", "won", "isn", "aren", "wasn", "weren", "here", "back", "still",
    "may", "might", "much", "should", "those", "these", "such", "each", "own",
    "same", "both", "way", "well", "down", "years", "year", "day", "days",
    "week", "told", "according", "report", "news", "article",
}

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
# 3. CUSTOM CSS
# =====================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
    }

    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #1e293b;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }

    .hero-box {
        background: linear-gradient(135deg, #111827 0%, #172036 100%);
        border: 1px solid #1f2937;
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
    }

    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0;
        line-height: 1.2;
        letter-spacing: -0.02em;
    }

    .hero-subtitle {
        font-size: 0.98rem;
        color: #94a3b8;
        margin-top: 0.35rem;
        margin-bottom: 0.7rem;
    }

    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }

    .badge {
        display: inline-block;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: rgba(59, 130, 246, 0.14);
        color: #93c5fd;
        border: 1px solid rgba(59, 130, 246, 0.28);
    }

    .badge-green {
        background: rgba(16, 185, 129, 0.14);
        color: #6ee7b7;
        border-color: rgba(16, 185, 129, 0.3);
    }

    .kpi-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        height: 100%;
    }

    .kpi-accent-blue   { border-top: 3px solid #3b82f6; }
    .kpi-accent-green  { border-top: 3px solid #10b981; }
    .kpi-accent-red    { border-top: 3px solid #ef4444; }
    .kpi-accent-purple { border-top: 3px solid #8b5cf6; }

    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 0.4rem;
    }

    .kpi-value {
        font-size: 1.9rem;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.15;
    }

    .kpi-sub {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 0.35rem;
    }

    .panel-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
    }

    .section-heading {
        font-size: 1.05rem;
        font-weight: 700;
        color: #f1f5f9;
        margin: 0 0 0.2rem 0;
    }

    .section-caption {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-bottom: 0.6rem;
    }

    .verdict-real {
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.4);
        color: #6ee7b7;
        padding: 0.9rem 1.1rem;
        border-radius: 12px;
        font-size: 1.15rem;
        font-weight: 700;
        text-align: center;
    }

    .verdict-fake {
        background: rgba(239, 68, 68, 0.14);
        border: 1px solid rgba(239, 68, 68, 0.4);
        color: #fca5a5;
        padding: 0.9rem 1.1rem;
        border-radius: 12px;
        font-size: 1.15rem;
        font-weight: 700;
        text-align: center;
    }

    .sidebar-brand {
        font-size: 1.35rem;
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 0.1rem;
    }

    .sidebar-sub {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================
# 4. HELPERS & DATA LOADING
# =====================================================

def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {col.lower().strip(): col for col in df.columns}
    for name in candidates:
        if name in lower_map:
            return lower_map[name]
    return None


def standardize_label(value) -> str:
    s = str(value).strip().upper()
    if s in {"REAL", "0", "TRUE", "RELIABLE"}:
        return "REAL"
    if s in {"FAKE", "1", "FALSE", "UNRELIABLE"}:
        return "FAKE"
    return "OTHER"


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_REPO)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


@st.cache_data
def load_dataset() -> tuple[pd.DataFrame, dict]:
    if not DATA_PATH.exists():
        return pd.DataFrame(), {}

    raw_df = pd.read_csv(DATA_PATH)
    df = raw_df.copy()

    label_col = find_column(df, ["label", "class", "target", "type", "category", "verdict"])
    title_col = find_column(df, ["title", "headline", "subject"])
    text_col = find_column(df, ["text", "article", "content", "body", "news", "clean_text"])
    source_col = find_column(df, ["source", "author", "publisher", "site", "domain"])
    date_col = find_column(df, ["date", "published", "timestamp", "created_at"])

    df["_label"] = df[label_col].apply(standardize_label) if label_col else "OTHER"
    df["_title"] = df[title_col].fillna("").astype(str) if title_col else ""
    df["_text"] = df[text_col].fillna("").astype(str) if text_col else ""
    df["_combined"] = (df["_title"].str.strip() + " " + df["_text"].str.strip()).str.strip()

    df["_title_words"] = df["_title"].apply(lambda s: len(s.split()))
    df["_word_count"] = df["_text"].apply(lambda s: len(s.split()))
    if (df["_word_count"] == 0).all() and not (df["_combined"] == "").all():
        df["_word_count"] = df["_combined"].apply(lambda s: len(s.split()))

    valid_dates = False
    if date_col:
        parsed = pd.to_datetime(df[date_col], errors="coerce")
        if parsed.notna().sum() >= 2:
            df["_date"] = parsed
            valid_dates = True

    meta = {
        "raw_columns": list(raw_df.columns),
        "label_col": label_col,
        "title_col": title_col,
        "text_col": text_col,
        "source_col": source_col,
        "date_col": date_col if valid_dates else None,
    }
    return df, meta


def get_word_frequencies(text_series: pd.Series, top_n: int = 12) -> pd.DataFrame:
    tokens = []
    for doc in text_series.dropna().astype(str):
        words = re.findall(r"\b[a-zA-Z]{3,}\b", doc.lower())
        tokens.extend(w for w in words if w not in STOPWORDS)
    if not tokens:
        return pd.DataFrame(columns=["Word", "Count"])
    most_common = Counter(tokens).most_common(top_n)
    return pd.DataFrame(most_common, columns=["Word", "Count"]).iloc[::-1]


def style_plotly(fig, height: int = 350):
    fig.update_layout(
        height=height,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["TEXT"], size=12),
        margin=dict(l=18, r=18, t=34, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title=None,
            font=dict(size=11),
        ),
        hoverlabel=dict(
            bgcolor="#0f172a",
            bordercolor="#334155",
            font=dict(color="#f8fafc", size=12),
        ),
    )
    fig.update_xaxes(gridcolor=COLORS["GRID"], zerolinecolor=COLORS["GRID"])
    fig.update_yaxes(gridcolor=COLORS["GRID"], zerolinecolor=COLORS["GRID"])
    return fig


def render_kpi_card(label: str, value: str, sub: str, accent: str = "blue"):
    st.markdown(
        f"""
        <div class="kpi-card kpi-accent-{accent}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, badges: list[tuple[str, bool]] | None = None):
    badge_html = ""
    if badges:
        items = [
            f'<span class="badge {"badge-green" if is_green else ""}">{text}</span>'
            for text, is_green in badges
        ]
        badge_html = f'<div class="badge-row">{"".join(items)}</div>'

    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# =====================================================
# 5. PREDICTION FUNCTION
# =====================================================

def predict_news(headline: str, article_text: str) -> tuple[str, float, float]:
    tokenizer, model = load_model()
    combined_text = f"{headline.strip()} {article_text.strip()}".strip()

    inputs = tokenizer(
        combined_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
    )
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    real_score = probabilities[0].item() * 100
    fake_score = probabilities[1].item() * 100
    predicted_class = torch.argmax(probabilities).item()
    prediction = "REAL" if predicted_class == 0 else "FAKE"
    return prediction, real_score, fake_score


# =====================================================
# 6. LOAD DATA & SIDEBAR (NAV + FILTERS)
# =====================================================

df_full, data_meta = load_dataset()

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.markdown('<div class="sidebar-brand">🛡️ TruthGuard AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">Misinformation Detection Studio</div>', unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Detect News",
            "Dataset Explorer",
            "Model Performance",
            "About Project",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    df_filtered = df_full.copy()
    active_filters = 0

    if not df_full.empty and page in {"Dashboard", "Dataset Explorer"}:
        st.markdown("### Filters")

        available_labels = sorted(df_full["_label"].unique().tolist())
        selected_labels = st.multiselect(
            "Article Label",
            options=available_labels,
            default=available_labels,
            help="Filter dashboard KPIs and charts by class.",
        )
        if selected_labels:
            df_filtered = df_filtered[df_filtered["_label"].isin(selected_labels)]
            if len(selected_labels) < len(available_labels):
                active_filters += 1
        else:
            df_filtered = df_filtered.iloc[0:0]
            active_filters += 1

        keyword = st.text_input(
            "Search Keyword",
            placeholder="e.g. election, climate...",
            help="Searches both headline and article body.",
        ).strip()
        if keyword:
            mask = df_filtered["_combined"].str.contains(keyword, case=False, na=False, regex=False)
            df_filtered = df_filtered[mask]
            active_filters += 1

        min_wc = int(df_full["_word_count"].min())
        max_wc = int(df_full["_word_count"].max())
        if max_wc > min_wc:
            wc_range = st.slider(
                "Word Count Range",
                min_value=min_wc,
                max_value=max_wc,
                value=(min_wc, max_wc),
            )
            df_filtered = df_filtered[
                (df_filtered["_word_count"] >= wc_range[0])
                & (df_filtered["_word_count"] <= wc_range[1])
            ]
            if wc_range != (min_wc, max_wc):
                active_filters += 1

        source_col = data_meta.get("source_col")
        if source_col:
            sources = sorted(df_full[source_col].dropna().astype(str).unique().tolist())
            if 1 < len(sources) <= 50:
                selected_sources = st.multiselect(
                    "Source / Publisher",
                    options=sources,
                    default=[],
                    placeholder="All sources",
                )
                if selected_sources:
                    df_filtered = df_filtered[df_filtered[source_col].astype(str).isin(selected_sources)]
                    active_filters += 1

        date_col = data_meta.get("date_col")
        if date_col and "_date" in df_full.columns:
            min_date = df_full["_date"].min().date()
            max_date = df_full["_date"].max().date()
            if max_date > min_date:
                picked = st.date_input(
                    "Date Range",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date,
                )
                if isinstance(picked, tuple) and len(picked) == 2:
                    start_d, end_d = picked
                    df_filtered = df_filtered[
                        (df_filtered["_date"].dt.date >= start_d)
                        & (df_filtered["_date"].dt.date <= end_d)
                    ]
                    if (start_d, end_d) != (min_date, max_date):
                        active_filters += 1

        st.caption(
            f"Showing **{len(df_filtered):,}** of **{len(df_full):,}** articles"
            + (f" · {active_filters} active filter(s)" if active_filters else "")
        )
        st.divider()

    st.caption("**Model:** DistilBERT")
    st.caption("**Dataset:** BuzzFeed")
    st.caption(f"**Device:** `{DEVICE.type.upper()}`")
    st.caption(f"**Session Checks:** {len(st.session_state.history)}")

    if not HAS_PLOTLY:
        st.divider()
        st.info("Tip: run `pip install plotly` for full interactive hover/zoom charts.")


# =====================================================
# 7. DASHBOARD PAGE
# =====================================================

if page == "Dashboard":
    render_hero(
        "TruthGuard AI Dashboard",
        "Interactive analytics for misinformation exploration and DistilBERT-powered article classification.",
        badges=[
            ("Model: DistilBERT", False),
            ("Dataset: BuzzFeed", False),
            (f"Device: {DEVICE.type.upper()}", True),
        ],
    )

    if df_full.empty:
        st.warning(
            "Dataset file `cleaned_buzzfeed.csv` was not found in the project folder. "
            "Add it to unlock live charts and filters, or open **Detect News** to analyze an article."
        )
    else:
        total_all = len(df_full)
        total_filtered = len(df_filtered)
        real_count = int((df_filtered["_label"] == "REAL").sum())
        fake_count = int((df_filtered["_label"] == "FAKE").sum())
        avg_words = int(df_filtered["_word_count"].mean()) if total_filtered > 0 else 0

        real_pct = (real_count / total_filtered * 100) if total_filtered else 0.0
        fake_pct = (fake_count / total_filtered * 100) if total_filtered else 0.0
        shown_pct = (total_filtered / total_all * 100) if total_all else 0.0

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Filtered Articles",
                f"{total_filtered:,}",
                f"{shown_pct:.1f}% of {total_all:,} total",
                accent="blue",
            )
        with k2:
            render_kpi_card(
                "Real Articles",
                f"{real_count:,}",
                f"{real_pct:.1f}% of current view",
                accent="green",
            )
        with k3:
            render_kpi_card(
                "Fake Articles",
                f"{fake_count:,}",
                f"{fake_pct:.1f}% of current view",
                accent="red",
            )
        with k4:
            render_kpi_card(
                "Avg. Article Length",
                f"{avg_words:,} words",
                f"{len(st.session_state.history)} live checks this session",
                accent="purple",
            )

        st.write("")

        if df_filtered.empty:
            st.info("No articles match your current sidebar filters. Try broadening the filters.")
        else:
            # Row 1: Class Distribution + Word Count Distribution
            c1, c2 = st.columns([1, 1.35])

            with c1:
                st.markdown('<div class="section-heading">Label Distribution</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-caption">REAL vs. FAKE share in the filtered view</div>', unsafe_allow_html=True)

                dist_df = (
                    df_filtered["_label"]
                    .value_counts()
                    .rename_axis("Label")
                    .reset_index(name="Count")
                )

                if HAS_PLOTLY:
                    fig_donut = px.pie(
                        dist_df,
                        names="Label",
                        values="Count",
                        hole=0.6,
                        color="Label",
                        color_discrete_map=COLORS,
                    )
                    fig_donut.update_traces(
                        textposition="outside",
                        textinfo="percent+label",
                        hovertemplate="<b>%{label}</b><br>Articles: %{value:,}<br>Share: %{percent}<extra></extra>",
                        marker=dict(line=dict(color="#0b0f19", width=3)),
                    )
                    fig_donut.add_annotation(
                        text=f"<b>{total_filtered:,}</b><br><span style='font-size:11px;color:#94a3b8'>Articles</span>",
                        showarrow=False,
                        font=dict(size=20, color="#f8fafc"),
                    )
                    style_plotly(fig_donut, height=340)
                    fig_donut.update_layout(showlegend=False, margin=dict(l=16, r=16, t=24, b=16))
                    st.plotly_chart(fig_donut, width="stretch", config={"displayModeBar": False})
                else:
                    st.bar_chart(dist_df.set_index("Label"), y="Count", width="stretch")

            with c2:
                st.markdown('<div class="section-heading">Article Length Distribution</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-caption">Word count spread comparing REAL and FAKE articles</div>', unsafe_allow_html=True)

                if HAS_PLOTLY:
                    fig_hist = px.histogram(
                        df_filtered,
                        x="_word_count",
                        color="_label",
                        nbins=28,
                        barmode="overlay",
                        opacity=0.72,
                        color_discrete_map=COLORS,
                        labels={"_word_count": "Word Count", "_label": "Label"},
                    )
                    fig_hist.update_traces(
                        hovertemplate="Words: %{x}<br>Articles: %{y}<extra></extra>"
                    )
                    style_plotly(fig_hist, height=340)
                    fig_hist.update_layout(yaxis_title="Article Count")
                    st.plotly_chart(fig_hist, width="stretch", config={"displayModeBar": False})
                else:
                    st.bar_chart(df_filtered["_word_count"].value_counts().sort_index(), width="stretch")

            st.write("")

            # Row 2: Top Frequent Terms + (Source / Timeline / Scatter)
            c3, c4 = st.columns([1.15, 1.15])

            with c3:
                kw_head, kw_ctrl = st.columns([1.35, 1])
                with kw_head:
                    st.markdown('<div class="section-heading">Top Frequent Terms</div>', unsafe_allow_html=True)
                    st.markdown('<div class="section-caption">Most common keywords (stopwords removed)</div>', unsafe_allow_html=True)
                with kw_ctrl:
                    kw_scope = st.radio(
                        "Scope",
                        options=["ALL", "REAL", "FAKE"],
                        horizontal=True,
                        label_visibility="collapsed",
                    )

                if kw_scope in {"REAL", "FAKE"}:
                    kw_series = df_filtered[df_filtered["_label"] == kw_scope]["_combined"]
                    bar_color = COLORS[kw_scope]
                else:
                    kw_series = df_filtered["_combined"]
                    bar_color = COLORS["PRIMARY"]

                freq_df = get_word_frequencies(kw_series, top_n=12)
                if freq_df.empty:
                    st.info("Not enough text in this subset to extract keywords.")
                elif HAS_PLOTLY:
                    fig_kw = px.bar(
                        freq_df,
                        x="Count",
                        y="Word",
                        orientation="h",
                        color_discrete_sequence=[bar_color],
                    )
                    fig_kw.update_traces(
                        hovertemplate="<b>%{y}</b><br>Occurrences: %{x:,}<extra></extra>",
                        marker=dict(cornerradius=5),
                    )
                    style_plotly(fig_kw, height=350)
                    fig_kw.update_layout(showlegend=False, xaxis_title="Frequency", yaxis_title=None)
                    st.plotly_chart(fig_kw, width="stretch", config={"displayModeBar": False})
                else:
                    st.bar_chart(freq_df.set_index("Word"), y="Count", width="stretch")

            with c4:
                source_col = data_meta.get("source_col")
                date_col = data_meta.get("date_col")

                if source_col and df_filtered[source_col].nunique() > 1:
                    st.markdown('<div class="section-heading">Top Sources Breakdown</div>', unsafe_allow_html=True)
                    st.markdown('<div class="section-caption">REAL vs. FAKE volume across top publishers</div>', unsafe_allow_html=True)

                    top_sources = df_filtered[source_col].astype(str).value_counts().head(10).index
                    src_df = (
                        df_filtered[df_filtered[source_col].astype(str).isin(top_sources)]
                        .groupby([source_col, "_label"])
                        .size()
                        .reset_index(name="Count")
                    )
                    if HAS_PLOTLY:
                        fig_src = px.bar(
                            src_df,
                            x=source_col,
                            y="Count",
                            color="_label",
                            barmode="stack",
                            color_discrete_map=COLORS,
                            labels={"_label": "Label"},
                        )
                        style_plotly(fig_src, height=350)
                        fig_src.update_layout(xaxis_title=None, yaxis_title="Articles")
                        st.plotly_chart(fig_src, width="stretch", config={"displayModeBar": False})
                    else:
                        pivot = src_df.pivot(index=source_col, columns="_label", values="Count").fillna(0)
                        st.bar_chart(pivot, width="stretch")

                elif date_col and "_date" in df_filtered.columns:
                    st.markdown('<div class="section-heading">Articles Over Time</div>', unsafe_allow_html=True)
                    st.markdown('<div class="section-caption">Daily volume trend by classification label</div>', unsafe_allow_html=True)

                    trend_df = (
                        df_filtered.assign(_day=df_filtered["_date"].dt.date)
                        .groupby(["_day", "_label"])
                        .size()
                        .reset_index(name="Count")
                    )
                    if HAS_PLOTLY:
                        fig_trend = px.area(
                            trend_df,
                            x="_day",
                            y="Count",
                            color="_label",
                            color_discrete_map=COLORS,
                            labels={"_day": "Date", "_label": "Label"},
                        )
                        style_plotly(fig_trend, height=350)
                        fig_trend.update_layout(xaxis_title=None, yaxis_title="Articles")
                        st.plotly_chart(fig_trend, width="stretch", config={"displayModeBar": False})
                    else:
                        pivot = trend_df.pivot(index="_day", columns="_label", values="Count").fillna(0)
                        st.line_chart(pivot, width="stretch")

                else:
                    st.markdown('<div class="section-heading">Headline vs. Article Length</div>', unsafe_allow_html=True)
                    st.markdown('<div class="section-caption">Hover any point to inspect the article headline</div>', unsafe_allow_html=True)

                    if HAS_PLOTLY:
                        scatter_df = df_filtered.copy()
                        scatter_df["_hover_title"] = scatter_df["_title"].str.slice(0, 75)
                        fig_scatter = px.scatter(
                            scatter_df,
                            x="_title_words",
                            y="_word_count",
                            color="_label",
                            color_discrete_map=COLORS,
                            opacity=0.8,
                            hover_name="_hover_title",
                            labels={
                                "_title_words": "Headline Word Count",
                                "_word_count": "Article Word Count",
                                "_label": "Label",
                            },
                        )
                        fig_scatter.update_traces(marker=dict(size=9, line=dict(width=1, color="#0b0f19")))
                        style_plotly(fig_scatter, height=350)
                        st.plotly_chart(fig_scatter, width="stretch", config={"displayModeBar": False})
                    else:
                        st.scatter_chart(
                            df_filtered,
                            x="_title_words",
                            y="_word_count",
                            color="_label",
                            width="stretch",
                        )

            st.write("")

            tab_preview, tab_history, tab_overview = st.tabs(
                ["Filtered Articles", "Session Predictions", "Project Overview"]
            )

            with tab_preview:
                display_cols = [c for c in data_meta.get("raw_columns", []) if c in df_filtered.columns]
                st.dataframe(df_filtered[display_cols].head(25), width="stretch", hide_index=True)

            with tab_history:
                if st.session_state.history:
                    st.dataframe(
                        pd.DataFrame(st.session_state.history).iloc[::-1],
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.info("No articles analyzed in this session yet. Open **Detect News** to run DistilBERT.")

            with tab_overview:
                st.write(
                    """
                    **TruthGuard AI** is a misinformation detection system designed to classify news articles
                    as **REAL** or **FAKE** using a fine-tuned **DistilBERT** transformer model.
                    Use the sidebar filters to explore the BuzzFeed dataset interactively, or navigate to
                    **Detect News** to score any custom headline and article in real time.
                    """
                )


# =====================================================
# 8. DETECT NEWS PAGE
# =====================================================

elif page == "Detect News":
    render_hero(
        "🔍 Fake News Detection",
        "Analyze a headline and article body using the fine-tuned DistilBERT classifier.",
        badges=[
            (f"Max Tokens: {MAX_LENGTH}", False),
            (f"Device: {DEVICE.type.upper()}", True),
        ],
    )

    col_in, col_out = st.columns([1.25, 1])

    with col_in:
        headline = st.text_input("News Headline", placeholder="Enter the news headline...")
        article_text = st.text_area(
            "News Article",
            placeholder="Paste the complete news article text here...",
            height=260,
        )

        combined_words = len(f"{headline} {article_text}".split())
        if combined_words > 0:
            note = f"Input length: **{combined_words} words**"
            if combined_words > 200:
                note += " · Longer texts will be truncated to 256 tokens."
            st.caption(note)

        analyze_clicked = st.button("Analyze News", type="primary", width="stretch")

    with col_out:
        if analyze_clicked:
            if not headline.strip() or not article_text.strip():
                st.warning("Please enter both the headline and article text.")
            else:
                with st.spinner("Analyzing news using DistilBERT..."):
                    try:
                        prediction, real_score, fake_score = predict_news(headline, article_text)

                        verdict_class = "verdict-real" if prediction == "REAL" else "verdict-fake"
                        verdict_icon = "✅" if prediction == "REAL" else "🚨"
                        st.markdown(
                            f'<div class="{verdict_class}">{verdict_icon} Prediction: {prediction} NEWS</div>',
                            unsafe_allow_html=True,
                        )

                        if HAS_PLOTLY:
                            fig_gauge = go.Figure(
                                go.Indicator(
                                    mode="gauge+number",
                                    value=fake_score,
                                    number={"suffix": "%", "font": {"size": 34, "color": "#f8fafc"}},
                                    title={"text": "Model Fake Probability", "font": {"size": 14, "color": "#94a3b8"}},
                                    gauge={
                                        "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                                        "bar": {"color": COLORS["FAKE"] if prediction == "FAKE" else COLORS["REAL"]},
                                        "bgcolor": "#1e293b",
                                        "borderwidth": 0,
                                        "steps": [
                                            {"range": [0, 35], "color": "rgba(16, 185, 129, 0.2)"},
                                            {"range": [35, 65], "color": "rgba(245, 158, 11, 0.2)"},
                                            {"range": [65, 100], "color": "rgba(239, 68, 68, 0.2)"},
                                        ],
                                    },
                                )
                            )
                            style_plotly(fig_gauge, height=230)
                            fig_gauge.update_layout(margin=dict(l=24, r=24, t=42, b=10))
                            st.plotly_chart(fig_gauge, width="stretch", config={"displayModeBar": False})
                        else:
                            results = pd.DataFrame(
                                {"Category": ["REAL", "FAKE"], "Score": [real_score, fake_score]}
                            )
                            st.bar_chart(results.set_index("Category"), y="Score", width="stretch")

                        m1, m2 = st.columns(2)
                        with m1:
                            st.metric("Real Score", f"{real_score:.2f}%")
                        with m2:
                            st.metric("Fake Score", f"{fake_score:.2f}%")

                        st.caption(
                            "These scores represent the model's probability output, "
                            "not independent fact-checking or proof of truth."
                        )

                        st.session_state.history.append(
                            {
                                "Headline": headline.strip(),
                                "Prediction": prediction,
                                "Real Score (%)": round(real_score, 2),
                                "Fake Score (%)": round(fake_score, 2),
                                "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            }
                        )
                    except Exception as e:
                        st.error(f"Prediction failed: {e}")
        else:
            st.markdown(
                """
                <div class="panel-card" style="text-align:center; padding: 3rem 1.5rem;">
                    <div style="font-size:2.4rem; margin-bottom:0.5rem;">🛡️</div>
                    <div class="section-heading">Ready to Analyze</div>
                    <div class="section-caption">
                        Enter a headline and article on the left, then click <b>Analyze News</b>
                        to view the model verdict and confidence scores.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.session_state.history:
        st.divider()
        h_left, h_right = st.columns([3, 1])
        with h_left:
            st.subheader("Recent Predictions")
        with h_right:
            if st.button("Clear History", width="stretch"):
                st.session_state.history = []
                st.rerun()

        st.dataframe(
            pd.DataFrame(st.session_state.history).iloc[::-1],
            width="stretch",
            hide_index=True,
        )


# =====================================================
# 9. DATASET EXPLORER PAGE
# =====================================================

elif page == "Dataset Explorer":
    render_hero(
        "📊 Dataset Explorer",
        "Inspect, filter, audit missing values, and export the BuzzFeed dataset.",
        badges=[(f"File: {DATA_PATH.name}", False)],
    )

    if df_full.empty:
        st.warning(
            "Dataset file `cleaned_buzzfeed.csv` was not found. "
            "Please add it to the project folder."
        )
    else:
        display_cols = [c for c in data_meta.get("raw_columns", []) if c in df_filtered.columns]
        missing_total = int(df_filtered[display_cols].isnull().sum().sum()) if display_cols else 0
        dup_count = int(df_filtered[display_cols].duplicated().sum()) if display_cols else 0

        e1, e2, e3, e4 = st.columns(4)
        with e1:
            render_kpi_card("Filtered Rows", f"{len(df_filtered):,}", f"of {len(df_full):,} total", "blue")
        with e2:
            render_kpi_card("Columns", f"{len(display_cols)}", "original CSV schema", "purple")
        with e3:
            render_kpi_card(
                "Missing Cells",
                f"{missing_total:,}",
                "across filtered view",
                "green" if missing_total == 0 else "red",
            )
        with e4:
            render_kpi_card(
                "Duplicate Rows",
                f"{dup_count:,}",
                "exact row matches",
                "green" if dup_count == 0 else "red",
            )

        st.write("")

        tab_data, tab_stats, tab_missing, tab_export = st.tabs(
            ["Preview", "Summary Statistics", "Missing Values", "Download"]
        )

        with tab_data:
            st.dataframe(df_filtered[display_cols], width="stretch", hide_index=True)

        with tab_stats:
            if not df_filtered.empty:
                st.dataframe(
                    df_filtered[display_cols].describe(include="all").astype(str),
                    width="stretch",
                )
            else:
                st.info("No rows match the current filters.")

        with tab_missing:
            missing_df = (
                df_filtered[display_cols]
                .isnull()
                .sum()
                .rename("Missing Values")
                .reset_index()
                .rename(columns={"index": "Column"})
            )
            if missing_df["Missing Values"].sum() > 0:
                if HAS_PLOTLY:
                    fig_miss = px.bar(
                        missing_df,
                        x="Column",
                        y="Missing Values",
                        color_discrete_sequence=[COLORS["AMBER"]],
                    )
                    style_plotly(fig_miss, height=300)
                    st.plotly_chart(fig_miss, width="stretch", config={"displayModeBar": False})
                else:
                    st.bar_chart(missing_df.set_index("Column"), y="Missing Values", width="stretch")
            else:
                st.success("No missing values detected in the filtered dataset.")
            st.dataframe(missing_df, width="stretch", hide_index=True)

        with tab_export:
            ex1, ex2 = st.columns(2)
            with ex1:
                st.download_button(
                    label=f"Download Filtered CSV ({len(df_filtered):,} rows)",
                    data=df_filtered[display_cols].to_csv(index=False).encode("utf-8"),
                    file_name="filtered_buzzfeed.csv",
                    mime="text/csv",
                    type="primary",
                    width="stretch",
                )
            with ex2:
                st.download_button(
                    label=f"Download Full CSV ({len(df_full):,} rows)",
                    data=df_full[display_cols].to_csv(index=False).encode("utf-8"),
                    file_name="cleaned_buzzfeed.csv",
                    mime="text/csv",
                    width="stretch",
                )


# =====================================================
# 10. MODEL PERFORMANCE PAGE
# =====================================================

elif page == "Model Performance":
    render_hero(
        "📈 Model Performance",
        "Comparison of recorded test evaluation metrics for DistilBERT vs. Random Forest.",
        badges=[("Test Set: 36 Articles", False), ("Recorded Evaluation", True)],
    )

    st.warning(
        "These are the previously recorded evaluation results, "
        "not a live evaluation of the deployed model."
    )

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        render_kpi_card("DistilBERT Accuracy", "72.22%", "+2.78 pts vs Random Forest", "blue")
    with p2:
        render_kpi_card("Macro F1 Score", "71.43%", "+2.20 pts vs Random Forest", "green")
    with p3:
        render_kpi_card("ROC-AUC", "0.8148", "+0.0447 vs Random Forest", "purple")
    with p4:
        render_kpi_card("Test Set Size", "36", "BuzzFeed held-out split", "red")

    st.write("")

    comparison = pd.DataFrame(
        {
            "Model": ["DistilBERT", "Random Forest"],
            "Accuracy": [72.22, 69.44],
            "Macro F1": [71.43, 69.23],
            "ROC-AUC": [81.48, 77.01],
        }
    )

    if HAS_PLOTLY:
        pc1, pc2 = st.columns([1.25, 1])

        with pc1:
            st.markdown('<div class="section-heading">Metric Comparison</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-caption">Percentage scores across all recorded evaluation metrics</div>', unsafe_allow_html=True)

            melted = comparison.melt(id_vars="Model", var_name="Metric", value_name="Score")
            fig_comp = px.bar(
                melted,
                x="Metric",
                y="Score",
                color="Model",
                barmode="group",
                text_auto=".2f",
                color_discrete_map={"DistilBERT": COLORS["PRIMARY"], "Random Forest": "#64748b"},
            )
            fig_comp.update_traces(textposition="outside", marker=dict(cornerradius=6))
            style_plotly(fig_comp, height=360)
            fig_comp.update_layout(yaxis=dict(range=[0, 100], title="Score (%)"), xaxis_title=None)
            st.plotly_chart(fig_comp, width="stretch", config={"displayModeBar": False})

        with pc2:
            st.markdown('<div class="section-heading">Profile Radar</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-caption">Visual shape of model strengths</div>', unsafe_allow_html=True)

            categories = ["Accuracy", "Macro F1", "ROC-AUC"]
            fig_radar = go.Figure()
            for _, row in comparison.iterrows():
                vals = [row["Accuracy"], row["Macro F1"], row["ROC-AUC"]]
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=vals + [vals[0]],
                        theta=categories + [categories[0]],
                        fill="toself",
                        name=row["Model"],
                        line=dict(
                            color=COLORS["PRIMARY"] if row["Model"] == "DistilBERT" else "#94a3b8",
                            width=2,
                        ),
                    )
                )
            style_plotly(fig_radar, height=360)
            fig_radar.update_layout(
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(visible=True, range=[50, 90], gridcolor=COLORS["GRID"]),
                    angularaxis=dict(gridcolor=COLORS["GRID"]),
                )
            )
            st.plotly_chart(fig_radar, width="stretch", config={"displayModeBar": False})
    else:
        st.bar_chart(comparison.set_index("Model"), width="stretch")

    st.subheader("Comparison Table")
    diff_table = comparison.copy()
    diff_table["Accuracy"] = diff_table["Accuracy"].map(lambda v: f"{v:.2f}%")
    diff_table["Macro F1"] = diff_table["Macro F1"].map(lambda v: f"{v:.2f}%")
    diff_table["ROC-AUC"] = diff_table["ROC-AUC"].map(lambda v: f"{v:.2f}%")
    st.dataframe(diff_table, hide_index=True, width="stretch")


# =====================================================
# 11. ABOUT PROJECT PAGE
# =====================================================

elif page == "About Project":
    render_hero(
        "ℹ️ About TruthGuard AI",
        "Early Detection of Misinformation Using Machine Learning",
        badges=[("Academic ML Project", False), ("DistilBERT Transformer", True)],
    )

    a1, a2 = st.columns([1.2, 1])

    with a1:
        st.markdown(
            """
            <div class="panel-card">
                <div class="section-heading">Objective</div>
                <p style="color:#cbd5e1; margin-top:0.4rem;">
                    TruthGuard AI analyzes news headlines and article text to identify potentially
                    misleading or fake news articles using a fine-tuned transformer model.
                </p>
                <div class="section-heading" style="margin-top:1.1rem;">Important Limitation</div>
                <p style="color:#cbd5e1; margin-top:0.4rem; margin-bottom:0;">
                    This application performs text-based REAL/FAKE classification. It does not
                    independently verify claims against trusted sources, and it does not establish
                    when misinformation first appeared on social media.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with a2:
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="section-heading">Model Information</div>
                <ul style="color:#cbd5e1; margin-top:0.5rem; padding-left:1.2rem;">
                    <li><b>Architecture:</b> Fine-tuned DistilBERT</li>
                    <li><b>Repository:</b> <code>{MODEL_REPO}</code></li>
                    <li><b>Max Input Length:</b> {MAX_LENGTH} tokens</li>
                    <li><b>Dataset:</b> BuzzFeed Fake News Dataset</li>
                    <li><b>Active Device:</b> {DEVICE.type.upper()}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="panel-card">
            <div class="section-heading">Technologies Used</div>
            <div class="badge-row" style="margin-top:0.65rem;">
                <span class="badge">Python</span>
                <span class="badge">Streamlit</span>
                <span class="badge">Plotly</span>
                <span class="badge">PyTorch</span>
                <span class="badge">Hugging Face Transformers</span>
                <span class="badge">DistilBERT</span>
                <span class="badge">Pandas</span>
                <span class="badge">BuzzFeed Fake News Dataset</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption("TruthGuard AI | Academic Machine Learning Project")