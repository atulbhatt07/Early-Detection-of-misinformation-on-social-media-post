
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

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "distilbert_fake_news_model"
DATA_PATH = BASE_DIR / "cleaned_buzzfeed.csv"
COMPARISON_PATH = BASE_DIR / "fair_model_comparison.csv"

MAX_LENGTH = 256

st.set_page_config(
    page_title="TruthGuard | Misinformation Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=DM+Sans:wght@600;700&display=swap');

:root {
    --bg: #f4f7fb;
    --surface: #ffffff;
    --surface-soft: #f8fafc;
    --border: #e6ebf2;
    --text: #172033;
    --muted: #68748a;
    --navy: #183153;
    --blue: #3478f6;
    --blue-soft: #edf4ff;
    --teal: #16a085;
    --red: #dc5a67;
    --red-soft: #fff1f2;
}

.stApp {
    background: var(--bg);
    color: var(--text);
    font-family: 'Inter', sans-serif;
}

header[data-testid="stHeader"],
div[data-testid="stToolbar"] {
    background: var(--bg);
}

.block-container {
    max-width: 1180px;
    padding-top: 2.1rem;
    padding-bottom: 3rem;
}

section[data-testid="stSidebar"] {
    background: #fbfcfe;
    border-right: 1px solid #e3eaf2;
}

section[data-testid="stSidebar"] > div {
    padding-top: 1.25rem;
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1rem;
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: #26364b !important;
}

section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #687a91 !important;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label,
section[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    border-radius: 9px;
    color: #46566b !important;
    font-weight: 500;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked),
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {
    background: #edf4ff;
    color: #2368d8 !important;
}

section[data-testid="stSidebar"] input[type="radio"] {
    accent-color: #3478f6;
}

section[data-testid="stSidebar"] hr {
    border-color: #e3eaf2;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: 0.2rem;
}

div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 17px 18px;
    box-shadow: 0 4px 14px rgba(25, 42, 70, 0.035);
}

div[data-testid="stMetric"] label {
    color: var(--muted);
    font-size: 0.82rem;
    font-weight: 600;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

.stButton > button {
    border: 0;
    border-radius: 9px;
    height: 46px;
    font-weight: 700;
    box-shadow: 0 5px 14px rgba(52, 120, 246, 0.16);
}

.stDownloadButton > button {
    border-radius: 9px;
    border: 1px solid var(--border);
    background: #fff;
    color: var(--navy);
    font-weight: 600;
}

.hero {
    position: relative;
    overflow: hidden;
    min-height: 210px;
    padding: 38px 42px;
    border-radius: 18px;
    background:
        radial-gradient(circle at 88% 20%, rgba(126, 173, 255, 0.32), transparent 23%),
        linear-gradient(125deg, #183153 0%, #254b74 58%, #3478a8 100%);
    color: #ffffff;
    margin-bottom: 20px;
    box-shadow: 0 16px 34px rgba(24, 49, 83, 0.13);
}

.hero h1 {
    font-family: 'DM Sans', sans-serif;
    font-size: 38px;
    line-height: 1.12;
    letter-spacing: -0.02em;
    margin: 0 0 10px 0;
}

.hero p {
    max-width: 650px;
    color: #dceaff;
    font-size: 16px;
    line-height: 1.6;
    margin: 3px 0;
}

.hero-badge {
    display: inline-block;
    border: 1px solid rgba(255, 255, 255, 0.22);
    background: rgba(255, 255, 255, 0.1);
    border-radius: 999px;
    padding: 6px 10px;
    margin-bottom: 14px;
    color: #eef5ff;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

.section-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    height: 100%;
}

.sidebar-details {
    margin-top: 1.15rem;
    padding: 14px;
    border: 1px solid #e1e9f2;
    border-radius: 12px;
    background: #f3f7fc;
}

.sidebar-details-title {
    color: #6a7c92;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.09em;
    margin-bottom: 12px;
    text-transform: uppercase;
}

.sidebar-detail {
    color: #24364e;
    font-size: 13px;
    line-height: 1.5;
    margin: 9px 0 0;
}

.sidebar-detail span {
    color: #6a7c92;
}

.step-card {
    background: #fff;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    min-height: 145px;
}

.step-number {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: var(--blue-soft);
    color: var(--blue);
    font-weight: 800;
    margin-bottom: 12px;
}

.step-card h3 {
    font-size: 16px;
    margin: 0 0 7px 0;
}

.step-card p {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.55;
    margin: 0;
}

.result-card {
    background: #fff;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 22px;
}

.fake-result {
    border-left: 4px solid var(--red);
}

.real-result {
    border-left: 4px solid var(--teal);
}

.result-card h2 {
    margin: 0;
    font-size: 23px;
}

.result-card p {
    color: var(--muted);
    margin: 7px 0 0 0;
}

[data-testid="stDataFrame"], [data-testid="stDataEditor"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

h1, h2, h3 {
    color: var(--text);
}

[data-testid="stCaptionContainer"] {
    color: var(--muted);
}

#MainMenu, footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# DEVICE SELECTION
# ==========================================

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH)
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH)
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


# ==========================================
# LOAD DATASET
# ==========================================

@st.cache_data
def load_dataset():

    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    return pd.DataFrame()


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_news(title, article_text):

    tokenizer, model = load_model()

    combined_text = (title + " " + article_text).strip()

    if not combined_text:
        raise ValueError("Please enter a news title or article.")

    inputs = tokenizer(
        combined_text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    predicted_id = int(
        torch.argmax(probabilities).item()
    )

    labels = {
        0: "REAL",
        1: "FAKE"
    }

    return {
        "prediction": labels[predicted_id],
        "real_score": float(probabilities[0].item()),
        "fake_score": float(probabilities[1].item())
    }


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown(
    '<h2 style="color:#183153 !important; margin-bottom:0;">🛡️ TruthGuard</h2>',
    unsafe_allow_html=True
)

st.sidebar.markdown(
    '<div style="color:#687a91; font-size:13px; margin-top:5px;">'
    'AI-Powered Misinformation Detection</div>',
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Detect News",
        "Dataset Explorer",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.markdown(
    f"""
    <div class="sidebar-details">
        <div class="sidebar-details-title">Project information</div>
        <div class="sidebar-detail"><span>Model</span><br>DistilBERT</div>
        <div class="sidebar-detail"><span>Dataset</span><br>BuzzFeed News</div>
        <div class="sidebar-detail"><span>Compute</span><br>{str(DEVICE).upper()}</div>
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================
# LOAD DATA
# ==========================================

df = load_dataset()


# ==========================================
# DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="hero-badge">AI News Analysis</div>
        <h1>TruthGuard AI</h1>
        <p>Detect misleading news patterns with transformer-based analysis.</p>
        <p>Explore the BuzzFeed dataset, compare model performance, and test new articles.</p>
    </div>
    """, unsafe_allow_html=True)

    if not df.empty:

        total_articles = len(df)

        fake_count = (
            df["label"].astype(str).str.upper() == "FAKE"
        ).sum()

        real_count = (
            df["label"].astype(str).str.upper() == "REAL"
        ).sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Articles",
            total_articles,
            help="Rows in the cleaned BuzzFeed dataset"
        )

        col2.metric(
            "Fake Articles",
            int(fake_count),
            "%.1f%%" % (fake_count / total_articles * 100 if total_articles else 0)
        )

        col3.metric(
            "Real Articles",
            int(real_count),
            "%.1f%%" % (real_count / total_articles * 100 if total_articles else 0)
        )

        col4.metric(
            "Detection Model",
            "DistilBERT",
            "Transformer"
        )

        st.write("")
        left, right = st.columns([1.35, 1], gap="large")

        with left:
            st.markdown("### Dataset Distribution")

            distribution = pd.DataFrame({
                "Category": ["FAKE", "REAL"],
                "Articles": [
                    int(fake_count),
                    int(real_count)
                ]
            })

            fig, ax = plt.subplots(figsize=(7.2, 3.2), layout="constrained")
            fig.patch.set_alpha(0)
            ax.set_facecolor("none")
            bars = ax.bar(
                ["FAKE", "REAL"],
                distribution["Articles"],
                width=0.52,
                color=["#d85c6b", "#169b83"],
                zorder=3
            )
            for spine in ("top", "right", "left"):
                ax.spines[spine].set_visible(False)
            ax.spines["bottom"].set_color("#dfe5ee")
            ax.tick_params(axis="x", colors="#344256", length=0, pad=9)
            ax.tick_params(axis="y", colors="#77849a", length=0, pad=8)
            ax.grid(axis="y", color="#e9eef5", linewidth=0.8, zorder=0)
            ax.set_axisbelow(True)
            ax.set_ylim(0, max(fake_count, real_count, 1) * 1.18)
            ax.set_ylabel("Articles", color="#77849a", labelpad=10)
            for bar in bars:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(fake_count, real_count, 1) * 0.025,
                    f"{int(bar.get_height()):,}",
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    fontweight="bold",
                    color="#344256"
                )
            st.pyplot(fig, clear_figure=True)

        with right:
            st.markdown("### Dataset Snapshot")
            st.markdown(
                f"""
                <div class="section-card">
                    <p><strong>Source</strong><br>BuzzFeed News</p>
                    <p><strong>Coverage</strong><br>{total_articles} cleaned records</p>
                    <p><strong>Classes</strong><br>FAKE and REAL</p>
                    <p><strong>Classifier</strong><br>DistilBERT transformer</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    else:

        st.warning(
            "Dataset not found. Place cleaned_buzzfeed.csv "
            "in the project folder."
        )

    st.markdown("### How TruthGuard Works")
    c1, c2, c3 = st.columns(3, gap="large")
    c1.markdown(
        '<div class="step-card"><div class="step-number">1</div>'
        '<h3>Input news</h3><p>Paste a headline and article text for analysis.</p></div>',
        unsafe_allow_html=True
    )
    c2.markdown(
        '<div class="step-card"><div class="step-number">2</div>'
        '<h3>Run AI analysis</h3><p>DistilBERT examines the text and calculates class probabilities.</p></div>',
        unsafe_allow_html=True
    )
    c3.markdown(
        '<div class="step-card"><div class="step-number">3</div>'
        '<h3>Review result</h3><p>Compare REAL and FAKE scores, then verify claims independently.</p></div>',
        unsafe_allow_html=True
    )


# ==========================================
# NEWS DETECTION PAGE
# ==========================================

elif page == "Detect News":

    st.markdown("## Misinformation Detection")
    st.caption("Use text-based AI assessment to identify potentially misleading news patterns.")

    input_col, result_col = st.columns([1.15, 0.85], gap="large")

    with input_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        title = st.text_input(
            "News Headline",
            placeholder="Enter the news headline..."
        )
        article_text = st.text_area(
            "News Article",
            height=280,
            placeholder="Paste the complete news article here..."
        )
        analyze = st.button(
            "Analyze news",
            type="primary",
            use_container_width=True
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with result_col:
        st.markdown(
            '<div class="section-card"><strong>Assessment panel</strong>'
            '<p style="color:#68748a; margin-top:8px;">Results will appear here after analysis.</p></div>',
            unsafe_allow_html=True
        )

    if analyze:

        if not title.strip() and not article_text.strip():

            st.error("Please enter a headline or article.")

        else:

            with st.spinner("Analyzing news using DistilBERT..."):

                try:

                    result = predict_news(
                        title,
                        article_text
                    )

                    st.divider()

                    if result["prediction"] == "FAKE":
                        st.markdown(
                            '<div class="result-card fake-result">'
                            '<h2>FAKE NEWS</h2>'
                            '<p>Model assessment indicates potentially misleading content.</p>'
                            '</div>',
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            '<div class="result-card real-result">'
                            '<h2>REAL NEWS</h2>'
                            '<p>Model assessment indicates the content resembles the REAL class.</p>'
                            '</div>',
                            unsafe_allow_html=True
                        )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "REAL Score",
                        f"{result['real_score'] * 100:.2f}%"
                    )

                    col2.metric(
                        "FAKE Score",
                        f"{result['fake_score'] * 100:.2f}%"
                    )

                    probability_df = pd.DataFrame({
                        "Category": ["REAL", "FAKE"],
                        "Score": [
                            result["real_score"] * 100,
                            result["fake_score"] * 100
                        ]
                    })

                    st.subheader("Prediction Score")

                    st.bar_chart(
                        probability_df.set_index("Category")
                    )

                    # Save prediction history
                    if "history" not in st.session_state:
                        st.session_state.history = []

                    st.session_state.history.append({
                        "Time": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "Headline": title,
                        "Prediction": result["prediction"],
                        "REAL Score": round(
                            result["real_score"] * 100, 2
                        ),
                        "FAKE Score": round(
                            result["fake_score"] * 100, 2
                        )
                    })

                    st.warning(
                        "This is an AI model assessment, not "
                        "independent fact-checking. Verify claims "
                        "using reliable sources."
                    )

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )

    # Prediction history
    if "history" in st.session_state and st.session_state.history:

        st.divider()

        st.subheader("Recent Prediction History")

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Prediction History",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv"
        )


# ==========================================
# DATASET EXPLORER
# ==========================================

elif page == "Dataset Explorer":

    st.title("📊 Dataset Explorer")

    if df.empty:

        st.error("Dataset file not found.")

    else:

        st.write(
            "Explore the BuzzFeed dataset used in this project."
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Rows",
            len(df)
        )

        col2.metric(
            "Total Columns",
            len(df.columns)
        )

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(20),
            use_container_width=True
        )

        st.subheader("Filter by Label")

        if "label" in df.columns:

            labels = sorted(
                df["label"].dropna().astype(str).unique()
            )

            selected_label = st.selectbox(
                "Choose category",
                ["ALL"] + labels
            )

            if selected_label == "ALL":
                filtered_df = df
            else:
                filtered_df = df[
                    df["label"].astype(str) == selected_label
                ]

            st.dataframe(
                filtered_df,
                use_container_width=True
            )

        st.subheader("Missing Values")

        missing = df.isnull().sum()

        missing_df = pd.DataFrame({
            "Column": missing.index,
            "Missing Values": missing.values
        })

        st.dataframe(
            missing_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Dataset",
            data=csv_data,
            file_name="buzzfeed_dataset.csv",
            mime="text/csv"
        )


# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.markdown("## Model Performance")

    st.write(
        "Preliminary evaluation results from the "
        "same 36-article test set."
    )

    st.caption(
        "These are the previously recorded fair-comparison "
        "results, not a fresh evaluation performed by this page."
    )

    if COMPARISON_PATH.exists():
        performance = pd.read_csv(COMPARISON_PATH)
        performance = performance.assign(
            Accuracy=performance["Accuracy"] * 100,
            **{
                "Macro F1": performance["Macro F1"] * 100,
                "ROC-AUC": performance["ROC-AUC"] * 100
            }
        )
    else:
        performance = pd.DataFrame({
            "Model": ["Random Forest", "DistilBERT"],
            "Accuracy": [69.44, 72.22],
            "Macro F1": [69.23, 71.43],
            "ROC-AUC": [77.01, 81.48]
        })

    metric1, metric2, metric3 = st.columns(3)
    bert = performance.loc[
        performance["Model"].astype(str).str.contains("Distil", case=False, na=False)
    ].iloc[0] if (performance["Model"].astype(str).str.contains("Distil", case=False, na=False).any()) else performance.iloc[-1]
    metric1.metric("DistilBERT Accuracy", f"{bert['Accuracy']:.2f}%")
    metric2.metric("Macro F1", f"{bert['Macro F1']:.2f}%")
    metric3.metric("ROC-AUC", f"{bert['ROC-AUC']:.2f}%")

    chart_col, table_col = st.columns([1.35, 0.65], gap="large")
    with chart_col:
        st.markdown("### Metric Comparison")
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        metric_names = ["Accuracy", "Macro F1", "ROC-AUC"]
        x = range(len(performance))
        width = 0.22
        offsets = [-width, 0, width]
        colors = ["#3478f6", "#16a085", "#7c6ee6"]
        for i, (metric_name, offset, color) in enumerate(zip(metric_names, offsets, colors)):
            values = performance[metric_name]
            ax.bar(
                [position + offset for position in x],
                values,
                width=width,
                label=metric_name,
                color=color
            )
        ax.set_xticks(list(x), performance["Model"])
        ax.set_ylim(0, 100)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#dfe5ee")
        ax.grid(axis="y", color="#edf1f6", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors="#68748a")
        ax.legend(frameon=False, ncol=3, loc="upper left")
        st.pyplot(fig, clear_figure=True)

    with table_col:
        st.markdown("### Recorded Results")
        st.dataframe(
            performance,
            use_container_width=True,
            hide_index=True
        )

    st.info(
        "DistilBERT scored slightly higher in this preliminary "
        "comparison. The test set contains only 36 articles, "
        "so this difference is not conclusive."
    )

    st.divider()

    st.subheader("Model Evaluation Visualizations")

    roc_path = BASE_DIR / "roc_curve.png"
    shap_path = BASE_DIR / "shap_summary.png"

    if roc_path.exists():

        st.write("Random Forest ROC Curve")

        st.image(
            str(roc_path),
            use_container_width=True
        )

    if shap_path.exists():

        st.write("Random Forest SHAP Summary")

        st.image(
            str(shap_path),
            use_container_width=True
        )

    if not roc_path.exists() and not shap_path.exists():

        st.warning(
            "ROC and SHAP image files were not found."
        )


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("ℹ️ About TruthGuard AI")

    st.markdown("""
    ## Early Detection of Misinformation

    TruthGuard is an academic machine learning project
    designed to analyze news content and identify patterns
    associated with misinformation.

    ### Technologies Used

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - PyTorch
    - Hugging Face Transformers
    - DistilBERT
    - Streamlit
    - Matplotlib

    ### Machine Learning Models

    - Logistic Regression
    - Naive Bayes
    - Support Vector Machine
    - Random Forest
    - DistilBERT

    ### Dataset

    BuzzFeed Fake and Real News Dataset.

    ### Important Limitation

    The current application performs text-based classification.
    It does not independently verify news claims or establish
    when misinformation first appeared.

    Genuine early-detection evaluation requires a defined
    observation time and information available before that
    prediction time.
    """)

    st.divider()

    st.success(
        "TruthGuard AI | Academic Machine Learning Project"
    )


# ==========================================
# FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "TruthGuard AI | Academic Project"
)

st.sidebar.caption(
    "Predictions are not verified fact-checks."
)
