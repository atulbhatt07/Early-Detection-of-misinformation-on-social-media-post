# TruthGuard AI
### Early Detection of Misinformation on Social Media

TruthGuard AI is a machine-learning-based application that analyzes news articles and estimates whether their content resembles REAL or FAKE news.

## Technologies Used
- Python
- Streamlit
- DistilBERT
- Hugging Face Transformers
- PyTorch
- Pandas
- Plotly
- Google Fact Check Tools API
- Trafilatura

## Dataset

Combined dataset: 211 articles.
- REAL: 106
- FAKE: 105
- BuzzFeed: 178
- GossipCop: 18
- PolitiFact: 15

## Model Evaluation

| Metric | DistilBERT | Random Forest |
|---|---:|---:|
| Accuracy | 72.22% | 69.44% |
| Macro F1 | 71.43% | 69.23% |
| ROC-AUC | 81.48% | 77.01% |

Note: These preliminary results are from the original 36-article BuzzFeed test set, not the combined dataset.

## Features
- News text analysis
- Article URL extraction
- REAL/FAKE prediction
- Prediction confidence scores
- External fact-check search
- Dataset Explorer
- Model Performance dashboard

## Run Locally

Activate the environment:

    source .venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

Start the application:

    streamlit run streamlit_app.py

## Limitations
- The combined dataset is small.
- Predictions are not proof of factual accuracy.
- No matching fact-check does not mean a claim is true.
- Publisher-aware evaluation and further dataset expansion are future improvements.
- Article extraction depends on website availability and access restrictions.

## Project Status
The initial application, model evaluation, dataset audit and extraction pilot have been completed. Further dataset expansion and robust evaluation remain future improvements.
