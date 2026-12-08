
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("cleaned_buzzfeed.csv")

X = df["title"].fillna("") + " " + df["text"].fillna("")
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
    ),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        )
    )
])

# Train model
print("Training Random Forest...")
model.fit(X_train, y_train)

# Extract trained components
vectorizer = model.named_steps["tfidf"]
classifier = model.named_steps["classifier"]

# Convert a few test articles into TF-IDF features
X_test_vectorized = vectorizer.transform(X_test)

# Use only five examples to keep the experiment manageable
X_explain = X_test_vectorized[:5].toarray()

feature_names = vectorizer.get_feature_names_out()

# Build SHAP explainer
print("\nCreating SHAP explainer...")

explainer = shap.TreeExplainer(classifier)

shap_values = explainer.shap_values(X_explain)

# Identify the FAKE class
fake_index = list(classifier.classes_).index("FAKE")

# Handle different SHAP output formats
if isinstance(shap_values, list):
    fake_shap_values = shap_values[fake_index]

elif shap_values.ndim == 3:
    fake_shap_values = shap_values[:, :, fake_index]

else:
    fake_shap_values = shap_values

# Display summary plot
print("\nGenerating SHAP summary plot...")

shap.summary_plot(
    fake_shap_values,
    X_explain,
    feature_names=feature_names,
    max_display=15,
    show=False
)

plt.title("SHAP Feature Contributions - FAKE Class")
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=300)
plt.show()

print("\nSHAP explanation completed!")
print("Saved: shap_summary.png")
