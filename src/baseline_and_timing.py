import json
import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "text_dataset.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Reproducibility
SEED = 42

print("=" * 65)
print("TF-IDF + LOGISTIC REGRESSION BASELINE")
print("=" * 65)

# Load dataset
df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["text", "label"]).copy()

X = df["text"].astype(str)
y = df["label"]

print("\nDataset shape:", df.shape)
print("Number of classes:", y.nunique())

# Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Define TF-IDF and Logistic Regression pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED
        )
    )
])

# Measure training time
print("\nTraining model...")
training_start = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - training_start

print(f"Training time: {training_time:.4f} seconds")

# Measure inference time on the complete test set
print("\nEvaluating model...")
inference_start = time.perf_counter()

y_pred = model.predict(X_test)

inference_time = time.perf_counter() - inference_start

# Evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")

# Results
metrics = {
    "model": "TF-IDF + Logistic Regression",
    "random_seed": SEED,
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "accuracy": round(float(accuracy), 10),
    "macro_f1": round(float(macro_f1), 10),
    "training_time_seconds": round(training_time, 6),
    "inference_time_seconds": round(inference_time, 6)
}

# Save metrics
output_path = RESULTS_DIR / "tfidf_metrics.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

# Display results
print("\n" + "=" * 65)
print("TF-IDF BASELINE RESULTS")
print("=" * 65)

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nSaved metrics to:", output_path)
print("\nBaseline evaluation completed successfully!")
