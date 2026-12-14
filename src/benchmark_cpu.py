
import json
import platform
import time
from pathlib import Path

import pandas as pd
import torch

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "text_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "distilbert_finetuned"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_LENGTH = 256
WARMUP_SAMPLES = 5


# --------------------------------------------------
# REPRODUCIBILITY AND CPU
# --------------------------------------------------

torch.manual_seed(SEED)
torch.set_grad_enabled(False)

DEVICE = torch.device("cpu")

print("=" * 70)
print("TF-IDF vs DISTILBERT - SAME CPU BENCHMARK")
print("=" * 70)

print("Device:", DEVICE)
print("CPU:", platform.processor())
print("PyTorch CPU threads:", torch.get_num_threads())


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["text", "label"]).copy()

df["text"] = df["text"].astype(str)
df["label"] = df["label"].astype(str)

label_encoder = LabelEncoder()
df["label_id"] = label_encoder.fit_transform(df["label"])

print("\nDataset shape:", df.shape)
print("Classes:", list(label_encoder.classes_))


# --------------------------------------------------
# REPRODUCE NOTEBOOK'S EXACT 70/10/20 SPLIT
# --------------------------------------------------

train_val_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED,
    stratify=df["label_id"],
)

train_df, val_df = train_test_split(
    train_val_df,
    test_size=0.125,
    random_state=SEED,
    stratify=train_val_df["label_id"],
)

X_train = train_df["text"].tolist()
y_train = train_df["label"].tolist()

X_test = test_df["text"].tolist()
y_test = test_df["label"].tolist()

print("\nDataset split:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))


# --------------------------------------------------
# TF-IDF + LOGISTIC REGRESSION
# --------------------------------------------------

print("\n" + "=" * 70)
print("1. TF-IDF + LOGISTIC REGRESSION")
print("=" * 70)

tfidf_model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED,
        ),
    ),
])

print("\nTraining TF-IDF model...")

tfidf_train_start = time.perf_counter()
tfidf_model.fit(X_train, y_train)
tfidf_training_time = time.perf_counter() - tfidf_train_start

# Warm-up outside timed measurement
for text in X_test[:WARMUP_SAMPLES]:
    tfidf_model.predict([text])

# Single-sample inference benchmark
tfidf_predictions = []

tfidf_start = time.perf_counter()

for text in X_test:
    prediction = tfidf_model.predict([text])[0]
    tfidf_predictions.append(prediction)

tfidf_total_time = time.perf_counter() - tfidf_start

tfidf_ms_per_sample = (
    tfidf_total_time / len(X_test)
) * 1000

print("TF-IDF training time:", round(tfidf_training_time, 4), "seconds")
print("TF-IDF inference time:", round(tfidf_total_time, 4), "seconds")
print("TF-IDF milliseconds/sample:", round(tfidf_ms_per_sample, 4))


# --------------------------------------------------
# LOAD FINE-TUNED DISTILBERT ON CPU
# --------------------------------------------------

print("\n" + "=" * 70)
print("2. FINE-TUNED DISTILBERT")
print("=" * 70)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model folder not found: {MODEL_PATH}"
    )

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

print("Loading fine-tuned model...")
bert_model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_PATH)
)

bert_model.to(DEVICE)
bert_model.eval()

print("DistilBERT loaded successfully on CPU.")


# --------------------------------------------------
# DISTILBERT INFERENCE FUNCTION
# --------------------------------------------------

def predict_distilbert(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
        return_token_type_ids=False,
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = bert_model(**inputs)

    predicted_id = torch.argmax(
        outputs.logits,
        dim=1
    ).item()

    return label_encoder.classes_[predicted_id]


# Warm-up outside timed measurement
print("\nWarming up DistilBERT...")

for text in X_test[:WARMUP_SAMPLES]:
    predict_distilbert(text)

# Single-sample inference benchmark
print("Measuring DistilBERT inference...")

bert_predictions = []

bert_start = time.perf_counter()

for text in X_test:
    prediction = predict_distilbert(text)
    bert_predictions.append(prediction)

bert_total_time = time.perf_counter() - bert_start

bert_ms_per_sample = (
    bert_total_time / len(X_test)
) * 1000

print("DistilBERT inference time:", round(bert_total_time, 4), "seconds")
print("DistilBERT milliseconds/sample:", round(bert_ms_per_sample, 4))


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

tfidf_accuracy = accuracy_score(y_test, tfidf_predictions)
tfidf_macro_f1 = f1_score(
    y_test,
    tfidf_predictions,
    average="macro",
)

bert_accuracy = accuracy_score(y_test, bert_predictions)
bert_macro_f1 = f1_score(
    y_test,
    bert_predictions,
    average="macro",
)


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

results = {
    "benchmark": "Same CPU, same test samples, single-sample inference",
    "device": "CPU",
    "cpu": platform.processor(),
    "test_samples": len(X_test),
    "training_samples": len(X_train),
    "validation_samples": len(val_df),
    "warmup_samples": WARMUP_SAMPLES,
    "max_length": MAX_LENGTH,
    "tfidf": {
        "accuracy": round(float(tfidf_accuracy), 6),
        "macro_f1": round(float(tfidf_macro_f1), 6),
        "training_time_seconds": round(tfidf_training_time, 6),
        "inference_time_seconds": round(tfidf_total_time, 6),
        "inference_ms_per_sample": round(tfidf_ms_per_sample, 6),
    },
    "distilbert": {
        "accuracy": round(float(bert_accuracy), 6),
        "macro_f1": round(float(bert_macro_f1), 6),
        "inference_time_seconds": round(bert_total_time, 6),
        "inference_ms_per_sample": round(bert_ms_per_sample, 6),
    },
}

output_path = RESULTS_DIR / "cpu_benchmark_metrics.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)


# --------------------------------------------------
# DISPLAY COMPARISON
# --------------------------------------------------

print("\n" + "=" * 70)
print("FINAL CPU BENCHMARK RESULTS")
print("=" * 70)

print(f"\nTest samples: {len(X_test)}")

print("\nTF-IDF:")
print("Accuracy:", f"{tfidf_accuracy:.2%}")
print("Macro F1:", f"{tfidf_macro_f1:.2%}")
print("Inference seconds:", f"{tfidf_total_time:.4f}")
print("Milliseconds/sample:", f"{tfidf_ms_per_sample:.4f}")

print("\nDistilBERT:")
print("Accuracy:", f"{bert_accuracy:.2%}")
print("Macro F1:", f"{bert_macro_f1:.2%}")
print("Inference seconds:", f"{bert_total_time:.4f}")
print("Milliseconds/sample:", f"{bert_ms_per_sample:.4f}")

print("\nSaved results to:")
print(output_path)

print("\nCPU benchmark completed successfully!")
