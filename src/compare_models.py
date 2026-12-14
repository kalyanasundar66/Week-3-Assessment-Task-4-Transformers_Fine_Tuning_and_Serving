
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

with open(
    RESULTS_DIR / "cpu_benchmark_metrics.json",
    encoding="utf-8"
) as file:
    metrics = json.load(file)

# Load the latest DistilBERT training results
with open(
    RESULTS_DIR / "distilbert_metrics.json",
    encoding="utf-8"
) as file:
    distilbert_training = json.load(file)

# Build comparison from actual benchmark results
comparison = [
    {
        "Model": "TF-IDF + Logistic Regression",
        "Accuracy": metrics["tfidf"]["accuracy"],
        "Macro F1": metrics["tfidf"]["macro_f1"],
        "Inference Time (seconds)": metrics["tfidf"]["inference_time_seconds"],
        "Inference (ms/sample)": metrics["tfidf"]["inference_ms_per_sample"],
        "Training Time (seconds)": metrics["tfidf"]["training_time_seconds"],
    },
    {
        "Model": "Fine-tuned DistilBERT",
        "Accuracy": metrics["distilbert"]["accuracy"],
        "Macro F1": metrics["distilbert"]["macro_f1"],
        "Inference Time (seconds)": metrics["distilbert"]["inference_time_seconds"],
        "Inference (ms/sample)": metrics["distilbert"]["inference_ms_per_sample"],
        "Training Time (seconds)": distilbert_training["training_time_seconds"],
    },
]

df = pd.DataFrame(comparison)


# Save JSON
json_path = RESULTS_DIR / "comparison_metrics.json"

with open(json_path, "w", encoding="utf-8") as file:
    json.dump(comparison, file, indent=4)


# Save CSV
csv_path = RESULTS_DIR / "comparison_table.csv"
df.to_csv(csv_path, index=False)


# Display formatted table
display_df = df.copy()

for column in ["Accuracy", "Macro F1"]:
    display_df[column] = display_df[column].map(
        lambda value: f"{value:.2%}"
    )

for column in [
    "Inference Time (seconds)",
    "Inference (ms/sample)",
    "Training Time (seconds)",
]:
    display_df[column] = display_df[column].map(
        lambda value: f"{value:.4f}" if pd.notna(value) else "GPU training time not compared"
    )


fig, ax = plt.subplots(figsize=(15, 4))
ax.axis("off")

table = ax.table(
    cellText=display_df.values,
    colLabels=display_df.columns,
    cellLoc="center",
    loc="center",
)

table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1, 2)

ax.set_title(
    "TF-IDF vs DistilBERT - Same CPU Benchmark",
    fontsize=14,
    pad=20,
)

plt.tight_layout()

table_path = RESULTS_DIR / "comparison_table.png"
plt.savefig(table_path, dpi=300, bbox_inches="tight")
plt.close()


# Accuracy and Macro F1 chart
fig, ax = plt.subplots(figsize=(9, 5))

df.plot(
    x="Model",
    y=["Accuracy", "Macro F1"],
    kind="bar",
    ax=ax,
)

ax.set_title("Model Classification Performance")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.set_xlabel("Model")
ax.legend(loc="lower right")
plt.xticks(rotation=0)
plt.tight_layout()

chart_path = RESULTS_DIR / "comparison_chart.png"
plt.savefig(chart_path, dpi=300, bbox_inches="tight")
plt.close()


print("\nMODEL COMPARISON")
print("=" * 90)
print(display_df.to_string(index=False))

print("\nBenchmark hardware:", metrics["cpu"])
print("Device:", metrics["device"])
print("Test samples:", metrics["test_samples"])

print("\nGenerated files:")
print(json_path)
print(csv_path)
print(table_path)
print(chart_path)

print("\nComparison generated successfully!")
