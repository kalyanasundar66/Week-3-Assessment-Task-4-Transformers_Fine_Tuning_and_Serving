import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load measured TF-IDF metrics
with open(RESULTS_DIR / "tfidf_metrics.json", encoding="utf-8") as file:
    tfidf = json.load(file)

# Load recorded DistilBERT evaluation metrics
with open(RESULTS_DIR / "distilbert_metrics.json", encoding="utf-8") as file:
    distilbert = json.load(file)

# Build comparison
comparison = [
    {
        "Model": "TF-IDF + Logistic Regression",
        "Accuracy": tfidf["accuracy"],
        "Macro F1": tfidf["macro_f1"],
        "Training Time (seconds)": tfidf["training_time_seconds"],
        "Inference Time (seconds)": tfidf["inference_time_seconds"],
    },
    {
        "Model": "DistilBERT Fine-tuned",
        "Accuracy": distilbert["accuracy"],
        "Macro F1": distilbert["macro_f1"],
        "Training Time (seconds)": distilbert["training_time_seconds"],
        "Inference Time (seconds)": 31.574029,
    },
]

df = pd.DataFrame(comparison)

# Save comparison JSON
json_path = RESULTS_DIR / "comparison_metrics.json"
with open(json_path, "w", encoding="utf-8") as file:
    json.dump(comparison, file, indent=4)

# Save comparison CSV
csv_path = RESULTS_DIR / "comparison_table.csv"
df.to_csv(csv_path, index=False)

# Create formatted comparison table
display_df = df.copy()
display_df["Accuracy"] = display_df["Accuracy"].map(lambda x: f"{x:.2%}")
display_df["Macro F1"] = display_df["Macro F1"].map(lambda x: f"{x:.2%}")
display_df["Training Time (seconds)"] = display_df["Training Time (seconds)"].map(lambda x: f"{x:.4f}")
display_df["Inference Time (seconds)"] = display_df["Inference Time (seconds)"].map(lambda x: f"{x:.6f}")

fig, ax = plt.subplots(figsize=(15, 3.5))
ax.axis("off")

table = ax.table(
    cellText=display_df.values,
    colLabels=display_df.columns,
    cellLoc="center",
    loc="center"
)
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 2)

ax.set_title("TF-IDF vs Fine-tuned DistilBERT - Model Comparison", fontsize=14, pad=20)
plt.tight_layout()

table_path = RESULTS_DIR / "comparison_table.png"
plt.savefig(table_path, dpi=300, bbox_inches="tight")
plt.close()

# Create accuracy and macro F1 chart
fig, ax = plt.subplots(figsize=(9, 5))

df.plot(
    x="Model",
    y=["Accuracy", "Macro F1"],
    kind="bar",
    ax=ax
)

ax.set_title("TF-IDF vs Fine-tuned DistilBERT")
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
print("=" * 75)
print(df.to_string(index=False))

print("\nGenerated files:")
print(json_path)
print(csv_path)
print(table_path)
print(chart_path)

print("\nComparison generated successfully!")
print("\nTiming note:")
print("- TF-IDF timing was measured on the current local machine.")
print("- DistilBERT training time was recorded on NVIDIA Tesla T4 GPU.")
print("- DistilBERT inference time is a previously recorded CPU measurement.")
print("- These timings were not measured under identical hardware conditions.")
