
"""
Task 4: TF-IDF vs Fine-tuned DistilBERT Comparison

Generates:
- results/comparison_metrics.json
- results/comparison_table.csv
- results/comparison_table.png

Uses the completed experimental results.
Does not retrain either model.
"""

import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Previously measured Task 3 and Task 4 results
comparison = [
    {
        "Model": "TF-IDF + Logistic Regression",
        "Accuracy": 0.8440,
        "Macro F1": 0.8420,
        "Training Time (seconds)": 0.66,
        "Inference Time (seconds)": 0.0388,
    },
    {
        "Model": "DistilBERT Fine-tuned",
        "Accuracy": 0.9149,
        "Macro F1": 0.9125,
        "Training Time (seconds)": 58.08,
        "Inference Time (seconds)": 31.5740,
    },
]


# Create DataFrame
df = pd.DataFrame(comparison)

# Save CSV
csv_path = RESULTS_DIR / "comparison_table.csv"
df.to_csv(csv_path, index=False)

# Save JSON
json_path = RESULTS_DIR / "comparison_metrics.json"
with open(json_path, "w", encoding="utf-8") as file:
    json.dump(comparison, file, indent=4)


# Generate comparison table image
fig, ax = plt.subplots(figsize=(15, 3.5))
ax.axis("off")

display_df = df.copy()
display_df["Accuracy"] = display_df["Accuracy"].map(
    lambda x: f"{x:.2%}"
)
display_df["Macro F1"] = display_df["Macro F1"].map(
    lambda x: f"{x:.2%}"
)
display_df["Training Time (seconds)"] = (
    display_df["Training Time (seconds)"].map(lambda x: f"{x:.2f}")
)
display_df["Inference Time (seconds)"] = (
    display_df["Inference Time (seconds)"].map(lambda x: f"{x:.4f}")
)

table = ax.table(
    cellText=display_df.values,
    colLabels=display_df.columns,
    cellLoc="center",
    loc="center",
)

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 2.0)

ax.set_title(
    "TF-IDF vs Fine-tuned DistilBERT - Model Comparison",
    fontsize=15,
    pad=20,
)

plt.tight_layout()

image_path = RESULTS_DIR / "comparison_table.png"
plt.savefig(image_path, dpi=300, bbox_inches="tight")
plt.close()

print("\nMODEL COMPARISON")
print("=" * 70)
print(df.to_string(index=False))

print("\nGenerated files:")
print(csv_path)
print(json_path)
print(image_path)