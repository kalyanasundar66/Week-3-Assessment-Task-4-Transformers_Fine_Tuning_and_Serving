
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


MODEL_PATH = Path("models/distilbert_finetuned")


def main():
    print("=" * 60)
    print("TESTING FINE-TUNED DISTILBERT MODEL")
    print("=" * 60)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model folder not found: {MODEL_PATH}")

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

    print("Loading fine-tuned model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH)
    )

    model.eval()

    print("\nModel loaded successfully!")
    print("Number of labels:", model.config.num_labels)
    print("Label mapping:", model.config.id2label)

    test_sentences = [
        "I really enjoyed this experience.",
        "The service was very disappointing."
    ]

    print("\nPREDICTIONS")
    print("-" * 60)

    for sentence in test_sentences:
        inputs = tokenizer(
    sentence,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=128,
    return_token_type_ids=False
)

        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=1)

        predicted_id = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_id].item()

        label = model.config.id2label[predicted_id]

        print("\nText:", sentence)
        print("Predicted label:", label)
        print(f"Confidence: {confidence:.4f}")

    print("\nModel testing completed!")


if __name__ == "__main__":
    main()
