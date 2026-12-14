
"""
Week 3 - Task 4
DistilBERT Tokenizer Demonstration

Shows tokens, input IDs and attention masks
for two example sentences.
"""

from transformers import AutoTokenizer


MODEL_NAME = "distilbert-base-uncased"


def demonstrate_tokenizer():

    print("=" * 65)
    print("DISTILBERT TOKENIZER DEMONSTRATION")
    print("=" * 65)

    # Load pretrained DistilBERT tokenizer
    print("\nLoading DistilBERT tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Tokenizer loaded successfully!")

    # Two example sentences
    sentences = [
        "Transformers are powerful models for natural language processing.",
        "I am learning how to fine-tune DistilBERT for text classification."
    ]

    # Tokenize both sentences
    encoded = tokenizer(
        sentences,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    print("\nTOKENIZER OUTPUT")
    print("-" * 65)

    for index, sentence in enumerate(sentences):

        print(f"\nSentence {index + 1}:")
        print(sentence)

        # Convert input IDs back into readable tokens
        tokens = tokenizer.convert_ids_to_tokens(
            encoded["input_ids"][index]
        )

        print("\nTokens:")
        print(tokens)

        print("\nInput IDs:")
        print(encoded["input_ids"][index].tolist())

        print("\nAttention Mask:")
        print(encoded["attention_mask"][index].tolist())

    print("\nBATCH INFORMATION")
    print("-" * 65)

    print("Input IDs Shape:", encoded["input_ids"].shape)
    print("Attention Mask Shape:", encoded["attention_mask"].shape)

    print("\nTokenizer demonstration completed!")


if __name__ == "__main__":
    demonstrate_tokenizer()
