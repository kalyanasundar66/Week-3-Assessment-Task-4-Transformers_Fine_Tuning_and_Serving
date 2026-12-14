
"""
Week 3 - Task 4
Hugging Face Pipeline Demonstration

Demonstrates:
1. Sentiment Analysis on 3 sentences
2. Named Entity Recognition (NER) on 3 sentences
"""

from transformers import pipeline


def sentiment_analysis_demo():

    print("\n" + "=" * 65)
    print("SENTIMENT ANALYSIS PIPELINE")
    print("=" * 65)

    # Load pretrained sentiment analysis pipeline
    print("\nLoading sentiment analysis model...")

    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )

    print("Sentiment model loaded successfully!")

    sentences = [
        "I really enjoyed learning about transformers and NLP.",
        "The movie was boring and I did not like it.",
        "The new technology is amazing and very useful."
    ]

    print("\nSENTIMENT RESULTS")
    print("-" * 65)

    for sentence in sentences:

        result = sentiment_pipeline(sentence)

        print("\nSentence:", sentence)
        print("Predicted Sentiment:", result[0]["label"])
        print("Confidence:", round(result[0]["score"], 4))


def ner_demo():

    print("\n" + "=" * 65)
    print("NAMED ENTITY RECOGNITION (NER) PIPELINE")
    print("=" * 65)

    # Load pretrained NER pipeline
    print("\nLoading NER model...")

    ner_pipeline = pipeline(
        "ner",
        model="dslim/bert-base-NER",
        aggregation_strategy="simple"
    )

    print("NER model loaded successfully!")

    sentences = [
        "Sundar works at Google in California.",
        "Barack Obama visited Microsoft in Seattle.",
        "Microsoft was founded by Bill Gates and Paul Allen."
    ]

    print("\nNER RESULTS")
    print("-" * 65)

    for sentence in sentences:

        entities = ner_pipeline(sentence)

        print("\nSentence:", sentence)

        if entities:

            for entity in entities:

                print(
                    "Entity:", entity["word"],
                    "| Type:", entity["entity_group"],
                    "| Confidence:", round(entity["score"], 4)
                )

        else:
            print("No named entities detected.")


def main():

    print("=" * 65)
    print("HUGGING FACE PIPELINE DEMONSTRATION")
    print("=" * 65)

    sentiment_analysis_demo()

    ner_demo()

    print("\n" + "=" * 65)
    print("ALL PIPELINE DEMONSTRATIONS COMPLETED!")
    print("=" * 65)


if __name__ == "__main__":
    main()
