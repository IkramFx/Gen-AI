from transformers import pipeline


def main() -> None:
    ner = pipeline(
        task="ner",
        model="dbmdz/bert-large-cased-finetuned-conll03-english",
        aggregation_strategy="simple",
        device=-1,
    )
    text = "Anthropic was founded in San Francisco by Dario Amodei and Daniela Amodei."
    for entity in ner(text):
        print(f"{entity['word']!r:25s} -> {entity['entity_group']} ({entity['score']:.3f})")


if __name__ == "__main__":
    main()
