from transformers import pipeline


def main() -> None:
    classifier = pipeline(
        task="text-classification",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device=-1,
    )
    texts = [
        "This LLM API is incredibly fast and easy to use.",
        "The documentation is confusing and the latency is terrible.",
        "The model works fine for most tasks.",
    ]
    for text, result in zip(texts, classifier(texts)):
        print(f"[{result['label']} | {result['score']:.3f}] {text[:60]}")


if __name__ == "__main__":
    main()
