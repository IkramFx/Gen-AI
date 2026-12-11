from transformers import pipeline


def main() -> None:
    summariser = pipeline(
        task="summarization",
        model="facebook/bart-large-cnn",
        device=-1,
    )
    article = """
    Large language models have fundamentally changed how software is built.
    Developers now use AI APIs for generation, summarisation, extraction, and reasoning.
    These capabilities previously required specialised systems or significant manual effort.
    """
    summary = summariser(article, max_length=60, min_length=20, do_sample=False)
    print(summary[0]["summary_text"])


if __name__ == "__main__":
    main()
