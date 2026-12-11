from transformers import pipeline


def main() -> None:
    generator = pipeline(task="text-generation", model="distilgpt2", device=-1)
    output = generator(
        "The future of AI agents is",
        max_new_tokens=50,
        num_return_sequences=2,
        temperature=0.8,
        do_sample=True,
        pad_token_id=50256,
    )
    for index, sequence in enumerate(output, start=1):
        print(f"Sequence {index}: {sequence['generated_text']}")


if __name__ == "__main__":
    main()
