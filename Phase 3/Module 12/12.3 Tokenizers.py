from transformers import AutoTokenizer


def count_tokens(text: str, model_name: str = "gpt2") -> int:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return len(tokenizer.encode(text))


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    text = "Retrieval-Augmented Generation (RAG) combines search with LLMs."
    tokens = tokenizer.encode(text)
    print(f"Token count: {len(tokens)}")
    print(f"Token IDs: {tokens}")
    print("Decoded:", tokenizer.decode(tokens))
    print("Tokens:", tokenizer.convert_ids_to_tokens(tokens))
    batch = tokenizer(
        ["What is RAG?", "Explain vector databases in detail."],
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    print("Batch input_ids shape:", batch["input_ids"].shape)
    print("Attention mask shape:", batch["attention_mask"].shape)
    print("500-word prompt token count:", count_tokens("Summarise the following document: " + "word " * 500))


if __name__ == "__main__":
    main()
