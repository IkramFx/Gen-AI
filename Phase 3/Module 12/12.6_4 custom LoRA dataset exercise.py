from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


CUSTOM_QA = [
    ("What is RAG?", "RAG combines retrieval with generation."),
    ("What is a vector database?", "A vector database stores embeddings for similarity search."),
    ("What is chunking?", "Chunking splits documents into smaller retrievable pieces."),
    ("What is an embedding?", "An embedding is a numeric vector representing meaning."),
    ("What is semantic search?", "Semantic search finds information by meaning rather than exact keywords."),
] * 4


def main() -> None:
    model_name = "distilgpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)
    peft_model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=32,
        target_modules=["c_attn"],
        lora_dropout=0.1,
        bias="none",
    ))
    dataset = Dataset.from_dict({
        "text": [f"Question: {question} Answer: {answer}" for question, answer in CUSTOM_QA]
    })

    def tokenize(example: dict) -> dict:
        encoded = tokenizer(
            example["text"],
            truncation=True,
            padding="max_length",
            max_length=128,
        )
        encoded["labels"] = encoded["input_ids"].copy()
        return encoded

    tokenized = dataset.map(tokenize, batched=True)
    trainer = Trainer(
        model=peft_model,
        args=TrainingArguments(
            output_dir="./custom-lora-output",
            per_device_train_batch_size=2,
            num_train_epochs=1,
            save_strategy="no",
            report_to=[],
        ),
        train_dataset=tokenized,
    )
    trainer.train()
    peft_model.save_pretrained("./custom-lora-adapters")

    inputs = tokenizer("Question: What is RAG? Answer:", return_tensors="pt")
    output = peft_model.generate(**inputs, max_new_tokens=30, pad_token_id=tokenizer.eos_token_id)
    print(tokenizer.decode(output[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
