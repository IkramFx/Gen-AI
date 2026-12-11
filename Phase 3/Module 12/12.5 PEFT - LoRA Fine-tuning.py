from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


def main() -> None:
    model_name = "distilgpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)

    peft_model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=32,
            target_modules=["c_attn"],
            lora_dropout=0.1,
            bias="none",
        ),
    )
    peft_model.print_trainable_parameters()
    dataset = Dataset.from_dict({
        "text": [
            "Question: What is RAG? Answer: Retrieval-Augmented Generation combines retrieval and generation.",
            "Question: What is LoRA? Answer: LoRA adds trainable low-rank matrices for efficient fine-tuning.",
        ]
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
    arguments = TrainingArguments(
        output_dir="./lora-output",
        per_device_train_batch_size=2,
        num_train_epochs=1,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
    )
    trainer = Trainer(model=peft_model, args=arguments, train_dataset=tokenized)
    trainer.train()
    peft_model.save_pretrained("./lora-adapters")
    print("LoRA adapter saved to ./lora-adapters")


if __name__ == "__main__":
    main()
