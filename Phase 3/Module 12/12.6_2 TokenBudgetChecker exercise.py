from transformers import AutoTokenizer


class TokenBudgetChecker:
    def __init__(self, model_name: str, token_limit: int) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.token_limit = token_limit

    def filter(self, texts: list[str]) -> list[dict]:
        remaining = []
        for text in texts:
            count = len(self.tokenizer.encode(text))
            if count <= self.token_limit:
                remaining.append({"text": text, "token_count": count})
        return remaining
