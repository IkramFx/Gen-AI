import time
from transformers import pipeline


class ModelBenchmark:
    def __init__(self, model_names: list[str]) -> None:
        self.model_names = model_names
        self.results: dict[str, dict] = {}

    def run(self, prompts: list[str]) -> dict:
        for model_name in self.model_names:
            generator = pipeline("text-generation", model=model_name, device=-1)
            start = time.perf_counter()
            outputs = generator(prompts, max_new_tokens=30)
            elapsed = time.perf_counter() - start
            text_outputs = [
                output[0]["generated_text"] if isinstance(output, list) else output["generated_text"]
                for output in outputs
            ]
            self.results[model_name] = {
                "latency_seconds": round(elapsed, 3),
                "average_output_length": round(sum(map(len, text_outputs)) / len(text_outputs), 1),
            }
        return self.results
