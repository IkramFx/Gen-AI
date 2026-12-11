import os
import runpy
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_FILE = SCRIPT_DIR / "9.2 chat model.py"

load_dotenv(SCRIPT_DIR / ".env")

anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

import langchain_anthropic
import langchain_openai

if openai_key.startswith("sk-xt-"):
    original_openai_init = langchain_openai.ChatOpenAI.__init__

    def xkiro_openai_init(self, *args, **kwargs):
        kwargs["base_url"] = "https://api.xkiro.com/v1"
        kwargs["api_key"] = openai_key
        kwargs["model"] = "qwen/qwen3.8-omni-flash:free"
        return original_openai_init(self, *args, **kwargs)

    langchain_openai.ChatOpenAI.__init__ = xkiro_openai_init

if anthropic_key.startswith("sk-xt-"):
    original_anthropic_init = langchain_anthropic.ChatAnthropic.__init__

    def xkiro_anthropic_init(self, *args, **kwargs):
        kwargs["base_url"] = "https://api.xkiro.com"
        kwargs["api_key"] = anthropic_key
        kwargs["model"] = "sensenova/sensenova-6.8-flash-lite"
        original_anthropic_init(self, *args, **kwargs)

    langchain_anthropic.ChatAnthropic.__init__ = xkiro_anthropic_init

    def text_content(value):
        if isinstance(value, str):
            return value
        if not isinstance(value, list):
            return str(value)

        parts = []
        for block in value:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                block_type = block.get("type")
                if block_type in ("text", "output_text"):
                    parts.append(block.get("text") or block.get("content") or "")
                elif "content" in block and block_type not in ("thinking", "reasoning"):
                    parts.append(str(block["content"]))
        return "".join(parts)

    def normalize_result(result):
        if hasattr(result, "content") and isinstance(result.content, list):
            text = text_content(result.content)
            if hasattr(result, "model_copy"):
                return result.model_copy(update={"content": text})
        return result

    original_invoke = langchain_anthropic.ChatAnthropic.invoke
    original_stream = langchain_anthropic.ChatAnthropic.stream

    def normalized_invoke(self, messages, *args, **kwargs):
        last_error = None
        for attempt in range(4):
            try:
                return normalize_result(original_invoke(self, messages, *args, **kwargs))
            except Exception as exc:
                last_error = exc
                if "409" not in str(exc) and "duplicate request" not in str(exc).lower():
                    raise
                if attempt < 3:
                    time.sleep(2 ** attempt)
        raise last_error

    def normalized_stream(self, messages, *args, **kwargs):
        for chunk in original_stream(self, messages, *args, **kwargs):
            yield normalize_result(chunk)

    def normalized_batch(self, inputs, *args, **kwargs):
        results = []
        for messages in inputs:
            results.append(normalized_invoke(self, messages, *args, **kwargs))
            time.sleep(1)
        return results

    langchain_anthropic.ChatAnthropic.invoke = normalized_invoke
    langchain_anthropic.ChatAnthropic.stream = normalized_stream
    langchain_anthropic.ChatAnthropic.batch = normalized_batch

runpy.run_path(str(SOURCE_FILE), run_name="__main__")
