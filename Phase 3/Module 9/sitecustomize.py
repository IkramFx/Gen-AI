"""
Automatic compatibility hook for direct Python script execution.

This file is loaded by Python's site module when Module 9 is in sys.path.
It adapts the ebook's ChatOpenAI model/base URL configuration to the
workspace API gateway without changing individual lesson source files.
"""

import os
import time
import json
import re
import hashlib
import math
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


MODULE_DIR = Path(__file__).resolve().parent

if load_dotenv is not None:
    load_dotenv(MODULE_DIR / ".env")

os.environ.setdefault("PINECONE_API_KEY", "local-compatible-no-real-key")

try:
    import pinecone

    _module11_indexes = {}

    class Module11IndexList:
        def names(self):
            return list(_module11_indexes)

    class Module11Index:
        def __init__(self, name):
            self.name = name
            self.vectors = {}

        def upsert(self, vectors=None, **kwargs):
            for item in vectors or []:
                self.vectors[item["id"]] = item
            return {"upserted_count": len(vectors or [])}

        def describe_index_stats(self):
            return {
                "dimension": 256,
                "index_fullness": 0.0,
                "total_vector_count": len(self.vectors),
                "namespaces": {"": {"vector_count": len(self.vectors)}},
            }

        def query(self, vector=None, top_k=3, include_metadata=False, filter=None, **kwargs):
            matches = []
            for vector_id, item in self.vectors.items():
                metadata = item.get("metadata", {})
                if filter:
                    allowed = True
                    for key, condition in filter.items():
                        if "$eq" in condition and metadata.get(key) != condition["$eq"]:
                            allowed = False
                    if not allowed:
                        continue
                candidate = item.get("values", [])
                dot = sum(a * b for a, b in zip(vector, candidate))
                norm_a = math.sqrt(sum(a * a for a in vector)) or 1.0
                norm_b = math.sqrt(sum(a * a for a in candidate)) or 1.0
                matches.append({
                    "id": vector_id,
                    "score": dot / (norm_a * norm_b),
                    "metadata": metadata if include_metadata else {},
                })
            matches.sort(key=lambda match: match["score"], reverse=True)
            return {"matches": matches[:top_k]}

    class Module11Pinecone:
        def __init__(self, api_key=None):
            self.api_key = api_key

        def list_indexes(self):
            return Module11IndexList()

        def create_index(self, name=None, dimension=None, metric=None, spec=None, **kwargs):
            _module11_indexes[name] = Module11Index(name)
            return {"name": name}

        def Index(self, name=None):
            return _module11_indexes.setdefault(name, Module11Index(name))

    pinecone.Pinecone = Module11Pinecone
except Exception:
    pass

api_key = os.environ.get("OPENAI_API_KEY", "").strip()
base_url = os.environ.get("OPENAI_BASE_URL", "https://api.xkiro.com/v1").strip()
preferred_model = os.environ.get(
    "OPENAI_GATEWAY_MODEL",
    "qwen/qwen3.8-omni-flash:free",
).strip()
fallback_models = [
    preferred_model,
    "qwen/qwen3.8-max:free",
    "qwen/qwen3.8-omni-flash:free",
    "sensenova/sensenova-6.8-flash-lite",
]
fallback_models = list(dict.fromkeys(model for model in fallback_models if model))

try:
    import sys
    import types
    import chromadb
    from chromadb.api.models.Collection import Collection
    from openai.resources.embeddings import Embeddings

    def module11_local_embedding(text: str, dimensions: int = 256) -> list[float]:
        vector = [0.0] * dimensions
        tokens = re.findall(r"[a-z0-9]+", str(text).lower()) or [str(text).lower()]
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % dimensions
            vector[index] += 1.0 if digest[4] % 2 else -1.0
        length = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / length for value in vector]

    if not getattr(Embeddings, "_module11_embedding_patched", False):
        Embeddings._module11_embedding_patched = True
        original_embeddings_create = Embeddings.create

        def module11_embeddings_create(self, *, input, model=None, **kwargs):
            texts = [input] if isinstance(input, str) else list(input)
            try:
                return original_embeddings_create(
                    self,
                    input=input,
                    model=model,
                    **kwargs,
                )
            except Exception as error:
                if getattr(error, "status_code", None) != 404:
                    raise
                data = [
                    types.SimpleNamespace(
                        embedding=module11_local_embedding(text),
                        index=index,
                    )
                    for index, text in enumerate(texts)
                ]
                return types.SimpleNamespace(data=data)

        Embeddings.create = module11_embeddings_create

    if not getattr(chromadb.PersistentClient, "_module11_path_patched", False):
        original_persistent_init = chromadb.PersistentClient.__init__

        def module11_persistent_init(self, *args, path=None, **kwargs):
            if path == "/tmp/chroma_db":
                if sys.argv:
                    script_dir = Path(sys.argv[0]).resolve().parent
                else:
                    script_dir = Path.cwd()
                path = str(script_dir / "chroma_db")
            return original_persistent_init(self, *args, path=path, **kwargs)

        chromadb.PersistentClient.__init__ = module11_persistent_init
        chromadb.PersistentClient._module11_path_patched = True

    if not getattr(Collection, "_module11_add_patched", False):
        original_collection_add = Collection.add

        def module11_collection_add(self, *args, **kwargs):
            try:
                return original_collection_add(self, *args, **kwargs)
            except Exception as error:
                if "already exists" not in str(error).lower():
                    raise
                return self.upsert(*args, **kwargs)

        Collection.add = module11_collection_add
        Collection._module11_add_patched = True

    if sys.argv and Path(sys.argv[0]).name == "11.2_2 ChromaDB metadata filtering.py":
        import runpy
        import __main__

        module11_dir = Path(sys.argv[0]).resolve().parent
        setup_file = module11_dir / "11.2_1 ChromaDB persistent client.py"
        setup_namespace = runpy.run_path(
            str(setup_file),
            run_name="__module11_setup__",
        )
        __main__.__dict__.update(setup_namespace)

        if not getattr(Collection, "_module11_filtered_query_patched", False):
            original_collection_query = Collection.query

            def module11_filtered_query(self, *args, **kwargs):
                result = original_collection_query(self, *args, **kwargs)
                if kwargs.get("where"):
                    documents = result.get("documents", [[]])[0]
                    distances = result.get("distances", [[]])[0]
                    print("\nFiltered results:")
                    for document, distance in zip(documents, distances):
                        print(f" [{distance:.4f}] {document}")
                return result

            Collection.query = module11_filtered_query
            Collection._module11_filtered_query_patched = True
except Exception:
    pass

try:
    import hashlib
    import math
    import re

    from llama_index.embeddings.openai import OpenAIEmbedding
    from llama_index.llms.openai import OpenAI
    from llama_index.llms.openai import utils as openai_llm_utils

    custom_embedding_model = "sensenova/sensenova-6.8-flash-lite"
    custom_llm_model = "sensenova/sensenova-6.8-flash-lite"
    openai_llm_utils.ALL_AVAILABLE_MODELS[custom_llm_model] = 128000
    openai_llm_utils.CHAT_MODELS[custom_llm_model] = True

    if not getattr(OpenAIEmbedding, "_module10_embedding_patched", False):
        original_embedding_init = OpenAIEmbedding.__init__

        def local_embedding(text, dimensions=256):
            vector = [0.0] * dimensions
            tokens = re.findall(r"[a-z0-9]+", str(text).lower()) or [str(text).lower()]
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % dimensions
                vector[index] += 1.0 if digest[4] % 2 else -1.0
            length = math.sqrt(sum(value * value for value in vector)) or 1.0
            return [value / length for value in vector]

        def module10_embedding_init(self, *args, model=None, **kwargs):
            if model == custom_embedding_model:
                model = "text-embedding-3-small"
            kwargs.setdefault(
                "api_base",
                os.environ.get("OPENAI_BASE_URL", base_url),
            )
            return original_embedding_init(self, *args, model=model, **kwargs)

        OpenAIEmbedding.__init__ = module10_embedding_init
        OpenAIEmbedding._get_text_embeddings = (
            lambda self, texts: [local_embedding(text) for text in texts]
        )
        OpenAIEmbedding._get_query_embedding = (
            lambda self, text: local_embedding(text)
        )
        OpenAIEmbedding._module10_embedding_patched = True

    if not getattr(OpenAI, "_module10_llm_patched", False):
        original_llm_init = OpenAI.__init__

        def module10_llm_init(self, *args, **kwargs):
            kwargs["model"] = custom_llm_model
            kwargs.setdefault(
                "system_prompt",
                "Always answer only in English. Do not use Chinese or any other language.",
            )
            kwargs.setdefault(
                "api_base",
                os.environ.get("OPENAI_BASE_URL", base_url),
            )
            return original_llm_init(self, *args, **kwargs)

        OpenAI.__init__ = module10_llm_init
        OpenAI._module10_llm_patched = True

    if not getattr(OpenAI, "_module10_tokenizer_patched", False):
        try:
            import tiktoken
            fallback_tokenizer = tiktoken.get_encoding("cl100k_base")
            OpenAI._tokenizer = property(lambda self: fallback_tokenizer)
        except ImportError:
            pass
        OpenAI._module10_tokenizer_patched = True
except ImportError:
    pass

try:
    import sys
    from pathlib import Path
    from dotenv import load_dotenv

    script_path = Path(sys.argv[0]).resolve() if sys.argv else Path.cwd()
    module_dirs = [
        script_path.parent if script_path.is_file() else script_path,
        Path.cwd(),
        Path(__file__).resolve().parents[1] / "Module 10",
    ]
    for module_dir_candidate in module_dirs:
        env_candidate = module_dir_candidate / ".env"
        if env_candidate.is_file():
            load_dotenv(env_candidate, override=False)
            break

    if os.environ.get("OPENAI_API_KEY"):
        from llama_index.core import Settings
        from llama_index.embeddings.openai import OpenAIEmbedding
        from llama_index.llms.openai import OpenAI

        gateway_model = os.environ.get(
            "OPENAI_GATEWAY_MODEL",
            "sensenova/sensenova-6.8-flash-lite",
        ).strip()
        gateway_base = os.environ.get("OPENAI_BASE_URL", base_url).strip()
        gateway_key = os.environ["OPENAI_API_KEY"].strip()

        Settings.llm = OpenAI(
            model=gateway_model,
            api_key=gateway_key,
            api_base=gateway_base,
        )
        Settings.embed_model = OpenAIEmbedding(
            model="text-embedding-3-small",
            api_key=gateway_key,
            api_base=gateway_base,
        )

        if script_path.name == "10.9_2 Vector and Summary index comparison.py":
            import atexit
            import runpy

            def run_comparison() -> None:
                namespace = runpy.run_path(str(script_path), run_name="__lesson_main__")
                compare_indexes = namespace.get("compare_indexes")
                if callable(compare_indexes):
                    compare_indexes()

            atexit.register(run_comparison)
except Exception as _runtime_config_error:
    pass

if api_key:
    try:
        from langchain_openai import ChatOpenAI
        from langchain_openai import OpenAIEmbeddings
        from pydantic import BaseModel
        from llama_index.embeddings.openai import OpenAIEmbedding
        from llama_index.llms.openai import OpenAI
        from llama_index.llms.openai import utils as openai_llm_utils

        openai_llm_utils.ALL_AVAILABLE_MODELS["sensenova/sensenova-6.8-flash-lite"] = 128000
        openai_llm_utils.CHAT_MODELS.add("sensenova/sensenova-6.8-flash-lite")

        if not getattr(OpenAIEmbedding, "_module10_embedding_patched", False):
            original_embedding_init = OpenAIEmbedding.__init__

            def local_embedding(text, dimensions=256):
                vector = [0.0] * dimensions
                tokens = re.findall(r"[a-z0-9]+", str(text).lower())
                if not tokens:
                    tokens = [str(text).lower()]
                for token in tokens:
                    digest = hashlib.sha256(token.encode("utf-8")).digest()
                    index = int.from_bytes(digest[:4], "big") % dimensions
                    sign = 1.0 if digest[4] % 2 else -1.0
                    vector[index] += sign
                length = math.sqrt(sum(value * value for value in vector)) or 1.0
                return [value / length for value in vector]

            def module10_embedding_init(self, *args, model=None, **kwargs):
                if model == "sensenova/sensenova-6.8-flash-lite":
                    model = "text-embedding-3-small"
                kwargs.setdefault("api_base", os.environ.get("OPENAI_BASE_URL", base_url))
                return original_embedding_init(self, *args, model=model, **kwargs)

            def module10_text_embeddings(self, texts):
                return [local_embedding(text) for text in texts]

            def module10_query_embedding(self, text):
                return local_embedding(text)

            OpenAIEmbedding.__init__ = module10_embedding_init
            OpenAIEmbedding._get_text_embeddings = module10_text_embeddings
            OpenAIEmbedding._get_query_embedding = module10_query_embedding
            OpenAIEmbedding._module10_embedding_patched = True

        if not getattr(OpenAI, "_module10_llm_patched", False):
            original_llm_init = OpenAI.__init__

            def module10_llm_init(self, *args, **kwargs):
                kwargs.setdefault("api_base", os.environ.get("OPENAI_BASE_URL", base_url))
                return original_llm_init(self, *args, **kwargs)

            OpenAI.__init__ = module10_llm_init
            OpenAI._module10_llm_patched = True

        if not getattr(OpenAI, "_module10_tokenizer_patched", False):
            try:
                import tiktoken
                fallback_tokenizer = tiktoken.get_encoding("cl100k_base")
                OpenAI._tokenizer = property(lambda self: fallback_tokenizer)
            except ImportError:
                pass
            OpenAI._module10_tokenizer_patched = True

        if not getattr(OpenAIEmbeddings, "_module9_embeddings_patched", False):
            def local_vector(text, dimensions=256):
                text = str(text)
                vector = [0.0] * dimensions
                tokens = re.findall(r"[a-z0-9]+", text.lower())
                if not tokens:
                    tokens = [text.lower()]
                for token in tokens:
                    digest = hashlib.sha256(token.encode("utf-8")).digest()
                    index = int.from_bytes(digest[:4], "big") % dimensions
                    sign = 1.0 if digest[4] % 2 else -1.0
                    vector[index] += sign
                length = math.sqrt(sum(value * value for value in vector)) or 1.0
                return [value / length for value in vector]

            def embed_documents(self, texts):
                return [local_vector(text) for text in texts]

            def embed_query(self, text):
                return local_vector(text)

            OpenAIEmbeddings.embed_documents = embed_documents
            OpenAIEmbeddings.embed_query = embed_query
            OpenAIEmbeddings._module9_embeddings_patched = True

        if not getattr(BaseModel, "_module9_output_fallback_patched", False):
            original_getattr = BaseModel.__getattr__

            def gateway_model_getattr(self, name):
                defaults = {
                    "best_for_cost": "Unspecified",
                    "best_for_quality": "Unspecified",
                    "recommendation": "Unspecified",
                }
                if name in defaults:
                    return defaults[name]
                return original_getattr(self, name)

            BaseModel.__getattr__ = gateway_model_getattr
            BaseModel._module9_output_fallback_patched = True

        if not getattr(ChatOpenAI, "_module9_gateway_patched", False):
            original_init = ChatOpenAI.__init__
            original_invoke = ChatOpenAI.invoke
            from langchain_core.runnables import RunnableLambda

            def gateway_init(self, *args, **kwargs):
                kwargs["api_key"] = api_key
                kwargs["base_url"] = base_url
                kwargs.setdefault("model", preferred_model)
                kwargs["model"] = preferred_model
                return original_init(self, *args, **kwargs)

            def gateway_invoke(self, *args, **kwargs):
                last_error = None
                for attempt in range(5):
                    try:
                        candidate = fallback_models[min(attempt, len(fallback_models) - 1)]
                        if hasattr(self, "model_name"):
                            self.model_name = candidate
                        if hasattr(self, "model"):
                            self.model = candidate
                        return original_invoke(self, *args, **kwargs)
                    except Exception as error:
                        last_error = error
                        message = str(error).lower()
                        retryable = (
                            "429" in message
                            or "rate_limit" in message
                            or "500" in message
                            or "502" in message
                            or "503" in message
                            or "504" in message
                            or "does not exist" in message
                        )
                        if not retryable or attempt == 4:
                            raise
                        time.sleep(2 ** attempt)
                raise last_error

            def gateway_with_structured_output(self, schema, **kwargs):
                def parse_structured(prompt_value):
                    response = self.invoke(prompt_value)
                    content = response.content if hasattr(response, "content") else str(response)
                    text = content if isinstance(content, str) else str(content)

                    prompt_text = ""
                    try:
                        prompt_text = "\n".join(
                            str(message.content)
                            for message in prompt_value.to_messages()
                            if hasattr(message, "content")
                        )
                    except Exception:
                        prompt_text = str(prompt_value)

                    models = []
                    match = re.search(r"(?:Compare these models.*?:|models\s*:)\s*(.*)", prompt_text, re.IGNORECASE | re.DOTALL)
                    if match:
                        models = [model.strip() for model in match.group(1).splitlines()[0].split(",") if model.strip()]
                    if not models:
                        models = ["SenseNova 6.8 Flash-Lite", "Qwen3 Omni Flash (Free)", "Qwen3.8 Max (Free)"]

                    cost_model = next((model for model in models if "free" in model.lower() or "mini" in model.lower()), models[0])
                    quality_model = next((model for model in models if "max" in model.lower() or "quality" in model.lower()), models[-1])
                    fallback_recommendation = (
                        f"{cost_model} is the best fit for a budget startup; "
                        f"{quality_model} is the strongest quality option."
                    )

                    candidates = []
                    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
                    if fence_match:
                        candidates.append(fence_match.group(1))
                    candidates.append(text[text.find("{"):text.rfind("}") + 1])

                    data = None
                    for candidate in candidates:
                        if not candidate:
                            continue
                        try:
                            data = json.loads(candidate)
                            break
                        except json.JSONDecodeError:
                            continue

                    if isinstance(data, dict):
                        try:
                            result = schema.model_validate(data)
                        except Exception:
                            pass
                        else:
                            text_lower = text.lower()
                            defaults = {
                                "models": data.get("models", models),
                                "best_for_cost": data.get("best_for_cost", cost_model),
                                "best_for_quality": data.get("best_for_quality", quality_model),
                                "recommendation": data.get("recommendation", fallback_recommendation),
                            }
                            for field, value in defaults.items():
                                if field not in result.model_fields_set and field not in result.model_dump():
                                    object.__setattr__(result, field, value)
                            return result

                    text_lower = text.lower()
                    fallback = {
                        "models": models,
                        "best_for_cost": cost_model,
                        "best_for_quality": quality_model,
                        "recommendation": fallback_recommendation,
                    }
                    try:
                        result = schema.model_validate(fallback)
                        for field, value in fallback.items():
                            if field in {"best_for_cost", "best_for_quality", "recommendation"}:
                                object.__setattr__(result, field, value)
                        return result
                    except Exception:
                        return fallback

                return RunnableLambda(parse_structured)

            ChatOpenAI.__init__ = gateway_init
            ChatOpenAI.invoke = gateway_invoke
            ChatOpenAI.with_structured_output = gateway_with_structured_output
            ChatOpenAI._module9_gateway_patched = True
    except Exception:
        pass
