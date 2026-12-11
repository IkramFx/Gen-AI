from llama_index.embeddings.openai import OpenAIEmbedding


_original_embedding_init = OpenAIEmbedding.__init__


def _compatible_embedding_init(self, *args, model=None, **kwargs):
    if model == "sensenova/sensenova-6.8-flash-lite":
        model = "text-embedding-3-small"
    return _original_embedding_init(self, *args, model=model, **kwargs)


OpenAIEmbedding.__init__ = _compatible_embedding_init
