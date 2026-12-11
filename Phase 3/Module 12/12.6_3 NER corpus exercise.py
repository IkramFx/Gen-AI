from transformers import pipeline


def extract_entities_from_corpus(texts: list[str]) -> dict:
    ner = pipeline(
        task="ner",
        model="dbmdz/bert-large-cased-finetuned-conll03-english",
        aggregation_strategy="simple",
        device=-1,
    )
    grouped = {"PERSON": set(), "ORG": set(), "LOC": set()}
    for text in texts:
        for entity in ner(text):
            entity_type = entity["entity_group"]
            if entity_type in grouped:
                grouped[entity_type].add(entity["word"])
    return {entity_type: sorted(values) for entity_type, values in grouped.items()}
