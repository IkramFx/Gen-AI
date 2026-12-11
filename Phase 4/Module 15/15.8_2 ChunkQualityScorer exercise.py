"""Module 15 Exercise 2: ChunkQualityScorer."""

import re
from dataclasses import dataclass


@dataclass
class ChunkScore:
    text: str
    avg_sentence_len: float
    vocab_richness: float
    ends_mid_sentence: bool
    quality_score: float


class ChunkQualityScorer:
    """Rate chunks on sentence length, vocabulary richness, and boundary completeness."""

    def score(self, text: str) -> ChunkScore:
        clean = text.strip()
        words = re.findall(r"\b\w+\b", clean.lower())
        sentences = [s.strip() for s in re.split(r"[.!?]+", clean) if s.strip()]
        avg_sent_len = len(words) / max(1, len(sentences))
        vocab_richness = len(set(words)) / max(1, len(words))
        ends_mid = not clean.endswith((".", "!", "?", '"', "'"))

        # Normalize to [0, 1]
        len_score = 1.0 if 8 <= avg_sent_len <= 28 else max(0.2, 1.0 - abs(avg_sent_len - 18) / 40.0)
        boundary_score = 0.0 if ends_mid else 1.0
        quality = round(0.4 * len_score + 0.4 * vocab_richness + 0.2 * boundary_score, 4)

        return ChunkScore(
            text=clean,
            avg_sentence_len=round(avg_sent_len, 2),
            vocab_richness=round(vocab_richness, 3),
            ends_mid_sentence=ends_mid,
            quality_score=quality,
        )

    def filter_chunks(self, chunks: list[str], threshold: float = 0.55) -> tuple[list[ChunkScore], list[ChunkScore]]:
        scored = [self.score(c) for c in chunks]
        kept = [s for s in scored if s.quality_score >= threshold]
        dropped = [s for s in scored if s.quality_score < threshold]
        return kept, dropped


if __name__ == "__main__":
    sample_chunks = [
        "Retrieval-Augmented Generation grounds LLM responses in external documents. It reduces hallucinations significantly.",
        "the the the the the",
        "Vector databases store high-dimensional embeddings and support fast approximate nearest-neighbour search across",
        "Chunk overlap of 10 to 15 percent preserves context across adjacent splits. Smaller chunks improve precision.",
    ]
    scorer = ChunkQualityScorer()
    kept, dropped = scorer.filter_chunks(sample_chunks, threshold=0.55)
    print(f"Kept {len(kept)}/{len(sample_chunks)} chunks (threshold=0.55):")
    for s in kept:
        print(f"  [KEEP score={s.quality_score:.3f} rich={s.vocab_richness} mid={s.ends_mid_sentence}] {s.text[:65]}...")
    for s in dropped:
        print(f"  [DROP score={s.quality_score:.3f} rich={s.vocab_richness} mid={s.ends_mid_sentence}] {s.text[:65]}...")
