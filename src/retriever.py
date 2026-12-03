import re
from typing import Dict, List, Sequence, Tuple

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.vectorstore import FaissVectorStore


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> List[Tuple[int, float]]:
    """Merge several ranked id lists. An id scores 1 / (k + rank) in each list it appears in."""
    scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


class HybridRetriever:
    """Vector search (FAISS) plus keyword search (BM25), fused with reciprocal rank fusion,
    then re-ranked with a cross-encoder that reads the question and each chunk together."""

    def __init__(self, store: FaissVectorStore, embedder,
                 reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2", candidates: int = 20):
        self.store = store
        self.embedder = embedder
        self.candidates = candidates
        self.reranker = CrossEncoder(reranker_model)
        print(f"[INFO] Loaded re-ranker: {reranker_model}")
        self.refresh()

    def refresh(self) -> None:
        """Rebuild the BM25 keyword index; call after the vector store changes."""
        self._ids = list(self.store.chunks)
        corpus = [tokenize(self.store.chunks[i]["text"]) for i in self._ids]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def _keyword_search(self, query: str) -> List[int]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self._ids, scores), key=lambda pair: pair[1], reverse=True)
        return [i for i, score in ranked[: self.candidates] if score > 0]

    def retrieve(self, query: str, top_k: int = 3) -> List[dict]:
        vector_ids = [i for i, _ in self.store.search(self.embedder.embed([query])[0], self.candidates)]
        keyword_ids = self._keyword_search(query)
        fused = [i for i, _ in reciprocal_rank_fusion([vector_ids, keyword_ids])][: self.candidates]
        if not fused:
            return []
        scores = self.reranker.predict([(query, self.store.chunks[i]["text"]) for i in fused])
        ranked = sorted(zip(fused, scores), key=lambda pair: pair[1], reverse=True)[:top_k]
        return [{"id": i, "score": float(score), **self.store.chunks[i]} for i, score in ranked]
