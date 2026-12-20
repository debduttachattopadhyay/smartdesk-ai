import re
from dataclasses import dataclass, field
from typing import Literal

from rank_bm25 import BM25Okapi

from app.config import settings
from app.kb.ingest import get_vectorstore
from app.kb.loader import load_kb_documents

STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "i", "my", "me", "we", "our", "you", "your",
    "to", "of", "in", "on", "for", "and", "or", "do", "does", "how", "what", "can",
    "be", "it", "with", "at", "by", "from", "this", "that", "if", "when", "should",
}
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


@dataclass
class RetrievedChunk:
    id: str
    title: str
    category: str
    content: str
    dense_score: float = 0.0
    bm25_score: float = 0.0
    fused_score: float = 0.0


@dataclass
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    top_dense_score: float = 0.0  # confidence signal used by the escalation policy


class HybridRetriever:
    def __init__(self, mode: Literal["dense", "bm25", "hybrid"] | None = None, top_k: int | None = None):
        self.mode = mode or settings.search_mode
        self.top_k = top_k or settings.top_k
        self.vs = get_vectorstore()
        self.docs = load_kb_documents()
        self.by_id = {d.metadata["id"]: d for d in self.docs}
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs])

    # ---- individual retrievers ------------------------------------------
    def _dense(self, query: str, k: int = 8) -> list[tuple[str, float]]:
        hits = self.vs.similarity_search_with_relevance_scores(query, k=k)
        return [(doc.metadata["id"], float(score)) for doc, score in hits]

    def _sparse(self, query: str, k: int = 8) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.docs[i].metadata["id"], float(scores[i])) for i in ranked if scores[i] > 0]

    # ---- public API -------------------------------------------------------
    def search(self, query: str) -> RetrievalResult:
        dense = self._dense(query)            # always computed: it is our confidence signal
        sparse = self._sparse(query) if self.mode in ("bm25", "hybrid") else []
        dense_map, sparse_map = dict(dense), dict(sparse)

        if self.mode == "dense":
            ranking = [cid for cid, _ in dense]
            fused = {cid: s for cid, s in dense}
        elif self.mode == "bm25":
            ranking = [cid for cid, _ in sparse]
            fused = {cid: s for cid, s in sparse}
        else:  # hybrid → Reciprocal Rank Fusion
            fused: dict[str, float] = {}
            for rank, (cid, _) in enumerate(dense, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            for rank, (cid, _) in enumerate(sparse, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            ranking = sorted(fused, key=fused.get, reverse=True)

        chunks = []
        for cid in ranking[: self.top_k]:
            doc = self.by_id[cid]
            chunks.append(
                RetrievedChunk(
                    id=cid,
                    title=doc.metadata["title"],
                    category=doc.metadata["category"],
                    content=doc.page_content,
                    dense_score=round(dense_map.get(cid, 0.0), 4),
                    bm25_score=round(sparse_map.get(cid, 0.0), 4),
                    fused_score=round(fused.get(cid, 0.0), 4),
                )
            )
        top_dense = max((s for _, s in dense), default=0.0)
        return RetrievalResult(query=query, chunks=chunks, top_dense_score=round(top_dense, 4))
