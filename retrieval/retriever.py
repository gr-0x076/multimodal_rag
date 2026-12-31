"""
ContextMesh — Hybrid Retriever (BM25 + Dense + Reciprocal Rank Fusion).

Why hybrid instead of BM25-only or dense-only:
  - BM25 catches exact technical tokens (acronyms, TTLs, Redis, error codes).
  - Dense embeddings catch paraphrases and conceptual matches with zero word overlap.
  - Reciprocal Rank Fusion (RRF, k=60) merges rankings purely by rank, avoiding
    fragile linear weight tuning between unbounded BM25 scores and cosine [-1, 1].
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from knowledge.schema import Evidence

RRF_K = 60
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "did",
    "do", "does", "for", "from", "had", "has", "have", "how", "in", "is",
    "it", "of", "on", "or", "that", "the", "this", "to", "was", "were",
    "what", "where", "which", "who", "why", "with",
}


def tokenize(text: str) -> List[str]:
    """Normalize text into lowercase alphanumeric tokens, dropping stopwords."""
    tokens = re.findall(r"\b[a-zA-Z0-9_-]+\b", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def _evidence_text(ev: Evidence) -> str:
    """Searchable representation combining content with extracted entities."""
    if ev.entities:
        return f"{ev.content} {' '.join(ev.entities)}"
    return ev.content


@dataclass
class ScoredHit:
    evidence: Evidence
    rrf_score: float
    bm25_score: float
    dense_score: float
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None


class HybridRetriever:
    """In-memory BM25 + dense cosine retriever fused with Reciprocal Rank Fusion."""

    def __init__(
        self,
        evidence: Sequence[Evidence],
        encoder=None,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        use_dense: bool = True,
        rrf_k: int = RRF_K,
    ):
        self.evidence: List[Evidence] = list(evidence)
        self.rrf_k = rrf_k
        self.use_dense = use_dense
        self._id_to_idx: Dict[str, int] = {ev.id: i for i, ev in enumerate(self.evidence)}

        # Lexical index (BM25Okapi)
        self._corpus_tokens: List[List[str]] = [tokenize(_evidence_text(ev)) for ev in self.evidence]
        self._bm25: Optional[BM25Okapi] = None
        if self._corpus_tokens and any(toks for toks in self._corpus_tokens):
            self._bm25 = BM25Okapi([t if t else ["_empty_"] for t in self._corpus_tokens])

        # Dense index (SentenceTransformer normalized vectors)
        self.encoder = None
        self._embeddings: Optional[np.ndarray] = None
        if self.use_dense and self.evidence:
            if encoder is not None:
                self.encoder = encoder
            else:
                try:
                    from sentence_transformers import SentenceTransformer

                    self.encoder = SentenceTransformer(model_name)
                except Exception as e:
                    print(f"[HybridRetriever] Dense encoder unavailable ({e}); running BM25-only.")
                    self.encoder = None

            if self.encoder is not None:
                texts = [_evidence_text(ev) for ev in self.evidence]
                self._embeddings = np.asarray(
                    self.encoder.encode(texts, normalize_embeddings=True),
                    dtype=np.float32,
                )

    def _compute_scores(
        self,
        query: str,
        indices: List[int],
    ) -> Tuple[np.ndarray, np.ndarray, Dict[int, float], Dict[int, int], Dict[int, int]]:
        q_tokens = tokenize(query)

        # BM25 scores over the full corpus (so IDF reflects whole store) then sliced
        if self._bm25 is not None and q_tokens:
            bm25_all = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        else:
            bm25_all = np.zeros(len(self.evidence), dtype=np.float32)

        # Dense cosine similarities (dot product since vectors are L2-normalized)
        if self.encoder is not None and self._embeddings is not None:
            q_vec = np.asarray(
                self.encoder.encode([query], normalize_embeddings=True),
                dtype=np.float32,
            )[0]
            dense_all = self._embeddings @ q_vec
        else:
            dense_all = np.zeros(len(self.evidence), dtype=np.float32)

        # Rank ONLY within the allowed subset `indices` (important for modality ablation)
        bm25_order = sorted(
            [i for i in indices if bm25_all[i] > 0.0],
            key=lambda i: float(bm25_all[i]),
            reverse=True,
        )
        bm25_ranks = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}

        dense_ranks: Dict[int, int] = {}
        if self.encoder is not None and self._embeddings is not None:
            dense_order = sorted(indices, key=lambda i: float(dense_all[i]), reverse=True)
            dense_ranks = {idx: rank for rank, idx in enumerate(dense_order, start=1)}

        rrf_scores: Dict[int, float] = {}
        for idx in indices:
            score = 0.0
            if idx in bm25_ranks:
                score += 1.0 / (self.rrf_k + bm25_ranks[idx])
            if idx in dense_ranks:
                score += 1.0 / (self.rrf_k + dense_ranks[idx])
            rrf_scores[idx] = score

        return bm25_all, dense_all, rrf_scores, bm25_ranks, dense_ranks

    def score_all(
        self,
        query: str,
        modalities: Optional[Set[str]] = None,
    ) -> List[ScoredHit]:
        """Score every evidence item (optionally restricted to `modalities`)."""
        if not self.evidence:
            return []

        if modalities is None:
            indices = list(range(len(self.evidence)))
        else:
            indices = [i for i, ev in enumerate(self.evidence) if ev.modality in modalities]
        if not indices:
            return []

        bm25_all, dense_all, rrf_scores, bm25_ranks, dense_ranks = self._compute_scores(query, indices)
        hits = [
            ScoredHit(
                evidence=self.evidence[i],
                rrf_score=float(rrf_scores[i]),
                bm25_score=float(bm25_all[i]),
                dense_score=float(dense_all[i]),
                bm25_rank=bm25_ranks.get(i),
                dense_rank=dense_ranks.get(i),
            )
            for i in indices
        ]
        hits.sort(
            key=lambda h: (h.rrf_score, h.dense_score, h.bm25_score),
            reverse=True,
        )
        return hits

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        modalities: Optional[Set[str]] = None,
    ) -> List[ScoredHit]:
        """Return the top-k ScoredHit items."""
        return self.score_all(query, modalities=modalities)[:top_k]

    def fused_score(self, query: str, ev: Evidence) -> float:
        """Return the global RRF score for a single Evidence object."""
        idx = self._id_to_idx.get(ev.id)
        if idx is None:
            return 0.0
        _, _, rrf_scores, _, _ = self._compute_scores(query, list(range(len(self.evidence))))
        return float(rrf_scores.get(idx, 0.0))

    def score_query_pair_map(
        self,
        query: str,
        modalities: Optional[Set[str]] = None,
    ) -> Dict[str, ScoredHit]:
        """Map `evidence_id -> ScoredHit` for fast candidate pool re-ranking."""
        return {hit.evidence.id: hit for hit in self.score_all(query, modalities=modalities)}
