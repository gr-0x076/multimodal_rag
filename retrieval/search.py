"""
ContextMesh — Unified Multimodal Retriever & Legacy Compatibility Layer.

Wraps `HybridRetriever` (BM25 + Dense + RRF) with:
  1. Modality filtering (for transcript-only vs multimodal ablation).
  2. Re-scored 1-hop graph expansion (neighbors must compete on relevance).
  3. Optional SigLIP vision-first arm for frames/diagrams.
  4. Objective multi-modal abstention cutoff (best signal across text + visual).
"""

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from knowledge.schema import Evidence
from knowledge.relationships import (
    RelationshipStatus,
    get_relationship_record,
    get_relationship_status,
    one_hop_expand,
)
from retrieval.retriever import HybridRetriever, ScoredHit, tokenize

# Objective abstention defaults (tuned to reject unrelated queries without
# starving legitimate visual/paraphrase questions).
DEFAULT_MIN_DENSE = 0.25
DEFAULT_MIN_BM25 = 0.1
DEFAULT_MIN_VISUAL = 0.15
DEFAULT_MIN_NEIGHBOR_DENSE = 0.20


def _neighbor_has_query_support(
    hit: Optional[ScoredHit],
    visual_score: float,
    min_dense: float,
    min_bm25: float,
    min_visual: float,
) -> bool:
    """
    Return True only when a graph neighbor has independent relevance to the query.

    Temporal proximity alone never qualifies a neighbor for retrieval; it must
    pass at least one dense, lexical (BM25), or visual (SigLIP) threshold.
    """
    dense_ok = hit is not None and hit.dense_score >= min_dense
    bm25_ok = hit is not None and hit.bm25_score >= min_bm25
    visual_ok = visual_score >= min_visual
    return dense_ok or bm25_ok or visual_ok


def _chunks_substantially_overlap(ev_a: Evidence, ev_b: Evidence) -> bool:
    """Return True if two same-source, same-modality chunks are heavily redundant."""
    if ev_a.source != ev_b.source or ev_a.modality != ev_b.modality:
        return False

    if ev_a.modality == "audio":
        span_a = ev_a.temporal_span()
        span_b = ev_b.temporal_span()
        if span_a is not None and span_b is not None:
            s_a, e_a = span_a
            s_b, e_b = span_b
            dur_a = e_a - s_a
            dur_b = e_b - s_b
            if dur_a > 0.0 and dur_b > 0.0:
                overlap = min(e_a, e_b) - max(s_a, s_b)
                if overlap > 0.0 and (overlap / min(dur_a, dur_b)) >= 0.5:
                    return True

    if ev_a.modality == "pdf" and ev_a.page is not None and ev_a.page == ev_b.page:
        toks_a = set(tokenize(ev_a.content))
        toks_b = set(tokenize(ev_b.content))
        if toks_a and toks_b:
            jaccard = len(toks_a & toks_b) / len(toks_a | toks_b)
            if jaccard >= 0.75:
                return True

    return False


def _deduplicate_overlapping_evidence(candidates: Sequence[Evidence]) -> List[Evidence]:
    """Keep the highest-ranked evidence item among heavily overlapping chunks."""
    kept: List[Evidence] = []
    for ev in candidates:
        if any(_chunks_substantially_overlap(ev, existing) for existing in kept):
            continue
        kept.append(ev)
    return kept


@dataclass
class RetrievalResult:
    evidence: List[Evidence]
    seed_ids: List[str] = field(default_factory=list)
    expanded_ids: List[str] = field(default_factory=list)
    max_bm25: float = 0.0
    max_dense: float = 0.0
    max_visual: float = 0.0
    abstained: bool = False
    scores_by_id: Dict[str, float] = field(default_factory=dict)
    visual_scores_by_id: Dict[str, float] = field(default_factory=dict)
    expanded_relationship_statuses: Dict[str, str] = field(default_factory=dict)


def load_evidence_file(evidence_path: Optional[str] = None) -> List[Evidence]:
    path = evidence_path or os.path.join(root_dir, "data", "processed", "evidence.json")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [Evidence.from_dict(item) for item in raw]


def _resolve_visual_path(ev: Evidence) -> Optional[str]:
    if ev.modality == "video_frame":
        fp = ev.metadata.get("frame_path")
        if fp and os.path.exists(fp):
            return fp
    elif ev.modality == "image":
        ip = ev.metadata.get("image_path")
        if ip and os.path.exists(ip):
            return ip
        for candidate in (
            os.path.join(root_dir, "data", "raw", ev.source),
            os.path.join(root_dir, "data", ev.source),
        ):
            if os.path.exists(candidate):
                return candidate
    return None


class ContextMeshRetriever:
    """High-level multimodal retriever over a ContextMesh Evidence store."""

    def __init__(
        self,
        evidence: Optional[Sequence[Evidence]] = None,
        evidence_path: Optional[str] = None,
        encoder=None,
        use_dense: bool = True,
        visual_retriever=None,
        min_dense: float = DEFAULT_MIN_DENSE,
        min_bm25: float = DEFAULT_MIN_BM25,
        min_visual: float = DEFAULT_MIN_VISUAL,
        min_neighbor_dense: float = DEFAULT_MIN_NEIGHBOR_DENSE,
    ):
        self.evidence: List[Evidence] = (
            list(evidence) if evidence is not None else load_evidence_file(evidence_path)
        )
        self.evidence_by_id: Dict[str, Evidence] = {ev.id: ev for ev in self.evidence}
        self.edges: Dict[str, List[str]] = {
            ev.id: [
                nbr_id for nbr_id in ev.relationships
                if get_relationship_status(ev, nbr_id) != RelationshipStatus.REJECTED
            ]
            for ev in self.evidence
        }
        self.hybrid = HybridRetriever(self.evidence, encoder=encoder, use_dense=use_dense)
        self.visual_retriever = visual_retriever
        self.min_dense = min_dense
        self.min_bm25 = min_bm25
        self.min_visual = min_visual
        self.min_neighbor_dense = min_neighbor_dense

    def _get_visual_retriever(self):
        if self.visual_retriever is None:
            from retrieval.visual import VisualRetriever

            self.visual_retriever = VisualRetriever()
        return self.visual_retriever

    def _passes_abstention(self, max_bm25: float, max_dense: float, max_visual: float) -> bool:
        """
        Return True if the query has sufficient multimodal signal.
        Uses the BEST signal across BM25, dense, and optional visual retrievers.
        """
        if self.hybrid.encoder is not None:
            text_ok = (max_dense >= self.min_dense) or (max_bm25 >= self.min_bm25 and max_dense >= 0.12)
        else:
            text_ok = max_bm25 >= self.min_bm25
        visual_ok = max_visual >= self.min_visual
        return text_ok or visual_ok

    def retrieve_with_scores(
        self,
        query: str,
        top_k: int = 6,
        use_graph: bool = False,
        modalities: Optional[Set[str]] = None,
        use_visual: bool = False,
        max_per_hit: int = 2,
        enforce_abstention: bool = True,
        deduplicate_overlapping: bool = True,
    ) -> RetrievalResult:
        if not self.evidence or top_k <= 0:
            return RetrievalResult(evidence=[], abstained=True)

        score_map = self.hybrid.score_query_pair_map(query, modalities=modalities)
        if not score_map:
            return RetrievalResult(evidence=[], abstained=True)

        ranked_hits = sorted(
            score_map.values(),
            key=lambda h: (h.rrf_score, h.dense_score, h.bm25_score),
            reverse=True,
        )
        if deduplicate_overlapping:
            deduped_ev = _deduplicate_overlapping_evidence([h.evidence for h in ranked_hits])
            direct_ev = deduped_ev[:top_k]
            direct_hits = [score_map[ev.id] for ev in direct_ev]
        else:
            direct_hits = ranked_hits[:top_k]
            direct_ev = [h.evidence for h in direct_hits]

        max_bm25 = max((h.bm25_score for h in ranked_hits), default=0.0)
        max_dense = max((h.dense_score for h in ranked_hits), default=0.0)
        max_visual = 0.0
        visual_scores: Dict[str, float] = {}

        # Optional visual arm: score image/frame assets directly with SigLIP
        if use_visual and (modalities is None or bool(modalities & {"video_frame", "image"})):
            img_candidates: List[Tuple[str, str]] = []
            for ev in self.evidence:
                if ev.modality not in ("video_frame", "image"):
                    continue
                if modalities is not None and ev.modality not in modalities:
                    continue
                path = _resolve_visual_path(ev)
                if path:
                    img_candidates.append((ev.id, path))

            if img_candidates:
                vis_ranked = self._get_visual_retriever().rank(query, img_candidates)
                visual_scores = dict(vis_ranked)
                if vis_ranked:
                    max_visual = vis_ranked[0][1]

        # Objective abstention cutoff across modalities
        if enforce_abstention and not self._passes_abstention(max_bm25, max_dense, max_visual):
            return RetrievalResult(
                evidence=[],
                seed_ids=[],
                expanded_ids=[],
                max_bm25=max_bm25,
                max_dense=max_dense,
                max_visual=max_visual,
                abstained=True,
                scores_by_id={h.evidence.id: h.rrf_score for h in direct_hits},
                visual_scores_by_id=visual_scores,
            )

        selected: List[Evidence] = list(direct_ev)
        scores_by_id: Dict[str, float] = {h.evidence.id: h.rrf_score for h in direct_hits}
        expanded_ids: List[str] = []
        expanded_relationship_statuses: Dict[str, str] = {}

        # Re-scored 1-hop graph expansion: neighbors must COMPETE for slots 2..top_k
        # AND pass independent query support (dense, BM25, or visual).
        if use_graph and top_k > 1:
            neighbors = one_hop_expand(
                direct_ev,
                self.evidence,
                edges=self.edges,
                max_per_hit=max_per_hit,
            )
            if modalities is not None:
                neighbors = [n for n in neighbors if n.modality in modalities]

            # Build best supporting parent info for each non-rejected neighbor:
            # `(parent_score, is_temporal, status)`
            parent_by_neighbor: Dict[str, Tuple[float, bool, str]] = {}
            for seed_hit in direct_hits:
                seed_ev = seed_hit.evidence
                for nbr_id in self.edges.get(seed_ev.id, []):
                    status = get_relationship_status(seed_ev, nbr_id)
                    if status == RelationshipStatus.REJECTED or status is None:
                        continue
                    rec = get_relationship_record(seed_ev, nbr_id)
                    sigs = rec.get("signals", {}) if rec else {}
                    edge_types = seed_ev.metadata.get("edge_types", {}).get(nbr_id, [])
                    is_temporal = bool(sigs.get("temporal_proximity") or ("temporal" in edge_types))
                    prev = parent_by_neighbor.get(nbr_id)
                    rank_tuple = (status == RelationshipStatus.VERIFIED, is_temporal, seed_hit.rrf_score)
                    prev_tuple = (
                        (prev[2] == RelationshipStatus.VERIFIED, prev[1], prev[0])
                        if prev is not None
                        else None
                    )
                    if prev_tuple is None or rank_tuple > prev_tuple:
                        parent_by_neighbor[nbr_id] = (seed_hit.rrf_score, is_temporal, status)

            def _candidate_score(ev: Evidence) -> float:
                hit = score_map.get(ev.id)
                base = hit.rrf_score if hit is not None else 0.0
                if ev.id in scores_by_id:
                    return base
                parent_score, is_temporal, status = parent_by_neighbor.get(
                    ev.id,
                    (0.0, False, RelationshipStatus.POSSIBLE),
                )
                if status == RelationshipStatus.VERIFIED:
                    weight = 0.25
                elif is_temporal:
                    weight = 0.15
                else:
                    weight = 0.10
                return base + (weight * parent_score)

            eligible_neighbors: List[Evidence] = []
            for nbr in neighbors:
                if nbr.id not in parent_by_neighbor:
                    continue
                hit = score_map.get(nbr.id)
                visual_score = visual_scores.get(nbr.id, 0.0)
                if _neighbor_has_query_support(
                    hit=hit,
                    visual_score=visual_score,
                    min_dense=self.min_neighbor_dense,
                    min_bm25=self.min_bm25,
                    min_visual=self.min_visual,
                ):
                    eligible_neighbors.append(nbr)

            if eligible_neighbors:
                # Keep rank-1 direct hit protected; re-rank the rest of the pool
                anchor = direct_ev[0]
                pool = direct_ev[1:] + eligible_neighbors
                reranked = sorted(pool, key=_candidate_score, reverse=True)
                if deduplicate_overlapping:
                    reranked = _deduplicate_overlapping_evidence([anchor] + reranked)[1:]
                selected = [anchor] + reranked[: top_k - 1]
                direct_id_set = {e.id for e in direct_ev}
                expanded_ids = [e.id for e in selected if e.id not in direct_id_set]
                for eid in expanded_ids:
                    expanded_relationship_statuses[eid] = parent_by_neighbor[eid][2]
                for e in selected:
                    scores_by_id[e.id] = _candidate_score(e)

        # Optional visual arm swap-in: if the top SigLIP hit isn't already in `selected`
        # and passes the visual threshold, let it replace the weakest text-only tail hit.
        if use_visual and visual_scores:
            selected_ids = {e.id for e in selected}
            for vis_id, vis_score in sorted(visual_scores.items(), key=lambda p: p[1], reverse=True):
                if vis_score < self.min_visual or vis_id in selected_ids:
                    break
                vis_ev = self.evidence_by_id.get(vis_id)
                if vis_ev is None:
                    continue
                if len(selected) < top_k:
                    selected.append(vis_ev)
                    scores_by_id[vis_id] = vis_score
                    selected_ids.add(vis_id)
                elif len(selected) > 1:
                    # Replace the lowest-scoring slot among non-anchor items
                    worst_idx = min(range(1, len(selected)), key=lambda i: scores_by_id.get(selected[i].id, 0.0))
                    worst_hit = score_map.get(selected[worst_idx].id)
                    worst_dense = worst_hit.dense_score if worst_hit else 0.0
                    if vis_score > worst_dense:
                        selected[worst_idx] = vis_ev
                        scores_by_id[vis_id] = vis_score
                        selected_ids.add(vis_id)
                break

        return RetrievalResult(
            evidence=selected,
            seed_ids=[e.id for e in direct_ev],
            expanded_ids=expanded_ids,
            max_bm25=max_bm25,
            max_dense=max_dense,
            max_visual=max_visual,
            abstained=False,
            scores_by_id=scores_by_id,
            visual_scores_by_id=visual_scores,
            expanded_relationship_statuses=expanded_relationship_statuses,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        use_graph: bool = False,
        modalities: Optional[Set[str]] = None,
        use_visual: bool = False,
        enforce_abstention: bool = True,
        deduplicate_overlapping: bool = True,
    ) -> List[Evidence]:
        return self.retrieve_with_scores(
            query,
            top_k=top_k,
            use_graph=use_graph,
            modalities=modalities,
            use_visual=use_visual,
            enforce_abstention=enforce_abstention,
            deduplicate_overlapping=deduplicate_overlapping,
        ).evidence

    def retrieve_modality_filtered(
        self,
        query: str,
        top_k: int = 5,
        use_graph: bool = False,
        modalities: Optional[Set[str]] = None,
        use_visual: bool = False,
        enforce_abstention: bool = False,
        deduplicate_overlapping: bool = True,
    ) -> List[Evidence]:
        """Alias matching the ablation harness contract in `eval/eval.py`."""
        return self.retrieve(
            query,
            top_k=top_k,
            use_graph=use_graph,
            modalities=modalities,
            use_visual=use_visual,
            enforce_abstention=enforce_abstention,
            deduplicate_overlapping=deduplicate_overlapping,
        )


# ---------------------------------------------------------------------------
# Lightweight lexical helpers retained for backwards compatibility in unit tests
# ---------------------------------------------------------------------------

def score_evidence(query: str, all_evidence: List[Evidence]) -> List[Tuple[float, Evidence]]:
    """Lexical content + entity scoring (retained for fast pure-Python unit tests)."""
    if not all_evidence:
        return []

    query_tokens = set(tokenize(query))
    scored: List[Tuple[float, Evidence]] = []
    for ev in all_evidence:
        content_tokens = set(tokenize(ev.content))
        entity_tokens = {e.lower() for e in ev.entities}
        content_matches = len(query_tokens & content_tokens)
        entity_matches = len(query_tokens & entity_tokens)
        score = (content_matches * 1.0) + (entity_matches * 2.5)
        if score > 0:
            scored.append((score, ev))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def search_evidence(
    query: str,
    all_evidence: List[Evidence],
    top_k: int = 3,
) -> List[Evidence]:
    """Legacy wrapper returning top-k lexical matches."""
    return [ev for _, ev in score_evidence(query, all_evidence)[:top_k]]


def search(
    query: str,
    evidence_path: str = None,
    all_evidence: List[Evidence] = None,
    top_k: int = 3,
    expand_depth: int = 0,
) -> List[Evidence]:
    """Legacy search wrapper."""
    evidence = all_evidence if all_evidence is not None else load_evidence_file(evidence_path)
    seeds = search_evidence(query, evidence, top_k=top_k)
    if expand_depth > 0:
        from knowledge.relationships import expand_relationships

        return expand_relationships(seeds, evidence, max_hops=expand_depth)
    return seeds
