from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from knowledge.schema import Evidence

TEMPORAL_TOLERANCE_S = 6.0
DEFAULT_SEMANTIC_THRESHOLD = 0.55


def _audio_span(ev: Evidence) -> Tuple[float, float]:
    """Return [start_s, end_s] for an audio Evidence object."""
    start = ev.metadata.get("start_s", ev.metadata.get("start", ev.timestamp or 0.0))
    end = ev.metadata.get("end_s", ev.metadata.get("end", start))
    return float(start), float(end)


def _add_edge(
    ev_a: Evidence,
    ev_b: Evidence,
    reason: str,
    edges: Dict[str, Set[str]],
) -> None:
    if ev_a.id == ev_b.id:
        return
    edges[ev_a.id].add(ev_b.id)
    edges[ev_b.id].add(ev_a.id)
    if ev_b.id not in ev_a.relationships:
        ev_a.relationships.append(ev_b.id)
    if ev_a.id not in ev_b.relationships:
        ev_b.relationships.append(ev_a.id)

    reasons_a = ev_a.metadata.setdefault("edge_types", {})
    reasons_b = ev_b.metadata.setdefault("edge_types", {})
    if reason not in reasons_a.setdefault(ev_b.id, []):
        reasons_a[ev_b.id].append(reason)
    if reason not in reasons_b.setdefault(ev_a.id, []):
        reasons_b[ev_a.id].append(reason)


def build_edges(
    evidence: List[Evidence],
    encoder=None,
    temporal_tolerance_s: float = TEMPORAL_TOLERANCE_S,
    entity_min_overlap: int = 1,
    semantic_threshold: float = DEFAULT_SEMANTIC_THRESHOLD,
) -> Dict[str, List[str]]:
    """
    Generic cross-modal linking (replaces hardcoded keyword lists) using three signals:
      1. Temporal overlap (primary): audio window [start_s - tol, end_s + tol]
         linked to video frames shown during that explanation.
      2. Entity overlap (secondary): shared domain-agnostic proper nouns/acronyms.
      3. Dense semantic similarity (tertiary): cosine similarity > threshold
         across different modalities using a shared text encoder.

    Mutates `ev.relationships` (and `ev.metadata["edge_types"]`) in place and
    returns adjacency mapping `evidence_id -> sorted list of neighbor IDs`.
    """
    # Reset previous auto-built edges so re-runs are idempotent
    for ev in evidence:
        ev.relationships = []
        ev.metadata["edge_types"] = {}

    edges: Dict[str, Set[str]] = defaultdict(set)
    by_modality: Dict[str, List[Evidence]] = defaultdict(list)
    for ev in evidence:
        by_modality[ev.modality].append(ev)

    # 1. Temporal edges: audio window <-> video frames shown during/near that window
    for a_ev in by_modality["audio"]:
        if a_ev.timestamp is None:
            continue
        a_start, a_end = _audio_span(a_ev)
        for f_ev in by_modality["video_frame"]:
            if f_ev.timestamp is None or a_ev.source != f_ev.source:
                continue
            t = float(f_ev.metadata.get("timestamp_s", f_ev.timestamp))
            if (a_start - temporal_tolerance_s) <= t <= (a_end + temporal_tolerance_s):
                _add_edge(a_ev, f_ev, "temporal", edges)

    # 2. Entity overlap edges: cross-modal shared proper nouns / acronyms
    if entity_min_overlap > 0:
        for i, ev_a in enumerate(evidence):
            ents_a = {e.lower() for e in ev_a.entities if e}
            if not ents_a:
                continue
            for j in range(i + 1, len(evidence)):
                ev_b = evidence[j]
                if ev_a.modality == ev_b.modality:
                    continue
                ents_b = {e.lower() for e in ev_b.entities if e}
                common = sorted(ents_a & ents_b)
                if len(common) >= entity_min_overlap:
                    _add_edge(ev_a, ev_b, f"entity:{','.join(common)}", edges)

    # 3. Semantic edges: cross-modal dense cosine similarity (if encoder available)
    if encoder is not None:
        text_bearing = [
            ev for ev in evidence
            if ev.modality in ("audio", "pdf", "video_frame", "image")
            and len(ev.content.strip()) > 20
            and "(no extractable text)" not in ev.content.lower()
            and "ocr unavailable" not in ev.content.lower()
        ]
        if len(text_bearing) >= 2:
            vecs = np.asarray(
                encoder.encode([ev.content for ev in text_bearing], normalize_embeddings=True),
                dtype=np.float32,
            )
            sim = vecs @ vecs.T
            for i in range(len(text_bearing)):
                for j in range(i + 1, len(text_bearing)):
                    ev_a, ev_b = text_bearing[i], text_bearing[j]
                    if ev_a.modality == ev_b.modality:
                        continue
                    score = float(sim[i, j])
                    if score >= semantic_threshold:
                        _add_edge(ev_a, ev_b, f"semantic:{score:.2f}", edges)

    return {ev.id: sorted(edges.get(ev.id, set())) for ev in evidence}


def build_relationship_graph(
    all_evidence: List[Evidence],
    temporal_window: float = TEMPORAL_TOLERANCE_S,
    entity_min_overlap: int = 1,
    semantic_threshold: float = DEFAULT_SEMANTIC_THRESHOLD,
    encoder=None,
) -> Dict[str, List[str]]:
    """Backwards-compatible wrapper around `build_edges`."""
    return build_edges(
        all_evidence,
        encoder=encoder,
        temporal_tolerance_s=temporal_window,
        entity_min_overlap=entity_min_overlap,
        semantic_threshold=semantic_threshold,
    )


def one_hop_expand(
    seed_evidence: List[Evidence],
    all_evidence: List[Evidence],
    edges: Optional[Dict[str, List[str]]] = None,
    max_per_hit: int = 2,
) -> List[Evidence]:
    """
    Collect 1-hop neighbor candidates (NOT including the seeds themselves).
    Callers MUST re-score these candidates against the query before admitting
    them into top-k so graph expansion earns its slot rather than adding noise.
    """
    evidence_by_id: Dict[str, Evidence] = {ev.id: ev for ev in all_evidence}
    seed_ids: Set[str] = {ev.id for ev in seed_evidence}
    seen: Set[str] = set(seed_ids)
    candidates: List[Evidence] = []

    for seed in seed_evidence:
        neighbors = edges.get(seed.id, seed.relationships) if edges is not None else seed.relationships
        # Prefer temporal edges first (speaker explaining the slide on screen),
        # then entity/semantic edges.
        edge_types = seed.metadata.get("edge_types", {})
        ordered = sorted(
            neighbors,
            key=lambda nid: (
                0 if "temporal" in edge_types.get(nid, []) else 1,
                -len(edge_types.get(nid, [])),
                nid,
            ),
        )
        added = 0
        for rel_id in ordered:
            if rel_id in evidence_by_id and rel_id not in seen:
                seen.add(rel_id)
                candidates.append(evidence_by_id[rel_id])
                added += 1
                if max_per_hit > 0 and added >= max_per_hit:
                    break

    return candidates


def expand_relationships(
    seed_evidence: List[Evidence],
    all_evidence: List[Evidence],
    max_hops: int = 1,
) -> List[Evidence]:
    """
    Standard BFS relationship expansion returning deduplicated seeds + neighbors.
    """
    evidence_by_id: Dict[str, Evidence] = {ev.id: ev for ev in all_evidence}
    visited_ids: Set[str] = set()
    result: List[Evidence] = []

    current_tier: List[Evidence] = []
    for ev in seed_evidence:
        if ev.id not in visited_ids:
            visited_ids.add(ev.id)
            result.append(ev)
            current_tier.append(ev)

    for _ in range(max_hops):
        next_tier: List[Evidence] = []
        for ev in current_tier:
            for rel_id in ev.relationships:
                if rel_id in evidence_by_id and rel_id not in visited_ids:
                    visited_ids.add(rel_id)
                    target_ev = evidence_by_id[rel_id]
                    result.append(target_ev)
                    next_tier.append(target_ev)
        current_tier = next_tier
        if not current_tier:
            break

    return result


def expand_related(
    seed_evidence: List[Evidence],
    all_evidence: List[Evidence],
    depth: int = 1,
) -> List[Evidence]:
    """Alias for `expand_relationships` supporting `depth`."""
    return expand_relationships(seed_evidence, all_evidence, max_hops=depth)
