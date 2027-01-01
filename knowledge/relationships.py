from bisect import bisect_left, bisect_right
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
import numpy as np

from knowledge.schema import Evidence

TEMPORAL_TOLERANCE_S = 6.0
DEFAULT_SEMANTIC_THRESHOLD = 0.55


class RelationshipStatus:
    """Explicit verification lifecycle for cross-modal and intra-modal edges."""
    VERIFIED = "verified"
    POSSIBLE = "possible"
    REJECTED = "rejected"
    ALL = frozenset({VERIFIED, POSSIBLE, REJECTED})


RelationshipOverrideValue = Union[str, Dict[str, Any]]
RelationshipOverrides = Dict[Tuple[str, str], RelationshipOverrideValue]


def _edge_key(id_a: str, id_b: str) -> Tuple[str, str]:
    return (id_a, id_b) if id_a <= id_b else (id_b, id_a)


def _default_signals() -> Dict[str, Any]:
    return {
        "temporal_proximity": False,
        "entity_overlap": False,
        "shared_entities": [],
        "semantic_similarity": None,
        "explicit_reference": False,
    }


def _audio_span(ev: Evidence) -> Tuple[float, float]:
    """Return `[start_s, end_s]` for an audio Evidence object."""
    start = ev.start_s
    if start is None:
        start = ev.metadata.get("start_s", ev.metadata.get("start", ev.timestamp or 0.0))
    end = ev.end_s
    if end is None:
        end = ev.metadata.get("end_s", ev.metadata.get("end", start))
    return float(start), float(end)


def _frame_timestamp(ev: Evidence) -> Optional[float]:
    if ev.start_s is not None:
        return float(ev.start_s)
    if "timestamp_s" in ev.metadata and ev.metadata["timestamp_s"] is not None:
        return float(ev.metadata["timestamp_s"])
    if ev.timestamp is not None:
        return float(ev.timestamp)
    return None


def _ensure_edge_record(
    owner: Evidence,
    other_id: str,
) -> Dict[str, Any]:
    records = owner.metadata.setdefault("edge_records", {})
    record = records.get(other_id)
    if record is None:
        record = {
            "source_id": owner.id,
            "target_id": other_id,
            "signals": _default_signals(),
            "status": RelationshipStatus.POSSIBLE,
        }
        records[other_id] = record
    else:
        record.setdefault("source_id", owner.id)
        record.setdefault("target_id", other_id)
        sigs = record.setdefault("signals", _default_signals())
        for k, v in _default_signals().items():
            sigs.setdefault(k, list(v) if isinstance(v, list) else v)
        record.setdefault("status", RelationshipStatus.POSSIBLE)
    return record


def _append_edge_type(owner: Evidence, other_id: str, reason: str) -> None:
    reasons_map = owner.metadata.setdefault("edge_types", {})
    reasons = reasons_map.setdefault(other_id, [])
    if reason not in reasons:
        reasons.append(reason)


def _record_edge(
    ev_a: Evidence,
    ev_b: Evidence,
    edges: Dict[str, Set[str]],
    *,
    reason: Optional[str] = None,
    temporal_proximity: bool = False,
    shared_entities: Optional[List[str]] = None,
    semantic_similarity: Optional[float] = None,
    explicit_reference: Optional[bool] = None,
    status: Optional[str] = None,
    note: Optional[str] = None,
) -> None:
    """
    Create or merge a structured relationship record between `ev_a` and `ev_b`.

    Automatically generated signals (temporal proximity, entity overlap,
    semantic similarity) NEVER promote an edge to `RelationshipStatus.VERIFIED`.
    """
    if ev_a.id == ev_b.id:
        return

    rec_a = _ensure_edge_record(ev_a, ev_b.id)
    rec_b = _ensure_edge_record(ev_b, ev_a.id)

    for rec in (rec_a, rec_b):
        sigs = rec["signals"]
        if temporal_proximity:
            sigs["temporal_proximity"] = True
        if shared_entities:
            sigs["entity_overlap"] = True
            existing = set(sigs.get("shared_entities", []))
            existing.update(shared_entities)
            sigs["shared_entities"] = sorted(existing)
        if semantic_similarity is not None:
            prev_sim = sigs.get("semantic_similarity")
            sim_val = round(float(semantic_similarity), 4)
            sigs["semantic_similarity"] = sim_val if prev_sim is None else max(float(prev_sim), sim_val)
        if explicit_reference is not None:
            sigs["explicit_reference"] = bool(explicit_reference)
        if status is not None:
            if status not in RelationshipStatus.ALL:
                raise ValueError(f"Invalid relationship status: {status!r}")
            rec["status"] = status
        if note is not None:
            rec["note"] = note

    if reason:
        _append_edge_type(ev_a, ev_b.id, reason)
        _append_edge_type(ev_b, ev_a.id, reason)

    effective_status = rec_a["status"]
    if effective_status == RelationshipStatus.REJECTED:
        edges[ev_a.id].discard(ev_b.id)
        edges[ev_b.id].discard(ev_a.id)
        if ev_b.id in ev_a.relationships:
            ev_a.relationships.remove(ev_b.id)
        if ev_a.id in ev_b.relationships:
            ev_b.relationships.remove(ev_a.id)
    else:
        edges[ev_a.id].add(ev_b.id)
        edges[ev_b.id].add(ev_a.id)
        if ev_b.id not in ev_a.relationships:
            ev_a.relationships.append(ev_b.id)
        if ev_a.id not in ev_b.relationships:
            ev_b.relationships.append(ev_a.id)


def _harvest_saved_decisions(evidence: Sequence[Evidence]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Capture existing manual `verified` / `rejected` edge decisions before a rebuild."""
    saved: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for ev in evidence:
        for target_id, rec in ev.metadata.get("edge_records", {}).items():
            status = rec.get("status")
            if status in (RelationshipStatus.VERIFIED, RelationshipStatus.REJECTED):
                key = _edge_key(ev.id, target_id)
                entry = saved.setdefault(key, {"status": status})
                # Keep rejected/verified deterministically; if conflict, prefer rejected (fail-closed)
                if status == RelationshipStatus.REJECTED:
                    entry["status"] = RelationshipStatus.REJECTED
                if rec.get("signals", {}).get("explicit_reference"):
                    entry["explicit_reference"] = True
                if rec.get("note") and "note" not in entry:
                    entry["note"] = rec["note"]
    return saved


def get_relationship_record(source_ev: Evidence, target_id: str) -> Optional[Dict[str, Any]]:
    """Return the structured relationship record from `source_ev` to `target_id`, if any."""
    records = source_ev.metadata.get("edge_records", {})
    if target_id in records:
        return records[target_id]
    # Backwards compatibility for legacy evidence.json files without edge_records:
    # treat existing edges conservatively as `possible`, never `verified`.
    if target_id in source_ev.relationships or target_id in source_ev.metadata.get("edge_types", {}):
        legacy_types = source_ev.metadata.get("edge_types", {}).get(target_id, [])
        sigs = _default_signals()
        for label in legacy_types:
            if label == "temporal":
                sigs["temporal_proximity"] = True
            elif label.startswith("entity:"):
                sigs["entity_overlap"] = True
                sigs["shared_entities"] = [e for e in label[7:].split(",") if e]
            elif label.startswith("semantic:"):
                try:
                    sigs["semantic_similarity"] = float(label[9:])
                except ValueError:
                    pass
        return {
            "source_id": source_ev.id,
            "target_id": target_id,
            "signals": sigs,
            "status": RelationshipStatus.POSSIBLE,
        }
    return None


def get_relationship_status(source_ev: Evidence, target_id: str) -> Optional[str]:
    """Return `verified`, `possible`, `rejected`, or `None` if no edge exists."""
    record = get_relationship_record(source_ev, target_id)
    if record is None:
        return None
    status = record.get("status", RelationshipStatus.POSSIBLE)
    return status if status in RelationshipStatus.ALL else RelationshipStatus.POSSIBLE


def set_relationship_status(
    all_evidence: Sequence[Evidence],
    source_id: str,
    target_id: str,
    status: str,
    *,
    note: Optional[str] = None,
    explicit_reference: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Record an explicit human/verified relationship decision (`verified`, `possible`,
    or `rejected`) between two Evidence nodes. Rejected edges are preserved in
    `edge_records` (so they persist across rebuilds) and removed from `relationships`.
    """
    if status not in RelationshipStatus.ALL:
        raise ValueError(f"Invalid relationship status {status!r}; expected one of {sorted(RelationshipStatus.ALL)}")
    ev_by_id = {ev.id: ev for ev in all_evidence}
    if source_id not in ev_by_id or target_id not in ev_by_id:
        raise KeyError(f"Unknown evidence ID(s): {source_id!r}, {target_id!r}")

    ev_a = ev_by_id[source_id]
    ev_b = ev_by_id[target_id]
    edges: Dict[str, Set[str]] = defaultdict(set)
    for ev in all_evidence:
        edges[ev.id].update(ev.relationships)

    _record_edge(
        ev_a,
        ev_b,
        edges,
        status=status,
        note=note,
        explicit_reference=explicit_reference,
    )
    return ev_a.metadata["edge_records"][target_id]


def build_relationship_store(all_evidence: Sequence[Evidence]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Build a canonical `(id_a, id_b) -> edge_record` map across all evidence."""
    store: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for ev in all_evidence:
        candidate_ids = set(ev.relationships) | set(ev.metadata.get("edge_records", {}).keys())
        candidate_ids |= set(ev.metadata.get("edge_types", {}).keys())
        for nbr_id in candidate_ids:
            rec = get_relationship_record(ev, nbr_id)
            if rec is None:
                continue
            key = _edge_key(ev.id, nbr_id)
            prev = store.get(key)
            if prev is None:
                store[key] = dict(rec)
            elif prev.get("status") != RelationshipStatus.REJECTED and rec.get("status") == RelationshipStatus.REJECTED:
                store[key] = dict(rec)
            elif prev.get("status") == RelationshipStatus.POSSIBLE and rec.get("status") == RelationshipStatus.VERIFIED:
                store[key] = dict(rec)
    return store


def build_edges(
    evidence: List[Evidence],
    encoder=None,
    temporal_tolerance_s: float = TEMPORAL_TOLERANCE_S,
    entity_min_overlap: int = 1,
    semantic_threshold: float = DEFAULT_SEMANTIC_THRESHOLD,
    preserve_decisions: bool = True,
    relationship_overrides: Optional[RelationshipOverrides] = None,
) -> Dict[str, List[str]]:
    """
    Generic cross-modal linking using three indexed signals:
      1. Temporal proximity (sorted per-source frames + binary search):
         audio window `[start_s - tol, end_s + tol]` vs video frames.
      2. Entity overlap (inverted entity index): shared domain-agnostic proper
         nouns/acronyms across different modalities.
      3. Dense semantic similarity (vectorized cosine similarity >= threshold)
         across different modalities using a shared text encoder.

    All automatically discovered edges start as `RelationshipStatus.POSSIBLE`
    and are NEVER automatically promoted to `RelationshipStatus.VERIFIED`.
    Existing `verified` / `rejected` decisions (or explicit `relationship_overrides`)
    are preserved across rebuilds; `rejected` edges are excluded from normal expansion.

    Mutates `ev.relationships`, `ev.metadata["edge_types"]`, and
    `ev.metadata["edge_records"]` in place and returns adjacency mapping
    `evidence_id -> sorted list of non-rejected neighbor IDs`.
    """
    saved_decisions = _harvest_saved_decisions(evidence) if preserve_decisions else {}
    if relationship_overrides:
        for (id_a, id_b), val in relationship_overrides.items():
            key = _edge_key(id_a, id_b)
            if isinstance(val, str):
                saved_decisions[key] = {"status": val}
            elif isinstance(val, dict):
                saved_decisions[key] = dict(val)

    # Reset previous auto-built edges so re-runs are idempotent
    for ev in evidence:
        ev.relationships = []
        ev.metadata["edge_types"] = {}
        ev.metadata["edge_records"] = {}

    ev_by_id: Dict[str, Evidence] = {ev.id: ev for ev in evidence}
    edges: Dict[str, Set[str]] = defaultdict(set)
    by_modality: Dict[str, List[Evidence]] = defaultdict(list)
    for ev in evidence:
        by_modality[ev.modality].append(ev)

    # 1. Temporal proximity edges via per-source sorted timestamps + bisect
    frames_by_source: Dict[str, List[Tuple[float, Evidence]]] = defaultdict(list)
    for f_ev in by_modality["video_frame"]:
        t = _frame_timestamp(f_ev)
        if t is not None:
            frames_by_source[f_ev.source].append((t, f_ev))

    frame_times_by_source: Dict[str, List[float]] = {}
    for src, pairs in frames_by_source.items():
        pairs.sort(key=lambda item: item[0])
        frame_times_by_source[src] = [p[0] for p in pairs]

    for a_ev in by_modality["audio"]:
        if a_ev.start_s is None and a_ev.timestamp is None:
            continue
        pairs = frames_by_source.get(a_ev.source)
        if not pairs:
            continue
        times = frame_times_by_source[a_ev.source]
        a_start, a_end = _audio_span(a_ev)
        lo = bisect_left(times, a_start - temporal_tolerance_s)
        hi = bisect_right(times, a_end + temporal_tolerance_s)
        for idx in range(lo, hi):
            f_ev = pairs[idx][1]
            _record_edge(
                a_ev,
                f_ev,
                edges,
                reason="temporal",
                temporal_proximity=True,
                status=RelationshipStatus.POSSIBLE,
            )

    # 2. Entity overlap edges via inverted entity index (cross-modal only)
    if entity_min_overlap > 0:
        entity_index: Dict[str, List[int]] = defaultdict(list)
        for idx, ev in enumerate(evidence):
            seen_ents = {e.lower() for e in ev.entities if e}
            for ent in seen_ents:
                entity_index[ent].append(idx)

        pair_shared: Dict[Tuple[int, int], Set[str]] = defaultdict(set)
        for ent, node_indices in entity_index.items():
            if len(node_indices) < 2:
                continue
            for pos_a in range(len(node_indices)):
                i = node_indices[pos_a]
                ev_a = evidence[i]
                for pos_b in range(pos_a + 1, len(node_indices)):
                    j = node_indices[pos_b]
                    ev_b = evidence[j]
                    if ev_a.modality == ev_b.modality:
                        continue
                    pair_shared[(i, j)].add(ent)

        for (i, j), common_set in pair_shared.items():
            if len(common_set) >= entity_min_overlap:
                common = sorted(common_set)
                _record_edge(
                    evidence[i],
                    evidence[j],
                    edges,
                    reason=f"entity:{','.join(common)}",
                    shared_entities=common,
                    status=RelationshipStatus.POSSIBLE,
                )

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
                        _record_edge(
                            ev_a,
                            ev_b,
                            edges,
                            reason=f"semantic:{score:.2f}",
                            semantic_similarity=score,
                            status=RelationshipStatus.POSSIBLE,
                        )

    # 4. Re-apply preserved human verification / rejection decisions & explicit overrides
    for (id_a, id_b), decision in saved_decisions.items():
        if id_a not in ev_by_id or id_b not in ev_by_id:
            continue
        status = decision.get("status", RelationshipStatus.POSSIBLE)
        if status not in RelationshipStatus.ALL:
            raise ValueError(f"Invalid relationship status override for {(id_a, id_b)}: {status!r}")
        _record_edge(
            ev_by_id[id_a],
            ev_by_id[id_b],
            edges,
            status=status,
            explicit_reference=decision.get("explicit_reference"),
            note=decision.get("note"),
        )

    return {ev.id: sorted(edges.get(ev.id, set())) for ev in evidence}


def build_relationship_graph(
    all_evidence: List[Evidence],
    temporal_window: float = TEMPORAL_TOLERANCE_S,
    entity_min_overlap: int = 1,
    semantic_threshold: float = DEFAULT_SEMANTIC_THRESHOLD,
    encoder=None,
    preserve_decisions: bool = True,
    relationship_overrides: Optional[RelationshipOverrides] = None,
) -> Dict[str, List[str]]:
    """Backwards-compatible wrapper around `build_edges`."""
    return build_edges(
        all_evidence,
        encoder=encoder,
        temporal_tolerance_s=temporal_window,
        entity_min_overlap=entity_min_overlap,
        semantic_threshold=semantic_threshold,
        preserve_decisions=preserve_decisions,
        relationship_overrides=relationship_overrides,
    )


def one_hop_expand(
    seed_evidence: List[Evidence],
    all_evidence: List[Evidence],
    edges: Optional[Dict[str, List[str]]] = None,
    max_per_hit: int = 2,
) -> List[Evidence]:
    """
    Collect non-rejected 1-hop neighbor candidates (NOT including the seeds themselves).
    Callers MUST re-score these candidates against the query before admitting
    them into top-k so graph expansion earns its slot rather than adding noise.
    """
    evidence_by_id: Dict[str, Evidence] = {ev.id: ev for ev in all_evidence}
    seed_ids: Set[str] = {ev.id for ev in seed_evidence}
    seen: Set[str] = set(seed_ids)
    candidates: List[Evidence] = []

    for seed in seed_evidence:
        neighbors = edges.get(seed.id, seed.relationships) if edges is not None else seed.relationships
        # Exclude rejected edges; prefer verified edges first, then temporal proximity
        edge_types = seed.metadata.get("edge_types", {})
        allowed = [
            nid for nid in neighbors
            if get_relationship_status(seed, nid) != RelationshipStatus.REJECTED
        ]
        ordered = sorted(
            allowed,
            key=lambda nid: (
                0 if get_relationship_status(seed, nid) == RelationshipStatus.VERIFIED else 1,
                0 if (
                    "temporal" in edge_types.get(nid, [])
                    or (get_relationship_record(seed, nid) or {}).get("signals", {}).get("temporal_proximity")
                ) else 1,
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
    Standard BFS relationship expansion returning deduplicated seeds + non-rejected neighbors.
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
                if get_relationship_status(ev, rel_id) == RelationshipStatus.REJECTED:
                    continue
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
