"""
Contract checks for ContextMesh retrieval, graph expansion, GroundedAnswer,
and SSOT refusal behavior.
"""

import sys
from pathlib import Path

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from knowledge.schema import GroundedAnswer
from knowledge.relationships import expand_relationships
from retrieval.grounding import REFUSAL_PHRASE
from retrieval.search import search_evidence
from tests.test_end_to_end import load_evidence


def test_retrieval_and_relationship_expansion_contract():
    all_evidence = load_evidence()
    query = "What architecture was proposed to reduce database load?"

    seeds = search_evidence(query, all_evidence, top_k=2)
    assert len(seeds) > 0, "search_evidence must return relevant seeds"

    grounded_context = expand_relationships(seeds, all_evidence, max_hops=1)
    context_modalities = {ev.modality for ev in grounded_context}

    assert "audio" in context_modalities, "Grounded context must contain audio evidence"
    assert "pdf" in context_modalities, "Grounded context must contain PDF specification evidence"
    if any(ev.modality == "video_frame" for ev in all_evidence):
        assert "video_frame" in context_modalities, "Grounded context must contain video frame evidence"

    answer_obj = GroundedAnswer(
        query=query,
        answer="The team proposed Redis caching in front of the database [architecture.pdf p. 2].",
        cited_evidence=grounded_context,
        modalities_used=sorted(context_modalities),
        citations=["[architecture.pdf p. 2]"],
        refused=False,
        metadata={"seed_count": len(seeds), "expanded_count": len(grounded_context)},
    )
    answer_dict = answer_obj.to_dict()
    assert answer_dict["query"] == query
    assert len(answer_dict["cited_evidence"]) == len(grounded_context)
    assert answer_dict["refused"] is False


def test_baseline_vs_multimodal_rag_comparison():
    all_evidence = load_evidence()
    query = "What architecture was proposed to reduce database load?"

    transcript_only = [ev for ev in all_evidence if ev.modality == "audio"]
    baseline_hits = search_evidence(query, transcript_only, top_k=2)
    assert {ev.modality for ev in baseline_hits} == {"audio"}

    mm_seeds = search_evidence(query, all_evidence, top_k=2)
    mm_expanded = expand_relationships(mm_seeds, all_evidence, max_hops=1)
    mm_modalities = {ev.modality for ev in mm_expanded}
    assert "pdf" in mm_modalities
    if any(ev.modality == "video_frame" for ev in all_evidence):
        assert "video_frame" in mm_modalities


def test_insufficient_evidence_behavior():
    all_evidence = load_evidence()
    unrelated_query = "What is the capital of France?"

    seeds = search_evidence(unrelated_query, all_evidence, top_k=2)
    assert len(seeds) == 0, f"Unrelated query should yield 0 lexical hits, got: {seeds}"

    from app import ask
    answer_obj = ask(unrelated_query, verbose=False)
    assert isinstance(answer_obj, GroundedAnswer)
    assert answer_obj.refused is True
    assert len(answer_obj.cited_evidence) == 0
    assert answer_obj.answer == REFUSAL_PHRASE


if __name__ == "__main__":
    test_retrieval_and_relationship_expansion_contract()
    test_baseline_vs_multimodal_rag_comparison()
    test_insufficient_evidence_behavior()
    print("All evaluation contract tests passed.")
