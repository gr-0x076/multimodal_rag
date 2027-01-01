"""
Tests for ContextMesh atomic claim-level verification and GroqClient integration.

Covers Milestone 2, Milestone 3, and Milestone 3.1 requirements:
  - Missing evidence references -> unsubstantiated_due_to_missing_reference
  - Unknown/fabricated evidence ID -> invalid_reference
  - Possible relationship dependency -> uncertain (even if semantic check entails)
  - Rejected relationship dependency -> unsupported
  - Unsupported same-modality relationship inference -> uncertain
  - Contradicted / insufficient semantic outcomes -> unsupported
  - Absent semantic checker fails closed (never promoted to supported)
  - Untrusted LLM status/confidence fields are ignored
  - Partial-answer reconstruction preserves supported facts and qualifies uncertain ones
  - GroqClient.answer() integrates structured claims, semantic checking, and citation checks
"""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from knowledge.schema import Evidence
from knowledge.relationships import RelationshipStatus, build_edges, set_relationship_status
from retrieval.claim_verifier import (
    CLAIM_INVALID_REFERENCE,
    CLAIM_SUPPORTED,
    CLAIM_UNCERTAIN,
    CLAIM_UNSUBSTANTIATED,
    CLAIM_UNSUPPORTED,
    SEMANTIC_CONTRADICTED,
    SEMANTIC_ENTAILED,
    SEMANTIC_INSUFFICIENT,
    make_llm_semantic_checker,
    parse_claims,
    reconstruct_answer,
    verify_claim,
    verify_claims,
)
from retrieval.grounding import REFUSAL_PHRASE, UNVERIFIED_PHRASE
from llm.groq_client import GroqClient


def _always_entailed(claim_text, evidence_items):
    return {"status": SEMANTIC_ENTAILED, "explanation": "Mock entailment judge: entailed."}


class TestClaimVerifier(unittest.TestCase):
    def setUp(self):
        self.audio_pg = Evidence(
            id="audio_001",
            content="PostgreSQL handles our transactions.",
            modality="audio",
            source="lecture.mp4",
            start_s=240.0,
            end_s=260.0,
        )
        self.video_pg = Evidence(
            id="video_001",
            content="[Frame at 04:14] Diagram showing PostgreSQL connected to payment service.",
            modality="video_frame",
            source="lecture.mp4",
            start_s=254.0,
        )
        self.evidence = [self.audio_pg, self.video_pg]
        build_edges(self.evidence, encoder=None, temporal_tolerance_s=6.0)
        self.store = {ev.id: ev for ev in self.evidence}

    def test_missing_evidence_references_is_unsubstantiated(self):
        res = verify_claim(
            {"text": "PostgreSQL handles transactions.", "evidence_ids": []},
            evidence_store=self.store,
            semantic_checker=_always_entailed,
        )
        self.assertEqual(res["status"], CLAIM_UNSUBSTANTIATED)
        self.assertFalse(res["reference_valid"])
        self.assertIsNone(res["semantic_status"])

    def test_fabricated_evidence_id_is_invalid_reference(self):
        res = verify_claim(
            {"text": "PostgreSQL handles transactions.", "evidence_ids": ["audio_999"]},
            evidence_store=self.store,
            semantic_checker=_always_entailed,
        )
        self.assertEqual(res["status"], CLAIM_INVALID_REFERENCE)
        self.assertFalse(res["reference_valid"])
        self.assertIn("audio_999", " ".join(res["reasons"]))

    def test_possible_relationship_marks_claim_uncertain_even_when_entailed(self):
        res = verify_claim(
            {
                "text": "The speaker explains the displayed PostgreSQL diagram.",
                "evidence_ids": ["audio_001", "video_001"],
                "requires_relationship": True,
            },
            evidence_store=self.store,
            semantic_checker=_always_entailed,
        )
        self.assertEqual(res["status"], CLAIM_UNCERTAIN)
        self.assertTrue(res["reference_valid"])
        self.assertFalse(res["relationship_valid"])
        self.assertEqual(res["relationship_dependencies"][0]["actual_status"], RelationshipStatus.POSSIBLE)
        self.assertEqual(res["relationship_dependencies"][0]["required_status"], RelationshipStatus.VERIFIED)

    def test_no_semantic_checker_fails_closed(self):
        res = verify_claim(
            {"text": "The speaker discusses PostgreSQL.", "evidence_ids": ["audio_001"]},
            evidence_store=self.store,
            semantic_checker=None,
        )
        self.assertEqual(res["semantic_status"], SEMANTIC_INSUFFICIENT)
        self.assertNotEqual(res["status"], CLAIM_SUPPORTED)
        self.assertEqual(res["status"], CLAIM_UNCERTAIN)

    def test_llm_supplied_status_and_confidence_are_ignored(self):
        res = verify_claim(
            {
                "text": "PostgreSQL supports distributed transactions.",
                "evidence_ids": ["audio_001"],
                "status": "supported",
                "confidence": 0.99,
            },
            evidence_store=self.store,
            semantic_checker=lambda c, e: {"status": SEMANTIC_INSUFFICIENT, "explanation": "Not stated."},
        )
        self.assertEqual(res["status"], CLAIM_UNSUPPORTED)
        self.assertEqual(res["semantic_status"], SEMANTIC_INSUFFICIENT)
        self.assertEqual(res["ignored_untrusted_fields"], ["confidence", "status"])

    def test_verified_claim_and_verified_relationship_succeed(self):
        set_relationship_status(self.evidence, "audio_001", "video_001", RelationshipStatus.VERIFIED)
        res = verify_claim(
            {
                "text": "The speaker explains the displayed PostgreSQL diagram.",
                "evidence_ids": ["audio_001", "video_001"],
                "requires_relationship": True,
            },
            evidence_store=self.store,
            semantic_checker=_always_entailed,
        )
        self.assertEqual(res["status"], CLAIM_SUPPORTED)
        self.assertTrue(res["reference_valid"])
        self.assertTrue(res["relationship_valid"])
        self.assertEqual(res["semantic_status"], SEMANTIC_ENTAILED)

    def test_contradicted_claim_and_rejected_edge_are_unsupported(self):
        contra = verify_claim(
            {"text": "We use MySQL instead of PostgreSQL.", "evidence_ids": ["audio_001"]},
            evidence_store=self.store,
            semantic_checker=lambda c, e: {"status": SEMANTIC_CONTRADICTED, "explanation": "Conflicts with PostgreSQL."},
        )
        self.assertEqual(contra["status"], CLAIM_UNSUPPORTED)
        self.assertEqual(contra["semantic_status"], SEMANTIC_CONTRADICTED)

        set_relationship_status(self.evidence, "audio_001", "video_001", RelationshipStatus.REJECTED)
        rej = verify_claim(
            {
                "text": "The speaker explains the displayed diagram.",
                "evidence_ids": ["audio_001", "video_001"],
                "requires_relationship": True,
            },
            evidence_store=self.store,
            semantic_checker=_always_entailed,
        )
        self.assertEqual(rej["status"], CLAIM_UNSUPPORTED)
        self.assertFalse(rej["relationship_valid"])
        self.assertEqual(rej["relationship_dependencies"][0]["actual_status"], RelationshipStatus.REJECTED)

    def test_same_modality_unsupported_relationship_inference_is_uncertain(self):
        audio_a = Evidence(id="a_1", content="We use PostgreSQL.", modality="audio", source="t.mp4", start_s=0.0, end_s=5.0)
        audio_b = Evidence(id="a_2", content="Our system supports transactions.", modality="audio", source="t.mp4", start_s=20.0, end_s=25.0)
        results = verify_claims(
            [
                {"claim_id": "c1", "text": "We use PostgreSQL.", "evidence_ids": ["a_1"]},
                {"claim_id": "c2", "text": "Our system supports transactions.", "evidence_ids": ["a_2"]},
                {
                    "claim_id": "c3",
                    "text": "PostgreSQL handles transactions in our system.",
                    "evidence_ids": ["a_1", "a_2"],
                    "requires_relationship": True,
                    "depends_on": ["c1", "c2"],
                },
            ],
            evidence=[audio_a, audio_b],
            semantic_checker=_always_entailed,
        )
        self.assertEqual(results[0]["status"], CLAIM_SUPPORTED)
        self.assertEqual(results[1]["status"], CLAIM_SUPPORTED)
        self.assertEqual(results[2]["status"], CLAIM_UNCERTAIN)
        self.assertEqual(results[2]["relationship_dependencies"][0]["actual_status"], "missing")

    def test_postgresql_wrong_slide_partial_answer_reconstruction(self):
        claims = [
            {"text": "The speaker discusses PostgreSQL handling transactions.", "evidence_ids": ["audio_001"]},
            {"text": "The frame contains a PostgreSQL component.", "evidence_ids": ["video_001"]},
            {
                "text": "The speaker is explaining that exact payment-service diagram.",
                "evidence_ids": ["audio_001", "video_001"],
                "requires_relationship": True,
            },
            {"text": "PostgreSQL costs $10 per month.", "evidence_ids": ["audio_001"]},
        ]

        def judge(claim_text, _items):
            if "costs $10" in claim_text:
                return {"status": SEMANTIC_INSUFFICIENT, "explanation": "Pricing not in audio."}
            return {"status": SEMANTIC_ENTAILED, "explanation": "Supported by excerpt."}

        results = verify_claims(claims, evidence=self.evidence, semantic_checker=judge)
        reconstructed = reconstruct_answer(results, evidence_store=self.store)

        self.assertIn("The speaker discusses PostgreSQL handling transactions. [lecture.mp4 04:00]", reconstructed)
        self.assertIn("The frame contains a PostgreSQL component. [lecture.mp4 04:14]", reconstructed)
        self.assertIn("Unverified / uncertain: The speaker is explaining that exact payment-service diagram.", reconstructed)
        self.assertNotIn("costs $10", reconstructed)

    def test_parse_claims_handles_fences_and_rejects_malformed(self):
        fenced = '```json\n{"claims": [{"text": "A", "evidence_ids": ["audio_001"]}]}\n```'
        parsed = parse_claims(fenced)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["text"], "A")
        self.assertIsNone(parse_claims("Not JSON prose."))
        self.assertEqual(parse_claims('{"claims": []}'), [])

    def test_llm_semantic_checker_fails_closed_on_bad_output(self):
        bad_judge = make_llm_semantic_checker(lambda s, u: "definitely true trust me")
        res = bad_judge("Claim", [self.audio_pg])
        self.assertEqual(res["status"], SEMANTIC_INSUFFICIENT)

        good_judge = make_llm_semantic_checker(
            lambda s, u: json.dumps({"status": "entailed", "explanation": "Exact match."})
        )
        res2 = good_judge("Claim", [self.audio_pg])
        self.assertEqual(res2["status"], SEMANTIC_ENTAILED)

    def test_groq_client_structured_claim_integration(self):
        responses = [
            json.dumps({
                "claims": [
                    {"claim_id": "c1", "text": "PostgreSQL handles transactions.", "evidence_ids": ["audio_001"], "status": "supported"},
                    {
                        "claim_id": "c2",
                        "text": "The speaker explains the payment-service diagram.",
                        "evidence_ids": ["audio_001", "video_001"],
                        "requires_relationship": True,
                    },
                    {"claim_id": "c3", "text": "Fake claim.", "evidence_ids": ["audio_999"]},
                ]
            }),
            json.dumps({"status": "entailed", "explanation": "Direct quote in audio."}),
            json.dumps({"status": "entailed", "explanation": "Judge saw both items."}),
        ]
        client = GroqClient(api_key="test-key")
        with patch.object(client, "complete", side_effect=responses):
            ans = client.answer("How is PostgreSQL used?", self.evidence)

        self.assertFalse(ans.refused)
        self.assertEqual(ans.metadata["claim_verification_mode"], "structured_claims")
        self.assertIn("PostgreSQL handles transactions. [lecture.mp4 04:00]", ans.answer)
        self.assertIn("Unverified / uncertain: The speaker explains the payment-service diagram.", ans.answer)
        self.assertNotIn("Fake claim", ans.answer)
        self.assertEqual(ans.metadata["claim_summary"]["counts"][CLAIM_SUPPORTED], 1)
        self.assertEqual(ans.metadata["claim_summary"]["counts"][CLAIM_UNCERTAIN], 1)
        self.assertEqual(ans.metadata["claim_summary"]["counts"][CLAIM_INVALID_REFERENCE], 1)

        # Malformed non-refusal output fails closed to UNVERIFIED_PHRASE
        with patch.object(client, "complete", return_value="Unstructured prose answer."):
            bad = client.answer("How is PostgreSQL used?", self.evidence)
        self.assertEqual(bad.answer, UNVERIFIED_PHRASE)
        self.assertEqual(bad.metadata["claim_verification_mode"], "structured_parse_failed")

        # Exact refusal phrase passes through
        with patch.object(client, "complete", return_value=REFUSAL_PHRASE):
            ref = client.answer("Unknown?", self.evidence)
        self.assertTrue(ref.refused)
        self.assertEqual(ref.answer, REFUSAL_PHRASE)
        self.assertIn("semantic_stats", ans.metadata)

    def test_omitted_or_false_requires_relationship_cannot_bypass_check(self):
        # Omitted flag on multi-evidence claim MUST still enforce relationship validation
        omitted = verify_claim(
            {
                "text": "The speaker explains the displayed PostgreSQL diagram.",
                "evidence_ids": ["audio_001", "video_001"],
            },
            evidence_store=self.store,
            semantic_checker=_always_entailed,
        )
        self.assertEqual(omitted["status"], CLAIM_UNCERTAIN)
        self.assertFalse(omitted["relationship_valid"])
        self.assertEqual(omitted["relationship_dependencies"][0]["actual_status"], RelationshipStatus.POSSIBLE)

        # Explicit False flag MUST NOT bypass relationship validation either
        explicit_false = verify_claim(
            {
                "text": "The speaker explains the displayed PostgreSQL diagram.",
                "evidence_ids": ["audio_001", "video_001"],
                "requires_relationship": False,
            },
            evidence_store=self.store,
            semantic_checker=_always_entailed,
        )
        self.assertEqual(explicit_false["status"], CLAIM_UNCERTAIN)
        self.assertFalse(explicit_false["relationship_valid"])

    def test_minimal_connected_dependency_graph_and_bypass_guards(self):
        a = Evidence(id="a", content="Service A calls B.", modality="audio", source="t.mp4", start_s=0.0, end_s=5.0)
        b = Evidence(id="b", content="Service B writes to C.", modality="video_frame", source="t.mp4", start_s=3.0)
        c = Evidence(id="c", content="Database C stores rows.", modality="pdf", source="d.pdf", page=1)
        items = [a, b, c]
        build_edges(items, encoder=None, temporal_tolerance_s=6.0)
        set_relationship_status(items, "a", "b", RelationshipStatus.VERIFIED)
        set_relationship_status(items, "b", "c", RelationshipStatus.VERIFIED)
        store = {ev.id: ev for ev in items}

        # Connected minimal chain [(a,b), (b,c)] succeeds even though (a,c) is missing
        minimal_ok = verify_claim(
            {
                "text": "Service A reaches Database C through Service B.",
                "evidence_ids": ["a", "b", "c"],
                "relationship_dependencies": [
                    {"source": "a", "target": "b"},
                    {"source": "b", "target": "c"},
                ],
            },
            evidence_store=store,
            semantic_checker=_always_entailed,
        )
        self.assertEqual(minimal_ok["status"], CLAIM_SUPPORTED)
        self.assertTrue(minimal_ok["relationship_valid"])

        # Partial/disconnected dependencies [(a,b)] fail closed by checking all pairs
        partial = verify_claim(
            {
                "text": "Service A reaches Database C through Service B.",
                "evidence_ids": ["a", "b", "c"],
                "relationship_dependencies": [{"source": "a", "target": "b"}],
            },
            evidence_store=store,
            semantic_checker=_always_entailed,
        )
        self.assertEqual(partial["status"], CLAIM_UNCERTAIN)
        self.assertFalse(partial["relationship_valid"])

        # Unknown evidence ID inside relationship_dependencies fails closed
        bad_dep = verify_claim(
            {
                "text": "Service A calls B.",
                "evidence_ids": ["a", "b"],
                "relationship_dependencies": [{"source": "a", "target": "ghost_999"}],
            },
            evidence_store=store,
            semantic_checker=_always_entailed,
        )
        self.assertEqual(bad_dep["status"], CLAIM_UNCERTAIN)
        self.assertFalse(bad_dep["relationship_valid"])
        self.assertTrue(bad_dep["relationship_check"]["has_invalid_dependency"])

        # Rejected edge between remaining cited pair (a,c) still blocks even with connected chain
        set_relationship_status(items, "a", "c", RelationshipStatus.REJECTED)
        blocked_by_rejected = verify_claim(
            {
                "text": "Service A reaches Database C through Service B.",
                "evidence_ids": ["a", "b", "c"],
                "relationship_dependencies": [
                    {"source": "a", "target": "b"},
                    {"source": "b", "target": "c"},
                ],
            },
            evidence_store=store,
            semantic_checker=_always_entailed,
        )
        self.assertEqual(blocked_by_rejected["status"], CLAIM_UNSUPPORTED)
        self.assertTrue(blocked_by_rejected["relationship_check"]["has_rejected"])

    def test_order_independent_depends_on_cycles_and_duplicate_ids(self):
        set_relationship_status(self.evidence, "audio_001", "video_001", RelationshipStatus.VERIFIED)
        # c3 appears BEFORE c1 and c2; topological fixpoint pass resolves it
        ordered = verify_claims(
            [
                {
                    "claim_id": "c3",
                    "text": "Speaker explains PostgreSQL diagram.",
                    "evidence_ids": ["audio_001", "video_001"],
                    "depends_on": ["c1", "c2"],
                },
                {"claim_id": "c1", "text": "Audio mentions PostgreSQL.", "evidence_ids": ["audio_001"]},
                {"claim_id": "c2", "text": "Frame shows PostgreSQL.", "evidence_ids": ["video_001"]},
            ],
            evidence=self.evidence,
            semantic_checker=_always_entailed,
        )
        self.assertEqual([r["status"] for r in ordered], [CLAIM_SUPPORTED, CLAIM_SUPPORTED, CLAIM_SUPPORTED])

        # Cyclic depends_on fails closed
        cyclic = verify_claims(
            [
                {"claim_id": "x", "text": "Claim X.", "evidence_ids": ["audio_001"], "depends_on": ["y"]},
                {"claim_id": "y", "text": "Claim Y.", "evidence_ids": ["audio_001"], "depends_on": ["x"]},
            ],
            evidence=self.evidence,
            semantic_checker=_always_entailed,
        )
        self.assertEqual([r["status"] for r in cyclic], [CLAIM_UNCERTAIN, CLAIM_UNCERTAIN])

        # Duplicate claim_id cannot satisfy depends_on
        dup = verify_claims(
            [
                {"claim_id": "d1", "text": "Claim A.", "evidence_ids": ["audio_001"]},
                {"claim_id": "d1", "text": "Claim B.", "evidence_ids": ["audio_001"]},
                {"claim_id": "d2", "text": "Depends on d1.", "evidence_ids": ["audio_001"], "depends_on": ["d1"]},
            ],
            evidence=self.evidence,
            semantic_checker=_always_entailed,
        )
        self.assertEqual(dup[2]["status"], CLAIM_UNCERTAIN)

    def test_semantic_caching_call_budget_and_empty_claim_rejection(self):
        call_count = 0

        def counting_checker(claim_text, _items):
            nonlocal call_count
            call_count += 1
            return {"status": SEMANTIC_ENTAILED, "explanation": "ok"}

        stats = {}
        results = verify_claims(
            [
                {"text": "PostgreSQL handles transactions.", "evidence_ids": ["audio_001"]},
                {"text": "PostgreSQL handles transactions.", "evidence_ids": ["audio_001"]},
                {"text": "Second distinct claim.", "evidence_ids": ["audio_001"]},
                {"text": "   ", "evidence_ids": ["audio_001"]},
            ],
            evidence=self.evidence,
            semantic_checker=counting_checker,
            max_semantic_calls=1,
            stats_out=stats,
        )
        self.assertEqual(call_count, 1)
        self.assertEqual(stats["semantic_calls_made"], 1)
        self.assertEqual(stats["semantic_cache_hits"], 1)
        self.assertEqual(stats["semantic_budget_exceeded"], 1)
        self.assertEqual(results[0]["status"], CLAIM_SUPPORTED)
        self.assertEqual(results[1]["status"], CLAIM_SUPPORTED)
        # Budget exhaustion means verification was unavailable (uncertain), NOT unsupported.
        self.assertEqual(results[2]["status"], CLAIM_UNCERTAIN)
        self.assertFalse(results[2]["semantic_check"]["checked"])
        self.assertEqual(results[2]["semantic_check"]["error_kind"], "budget_exceeded")
        # Option B: omitted from final answer text while kept in verification metadata.
        reconstructed = reconstruct_answer(results, evidence_store=self.store)
        self.assertNotIn("Second distinct claim.", reconstructed)
        self.assertEqual(results[3]["status"], CLAIM_UNSUPPORTED)

    def test_verifier_failures_are_uncertain_omitted_and_not_cached(self):
        # 1. API/checker exception -> uncertain + checked=False + error_kind=checker_error
        def raising_checker(_c, _e):
            raise RuntimeError("Groq 503 unavailable")

        err_res = verify_claim(
            {"text": "PostgreSQL handles transactions.", "evidence_ids": ["audio_001"]},
            evidence_store=self.store,
            semantic_checker=raising_checker,
        )
        self.assertEqual(err_res["status"], CLAIM_UNCERTAIN)
        self.assertFalse(err_res["semantic_check"]["checked"])
        self.assertEqual(err_res["semantic_check"]["error_kind"], "checker_error")
        self.assertEqual(reconstruct_answer([err_res], evidence_store=self.store), UNVERIFIED_PHRASE)

        # 2. Malformed non-JSON output -> uncertain + malformed_output + omitted (Option B)
        bad_json_checker = make_llm_semantic_checker(lambda s, u: "definitely supported!")
        mal_res = verify_claim(
            {"text": "PostgreSQL handles transactions.", "evidence_ids": ["audio_001"]},
            evidence_store=self.store,
            semantic_checker=bad_json_checker,
        )
        self.assertEqual(mal_res["status"], CLAIM_UNCERTAIN)
        self.assertFalse(mal_res["semantic_check"]["checked"])
        self.assertEqual(mal_res["semantic_check"]["error_kind"], "malformed_output")
        self.assertEqual(reconstruct_answer([mal_res], evidence_store=self.store), UNVERIFIED_PHRASE)

        # 3. Invalid status & invalid response type -> uncertain (never unsupported)
        bad_status = verify_claim(
            {"text": "PostgreSQL handles transactions.", "evidence_ids": ["audio_001"]},
            evidence_store=self.store,
            semantic_checker=lambda c, e: {"status": "maybe", "explanation": "unsure"},
        )
        self.assertEqual(bad_status["status"], CLAIM_UNCERTAIN)
        self.assertFalse(bad_status["semantic_check"]["checked"])
        self.assertEqual(bad_status["semantic_check"]["error_kind"], "invalid_status")

        bad_type = verify_claim(
            {"text": "PostgreSQL handles transactions.", "evidence_ids": ["audio_001"]},
            evidence_store=self.store,
            semantic_checker=lambda c, e: 12345,
        )
        self.assertEqual(bad_type["status"], CLAIM_UNCERTAIN)
        self.assertFalse(bad_type["semantic_check"]["checked"])
        self.assertEqual(bad_type["semantic_check"]["error_kind"], "invalid_response_type")

        # 4. Transient failures are NOT cached across identical claims
        calls = 0

        def flaky_checker(_c, _e):
            nonlocal calls
            calls += 1
            if calls == 1:
                return {"status": SEMANTIC_INSUFFICIENT, "checked": False, "error_kind": "checker_error", "explanation": "temp error"}
            return {"status": SEMANTIC_ENTAILED, "explanation": "Recovered."}

        res_pair = verify_claims(
            [
                {"text": "PostgreSQL handles transactions.", "evidence_ids": ["audio_001"]},
                {"text": "PostgreSQL handles transactions.", "evidence_ids": ["audio_001"]},
            ],
            evidence=self.evidence,
            semantic_checker=flaky_checker,
        )
        self.assertEqual(calls, 2)
        self.assertEqual(res_pair[0]["status"], CLAIM_UNCERTAIN)
        self.assertEqual(res_pair[1]["status"], CLAIM_SUPPORTED)

    def test_minimal_connected_path_distinguishes_indirect_from_direct_relationship(self):
        a = Evidence(id="a", content="Service A calls Service B.", modality="audio", source="t.mp4", start_s=0.0, end_s=5.0)
        b = Evidence(id="b", content="Service B writes to Database C.", modality="video_frame", source="t.mp4", start_s=3.0)
        c = Evidence(id="c", content="Database C stores records.", modality="pdf", source="d.pdf", page=1)
        items = [a, b, c]
        build_edges(items, encoder=None, temporal_tolerance_s=6.0)
        set_relationship_status(items, "a", "b", RelationshipStatus.VERIFIED)
        set_relationship_status(items, "b", "c", RelationshipStatus.VERIFIED)
        store = {ev.id: ev for ev in items}

        seen_prompts = []

        def capturing_complete(_sys_p, usr_p):
            seen_prompts.append(usr_p)
            return json.dumps({"status": SEMANTIC_INSUFFICIENT, "explanation": "Path does not establish direct write."})

        llm_judge = make_llm_semantic_checker(capturing_complete)

        # Multi-hop path records `minimal_connected_path` and forwards indirect pairs to the judge
        path_res = verify_claim(
            {
                "text": "Service A directly writes to Database C.",
                "evidence_ids": ["a", "b", "c"],
                "relationship_dependencies": [
                    {"source": "a", "target": "b"},
                    {"source": "b", "target": "c"},
                ],
            },
            evidence_store=store,
            semantic_checker=llm_judge,
        )
        self.assertEqual(path_res["relationship_check"]["connectivity_mode"], "minimal_connected_path")
        self.assertEqual(path_res["relationship_check"]["indirect_pairs"], [("a", "c")])
        self.assertIn("Indirect only (NOT directly verified): [a-c]", seen_prompts[0])
        self.assertEqual(path_res["status"], CLAIM_UNSUPPORTED)

        # Explicitly declaring `relationship_type="direct"` enforces direct pairwise verification
        direct_res = verify_claim(
            {
                "text": "Service A directly writes to Database C.",
                "evidence_ids": ["a", "b", "c"],
                "relationship_type": "direct",
                "relationship_dependencies": [
                    {"source": "a", "target": "b"},
                    {"source": "b", "target": "c"},
                ],
            },
            evidence_store=store,
            semantic_checker=_always_entailed,
        )
        self.assertEqual(direct_res["status"], CLAIM_UNCERTAIN)
        self.assertFalse(direct_res["relationship_valid"])
        self.assertEqual(direct_res["relationship_check"]["connectivity_mode"], "unverified")

    def test_groq_client_blocks_multi_evidence_claim_without_flag(self):
        responses = [
            json.dumps({
                "claims": [
                    {
                        "claim_id": "c1",
                        "text": "The speaker explains the diagram.",
                        "evidence_ids": ["audio_001", "video_001"],
                    }
                ]
            }),
            json.dumps({"status": "entailed", "explanation": "Entailed if relationship held."}),
        ]
        client = GroqClient(api_key="test-key")
        with patch.object(client, "complete", side_effect=responses):
            ans = client.answer("Does the speaker explain the diagram?", self.evidence)
        self.assertEqual(ans.metadata["claim_results"][0]["status"], CLAIM_UNCERTAIN)
        self.assertFalse(ans.metadata["claim_results"][0]["relationship_valid"])
        self.assertIn("Unverified / uncertain:", ans.answer)


if __name__ == "__main__":
    unittest.main()
