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


if __name__ == "__main__":
    unittest.main()
