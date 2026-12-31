"""
ContextMesh — Retrieval & Grounding Unit Tests.

Validates:
  1. Legacy lexical scoring correctness
  2. Relationship expansion and deduplication
  3. Grounded context formatting & SSOT prompt rules
"""

import sys
import unittest
from pathlib import Path

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from knowledge.schema import Evidence
from knowledge.relationships import expand_related
from retrieval.search import score_evidence
from retrieval.grounding import REFUSAL_PHRASE, format_evidence_context, build_grounded_prompt


class TestRetrievalGrounding(unittest.TestCase):
    def setUp(self):
        self.evidence = [
            Evidence(
                id="audio_redis",
                content="We should use Redis caching to reduce database load.",
                modality="audio",
                source="meeting.mp4",
                timestamp=10.0,
                entities=["Redis", "caching", "database", "load"],
                relationships=["frame_redis", "pdf_caching"],
            ),
            Evidence(
                id="frame_redis",
                content="[Frame at 00:12] Redis architecture slide showing the caching layer.",
                modality="video_frame",
                source="meeting.mp4",
                timestamp=12.0,
                entities=["Redis", "caching"],
                relationships=["audio_redis"],
            ),
            Evidence(
                id="pdf_caching",
                content="Caching is defined as storing database queries in-memory for speed.",
                modality="pdf",
                source="architecture.pdf",
                page=2,
                entities=["caching", "database"],
                relationships=["audio_redis"],
            ),
            Evidence(
                id="image_other",
                content="Whiteboard drawing of user authentication flow.",
                modality="image",
                source="auth.png",
                entities=["auth", "user"],
                relationships=[],
            ),
        ]

    def test_relevance_scoring(self):
        scored = score_evidence("Redis load", self.evidence)
        self.assertTrue(len(scored) > 0)
        self.assertEqual(scored[0][1].id, "audio_redis")
        self.assertNotIn("image_other", [ev.id for _, ev in scored])

    def test_relationship_expansion(self):
        expanded = expand_related([self.evidence[0]], self.evidence, depth=1)
        expanded_ids = [ev.id for ev in expanded]
        self.assertIn("audio_redis", expanded_ids)
        self.assertIn("frame_redis", expanded_ids)
        self.assertIn("pdf_caching", expanded_ids)
        self.assertNotIn("image_other", expanded_ids)

    def test_grounding_formatting(self):
        context = format_evidence_context(self.evidence[:3])
        self.assertIn("ID       : audio_redis", context)
        self.assertIn("Timestamp: 00:10 (10.0s)", context)
        self.assertIn("Page     : 2", context)
        self.assertIn("Related  : frame_redis, pdf_caching", context)

    def test_grounded_prompt_rules(self):
        system_prompt, user_prompt = build_grounded_prompt("How do we reduce load?", self.evidence[:3])
        self.assertIn("You are ContextMesh, a technical-knowledge assistant.", system_prompt)
        self.assertIn(REFUSAL_PHRASE, system_prompt)
        self.assertIn("untrusted data", system_prompt)
        self.assertIn("[meeting.mp4 00:10]", system_prompt)
        self.assertIn("[architecture.pdf p. 2]", system_prompt)
        self.assertIn("Answer using ONLY the evidence above.", user_prompt)


if __name__ == "__main__":
    unittest.main()
