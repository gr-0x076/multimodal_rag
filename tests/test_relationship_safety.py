"""
Tests for ContextMesh relationship safety, structured edge records,
human verification/rejection persistence, overlap deduplication, and
query-supported graph expansion.
"""

import re
import sys
import unittest
from pathlib import Path

import numpy as np

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from knowledge.schema import Evidence
from knowledge.relationships import (
    RelationshipStatus,
    build_edges,
    get_relationship_record,
    get_relationship_status,
    one_hop_expand,
    set_relationship_status,
)
from retrieval.search import ContextMeshRetriever


class _FakeEncoder:
    """Deterministic bag-of-words encoder for offline relationship tests."""

    def __init__(self):
        self.vocab = [
            "postgresql", "postgres", "database", "transactions", "payment",
            "redis", "cache", "caching", "latency", "queue", "kafka",
            "kubernetes", "docker", "graphql", "schema",
        ]

    def encode(self, texts, normalize_embeddings=True):
        vecs = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for i, text in enumerate(texts):
            words = set(re.findall(r"[a-z0-9]+", text.lower()))
            for j, tok in enumerate(self.vocab):
                if tok in words:
                    vecs[i, j] = 1.0
            if normalize_embeddings:
                norm = np.linalg.norm(vecs[i])
                if norm > 0:
                    vecs[i] /= norm
        return vecs


class _FakeVisualRetriever:
    def __init__(self, scores_by_id):
        self.scores_by_id = scores_by_id

    def rank(self, query, images):
        ranked = [(eid, self.scores_by_id.get(eid, 0.0)) for eid, _ in images]
        ranked.sort(key=lambda pair: pair[1], reverse=True)
        return ranked


class TestRelationshipSafety(unittest.TestCase):
    def test_temporal_relationships_remain_possible(self):
        audio = Evidence(
            id="audio_1",
            content="PostgreSQL handles our transactions.",
            modality="audio",
            source="lecture.mp4",
            start_s=240.0,
            end_s=260.0,
        )
        frame = Evidence(
            id="frame_1",
            content="[Frame at 04:10] (no extractable text)",
            modality="video_frame",
            source="lecture.mp4",
            start_s=250.0,
        )
        build_edges([audio, frame], encoder=None, temporal_tolerance_s=6.0)

        rec = get_relationship_record(audio, "frame_1")
        self.assertIsNotNone(rec)
        self.assertEqual(rec["status"], RelationshipStatus.POSSIBLE)
        self.assertTrue(rec["signals"]["temporal_proximity"])
        self.assertFalse(rec["signals"]["explicit_reference"])

    def test_temporal_proximity_alone_does_not_qualify_neighbor(self):
        audio = Evidence(
            id="audio_pg",
            content="PostgreSQL handles transactions cleanly.",
            modality="audio",
            source="lecture.mp4",
            start_s=10.0,
            end_s=30.0,
        )
        unrelated_frame = Evidence(
            id="frame_unrelated",
            content="[Frame at 00:15] (no extractable text)",
            modality="video_frame",
            source="lecture.mp4",
            start_s=15.0,
        )
        relevant_pdf = Evidence(
            id="pdf_pg",
            content="PostgreSQL database storage notes.",
            modality="pdf",
            source="arch.pdf",
            page=1,
        )
        distractor_b = Evidence(
            id="pdf_2",
            content="Kubernetes orchestrates containers.",
            modality="pdf",
            source="arch.pdf",
            page=2,
        )
        encoder = _FakeEncoder()
        evidence = [audio, relevant_pdf, distractor_b, unrelated_frame]
        build_edges(evidence, encoder=encoder, temporal_tolerance_s=6.0)
        self.assertIn("frame_unrelated", audio.relationships)

        retriever = ContextMeshRetriever(evidence=evidence, encoder=encoder)
        flat = retriever.retrieve_with_scores("PostgreSQL transactions", top_k=2, use_graph=False)
        self.assertEqual([ev.id for ev in flat.evidence], ["audio_pg", "pdf_pg"])

        res = retriever.retrieve_with_scores("PostgreSQL transactions", top_k=2, use_graph=True)
        retrieved_ids = [ev.id for ev in res.evidence]
        self.assertEqual(retrieved_ids[0], "audio_pg")
        self.assertNotIn("frame_unrelated", retrieved_ids)
        self.assertEqual(res.expanded_ids, [])

    def test_semantically_relevant_neighbor_can_qualify(self):
        audio = Evidence(
            id="audio_pg",
            content="PostgreSQL handles transactions cleanly.",
            modality="audio",
            source="lecture.mp4",
            start_s=10.0,
            end_s=30.0,
        )
        relevant_frame = Evidence(
            id="frame_pg",
            content="[Frame at 00:15] PostgreSQL database transactions diagram.",
            modality="video_frame",
            source="lecture.mp4",
            start_s=15.0,
        )
        distractor_a = Evidence(
            id="pdf_1",
            content="PostgreSQL payment service overview.",
            modality="pdf",
            source="arch.pdf",
            page=1,
        )
        distractor_b = Evidence(
            id="pdf_2",
            content="Kafka queue handles async messages.",
            modality="pdf",
            source="arch.pdf",
            page=2,
        )
        encoder = _FakeEncoder()
        evidence = [audio, distractor_a, distractor_b, relevant_frame]
        build_edges(evidence, encoder=encoder, temporal_tolerance_s=6.0, semantic_threshold=0.5)

        rec = get_relationship_record(audio, "frame_pg")
        self.assertEqual(rec["status"], RelationshipStatus.POSSIBLE)
        self.assertIsNotNone(rec["signals"]["semantic_similarity"])

        retriever = ContextMeshRetriever(evidence=evidence, encoder=encoder)
        res = retriever.retrieve_with_scores("PostgreSQL transactions", top_k=2, use_graph=True)
        self.assertIn("frame_pg", [ev.id for ev in res.evidence])

    def test_visually_relevant_frame_can_qualify_despite_sparse_ocr(self):
        import tempfile, os
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            frame_path = os.path.join(tmp, "frame_15.png")
            Image.new("RGB", (64, 64), color=(255, 255, 255)).save(frame_path)

            audio = Evidence(
                id="audio_pg",
                content="PostgreSQL handles transactions cleanly.",
                modality="audio",
                source="lecture.mp4",
                start_s=10.0,
                end_s=30.0,
            )
            sparse_frame = Evidence(
                id="frame_sparse",
                content="[Frame at 00:15] (no extractable text)",
                modality="video_frame",
                source="lecture.mp4",
                start_s=15.0,
                metadata={"frame_path": frame_path},
            )
            distractor = Evidence(
                id="pdf_1",
                content="PostgreSQL database deployment notes.",
                modality="pdf",
                source="arch.pdf",
                page=1,
            )
            encoder = _FakeEncoder()
            evidence = [audio, distractor, sparse_frame]
            build_edges(evidence, encoder=encoder, temporal_tolerance_s=6.0)

            visual = _FakeVisualRetriever({"frame_sparse": 0.85})
            retriever = ContextMeshRetriever(
                evidence=evidence,
                encoder=encoder,
                visual_retriever=visual,
            )
            flat = retriever.retrieve_with_scores(
                "PostgreSQL transactions",
                top_k=2,
                use_graph=False,
                use_visual=False,
            )
            self.assertNotIn("frame_sparse", [ev.id for ev in flat.evidence])

            res = retriever.retrieve_with_scores(
                "PostgreSQL transactions",
                top_k=2,
                use_graph=True,
                use_visual=True,
            )
            self.assertIn("frame_sparse", [ev.id for ev in res.evidence])

    def test_entity_based_relationships_remain_possible(self):
        audio = Evidence(
            id="audio_1",
            content="We deployed Redis yesterday.",
            modality="audio",
            source="talk.mp4",
            start_s=0.0,
            end_s=10.0,
            entities=["Redis"],
        )
        pdf = Evidence(
            id="pdf_1",
            content="Redis cache configuration details.",
            modality="pdf",
            source="spec.pdf",
            page=1,
            entities=["Redis"],
        )
        build_edges([audio, pdf], encoder=None, entity_min_overlap=1)

        rec = get_relationship_record(audio, "pdf_1")
        self.assertIsNotNone(rec)
        self.assertEqual(rec["status"], RelationshipStatus.POSSIBLE)
        self.assertTrue(rec["signals"]["entity_overlap"])
        self.assertEqual(rec["signals"]["shared_entities"], ["redis"])

    def test_same_modality_entity_matching_does_not_create_edge(self):
        pdf_a = Evidence(
            id="pdf_1",
            content="Redis cache layer overview.",
            modality="pdf",
            source="spec.pdf",
            page=1,
            entities=["Redis"],
        )
        pdf_b = Evidence(
            id="pdf_2",
            content="Redis eviction policy specification.",
            modality="pdf",
            source="spec.pdf",
            page=2,
            entities=["Redis"],
        )
        build_edges([pdf_a, pdf_b], encoder=None, entity_min_overlap=1)
        self.assertEqual(pdf_a.relationships, [])
        self.assertEqual(pdf_b.relationships, [])

    def test_human_verified_and_rejected_decisions_persist_across_rebuilds(self):
        audio = Evidence(
            id="audio_1",
            content="PostgreSQL handles transactions.",
            modality="audio",
            source="lecture.mp4",
            start_s=10.0,
            end_s=20.0,
        )
        frame_verified = Evidence(
            id="frame_v",
            content="[Frame at 00:12] PostgreSQL schema.",
            modality="video_frame",
            source="lecture.mp4",
            start_s=12.0,
        )
        frame_rejected = Evidence(
            id="frame_r",
            content="[Frame at 00:14] Unrelated slide.",
            modality="video_frame",
            source="lecture.mp4",
            start_s=14.0,
        )
        nodes = [audio, frame_verified, frame_rejected]
        build_edges(nodes, encoder=None, temporal_tolerance_s=6.0)

        set_relationship_status(nodes, "audio_1", "frame_v", RelationshipStatus.VERIFIED, explicit_reference=True)
        set_relationship_status(nodes, "audio_1", "frame_r", RelationshipStatus.REJECTED, note="Wrong slide")

        # Rebuild graph and confirm both decisions persist
        build_edges(nodes, encoder=None, temporal_tolerance_s=6.0, preserve_decisions=True)
        self.assertEqual(get_relationship_status(audio, "frame_v"), RelationshipStatus.VERIFIED)
        self.assertEqual(get_relationship_status(audio, "frame_r"), RelationshipStatus.REJECTED)
        self.assertIn("frame_v", audio.relationships)
        self.assertNotIn("frame_r", audio.relationships)

        expanded = one_hop_expand([audio], nodes, max_per_hit=5)
        self.assertEqual([ev.id for ev in expanded], ["frame_v"])

    def test_evidence_schema_explicit_spans_nullable_confidence_and_validation(self):
        ev = Evidence(
            id="ev_1",
            content="Sample content",
            modality="audio",
            source="talk.mp4",
            start_s=5.0,
            end_s=15.0,
        )
        self.assertIsNone(ev.confidence)
        self.assertEqual(ev.timestamp, 5.0)
        self.assertEqual(ev.temporal_span(), (5.0, 15.0))

        roundtrip = Evidence.from_dict(ev.to_dict())
        self.assertIsNone(roundtrip.confidence)
        self.assertEqual(roundtrip.start_s, 5.0)
        self.assertEqual(roundtrip.end_s, 15.0)

        with self.assertRaises(ValueError):
            Evidence(
                id="bad_span",
                content="Oops",
                modality="audio",
                source="talk.mp4",
                start_s=20.0,
                end_s=10.0,
            )
        with self.assertRaises(ValueError):
            Evidence(
                id="bad_conf",
                content="Oops",
                modality="pdf",
                source="doc.pdf",
                page=1,
                confidence=1.5,
            )

    def test_overlapping_audio_windows_are_deduplicated(self):
        w1 = Evidence(
            id="a1",
            content="Redis caching reduces database load and latency.",
            modality="audio",
            source="talk.mp4",
            start_s=0.0,
            end_s=30.0,
        )
        w2 = Evidence(
            id="a2",
            content="Redis caching reduces database load and latency under spikes.",
            modality="audio",
            source="talk.mp4",
            start_s=5.0,
            end_s=35.0,
        )
        w3 = Evidence(
            id="a3",
            content="Kafka queue decouples background billing jobs.",
            modality="audio",
            source="talk.mp4",
            start_s=60.0,
            end_s=90.0,
        )
        encoder = _FakeEncoder()
        retriever = ContextMeshRetriever(evidence=[w1, w2, w3], encoder=encoder)
        deduped = retriever.retrieve("Redis caching database load", top_k=2, deduplicate_overlapping=True)
        deduped_ids = [ev.id for ev in deduped]
        self.assertFalse("a1" in deduped_ids and "a2" in deduped_ids)
        self.assertIn("a3", deduped_ids)


if __name__ == "__main__":
    unittest.main()
