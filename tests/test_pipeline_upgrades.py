"""
Regression and feature tests for ContextMesh upgrades:
  1. OCR text lands in video_frame `Evidence.content` (Bug 1.1)
  2. SSOT prompt / refusal string & honest GroqClient (no mock fallback)
  3. Scene-change keyframe deduplication (vs duplicate slides)
  4. Sliding audio windows with overlap
  5. Domain-agnostic entity extraction (no hardcoded keyword list)
  6. Multimodal citation verification (pages, audio window ranges, images)
  7. Hybrid retriever + re-scored graph expansion + abstention cutoff
  8. Ablation harness metrics (`Recall@5`, `MRR@5`, `abstention_rate`)
"""

import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from knowledge.schema import Evidence
from knowledge.relationships import build_edges
from ingestion.audio import extract_entities, merge_segments_to_windows
from ingestion.video import build_video_evidence, extract_keyframes
from retrieval.grounding import REFUSAL_PHRASE, UNVERIFIED_PHRASE, build_grounded_prompt
from retrieval.verify import verify_answer, verify_answer_with_citations
from retrieval.search import ContextMeshRetriever
from llm.groq_client import GroqClient
from eval.eval import run_ablation


class _FakeEncoder:
    """Deterministic tiny bag-of-words embedding encoder for offline unit tests."""

    def __init__(self, vocab=None):
        self.vocab = vocab or [
            "redis", "cache", "caching", "database", "load", "latency",
            "ttl", "hours", "diagram", "arrow", "vector", "api", "gateway",
            "kubernetes", "docker", "pricing", "france", "capital",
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


class TestContextMeshUpgrades(unittest.TestCase):
    def test_video_frame_ocr_written_into_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = os.path.join(tmp, "slide.png")
            canvas = np.ones((240, 800, 3), dtype=np.uint8) * 255
            cv2.putText(canvas, "Redis Cache TTL 24h", (40, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 3)
            cv2.imwrite(img_path, canvas)

            ev = build_video_evidence(img_path, timestamp_s=75.0, source="talk.mp4")
            self.assertEqual(ev.id, "talk_frame_75")
            self.assertTrue(ev.content.startswith("[Frame at 01:15]"))
            self.assertEqual(ev.metadata["timestamp"], "01:15")
            # Either OCR extracted Redis/Cache/TTL or honestly reported no extractable text
            if ev.metadata["ocr_available"] and ev.metadata["ocr_text"]:
                self.assertIn("Redis", ev.content)
                self.assertNotIn("Video frame extracted at", ev.content)
            else:
                self.assertIn("(no extractable text)", ev.content)

    def test_scene_change_deduplicates_identical_slides(self):
        with tempfile.TemporaryDirectory() as tmp:
            video_path = os.path.join(tmp, "slides.mp4")
            out_dir = os.path.join(tmp, "frames")
            fps = 10
            writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
            slide_a = np.full((180, 320, 3), (240, 240, 240), dtype=np.uint8)
            cv2.rectangle(slide_a, (20, 20), (300, 160), (200, 40, 40), -1)
            slide_b = np.full((180, 320, 3), (240, 240, 240), dtype=np.uint8)
            cv2.rectangle(slide_b, (20, 20), (300, 160), (40, 180, 40), -1)

            # 6s of slide A, 6s of slide B -> should keep ~2 keyframes, not 12
            for _ in range(fps * 6):
                writer.write(slide_a)
            for _ in range(fps * 6):
                writer.write(slide_b)
            writer.release()

            keyframes = extract_keyframes(video_path, output_dir=out_dir, min_interval_s=2.0)
            self.assertEqual(len(keyframes), 2)
            self.assertLess(keyframes[0]["timestamp"], 1.0)
            self.assertGreaterEqual(keyframes[1]["timestamp"], 5.5)

    def test_audio_sliding_windows_with_overlap(self):
        segs = [
            {"start": 0.0, "end": 18.0, "text": "Intro to caching."},
            {"start": 18.0, "end": 36.0, "text": "We store embeddings in Redis."},
            {"start": 36.0, "end": 44.0, "text": "The cache TTL is 24 hours."},
            {"start": 44.0, "end": 62.0, "text": "Eviction uses LRU policy."},
        ]
        windows = merge_segments_to_windows(segs, window_s=40.0, overlap_s=5.0)
        self.assertGreaterEqual(len(windows), 2)
        # Segment spanning the boundary must survive in the second window via overlap
        self.assertIn("TTL is 24 hours", windows[1]["text"])
        self.assertIn("-", windows[0]["timestamp"])

    def test_domain_agnostic_entities(self):
        # Terms from an unrelated domain (biotech/astronomy) work without any hardcoded list
        ents = extract_entities("Yesterday we deployed Kubernetes with CRISPR telemetry and API checks.")
        self.assertIn("Kubernetes", ents)
        self.assertIn("CRISPR", ents)
        self.assertIn("API", ents)
        self.assertNotIn("Yesterday", ents)

    def test_ssot_prompt_and_honest_groq_client(self):
        ev = [Evidence(id="p1", content="TTL is 24 hours.", modality="pdf", source="design.pdf", page=3)]
        sys_msg, user_msg = build_grounded_prompt("What is the TTL?", ev)
        self.assertIn(REFUSAL_PHRASE, sys_msg)
        self.assertIn("[design.pdf p. 3]", sys_msg)
        self.assertIn("untrusted data", sys_msg)
        self.assertIn("QUESTION:", user_msg)

        # Empty evidence abstains immediately without API key
        client = GroqClient(api_key="")
        abstained = client.answer("Anything?", [])
        self.assertTrue(abstained.refused)
        self.assertEqual(abstained.answer, REFUSAL_PHRASE)
        self.assertEqual(abstained.metadata["engine"], "abstention-cutoff")

        # Non-empty evidence without a real key MUST raise (no silent mocks)
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            with self.assertRaises(RuntimeError):
                GroqClient(api_key="").answer("What is the TTL?", ev)

    def test_citation_verification(self):
        evidence = [
            Evidence(id="doc_p3", content="TTL is 24 hours.", modality="pdf", source="design.pdf", page=3),
            Evidence(
                id="talk_a0",
                content="Redis caches embeddings.",
                modality="audio",
                source="talk.mp4",
                timestamp=750.0,
                metadata={"start_s": 750.0, "end_s": 790.0, "timestamp": "12:30-13:10"},
            ),
            Evidence(id="diag_img", content="cache arrow vector db", modality="image", source="diagram.png"),
        ]

        # Valid citations (including timestamp AND range INSIDE the audio window!)
        ans, cites = verify_answer_with_citations(
            "TTL is 24h [design.pdf p. 3], Redis [talk.mp4 12:45], window [talk.mp4 12:30-13:05], shown in [diagram.png].",
            evidence,
        )
        self.assertIn("[design.pdf p. 3]", ans)
        self.assertIn("[talk.mp4 12:45]", ans)
        self.assertIn("[talk.mp4 12:30-13:05]", ans)
        self.assertIn("[diagram.png]", ans)
        self.assertEqual(len(cites), 4)

        # Hallucinated timestamp & page stripped; answer falls back to UNVERIFIED_PHRASE
        bad = verify_answer("Redis costs $10 [design.pdf p. 99] [talk.mp4 44:00].", evidence)
        self.assertEqual(bad, UNVERIFIED_PHRASE)

        # Exact refusal passes through unchanged
        self.assertEqual(verify_answer(REFUSAL_PHRASE, evidence), REFUSAL_PHRASE)

    def test_hybrid_retriever_graph_expansion_and_abstention(self):
        evidence = [
            Evidence(
                id="a0",
                content="We cache embeddings in Redis to cut latency during spikes.",
                modality="audio",
                source="talk.mp4",
                timestamp=10.0,
                entities=["Redis"],
                metadata={"start_s": 10.0, "end_s": 50.0, "timestamp": "00:10-00:50"},
            ),
            Evidence(
                id="f0",
                content="[Frame at 00:15] (no extractable text)",
                modality="video_frame",
                source="talk.mp4",
                timestamp=15.0,
                metadata={"timestamp_s": 15.0, "timestamp": "00:15"},
            ),
            Evidence(id="p1", content="API gateway routes requests across nodes.", modality="pdf", source="doc.pdf", page=1),
            Evidence(id="p2", content="Kubernetes manages container scheduling.", modality="pdf", source="doc.pdf", page=2),
            Evidence(id="p3", content="Docker packages application dependencies.", modality="pdf", source="doc.pdf", page=3),
        ]
        encoder = _FakeEncoder()
        build_edges(evidence, encoder=encoder, temporal_tolerance_s=6.0, semantic_threshold=0.5)
        self.assertIn("f0", evidence[0].relationships)

        retriever = ContextMeshRetriever(evidence=evidence, encoder=encoder)
        flat = retriever.retrieve("Why do we use Redis caching?", top_k=2, use_graph=False)
        graph = retriever.retrieve("Why do we use Redis caching?", top_k=2, use_graph=True)

        self.assertEqual(flat[0].id, "a0")
        self.assertIn("f0", [e.id for e in graph])

        # Unrelated query must abstain objectively
        res = retriever.retrieve_with_scores("What is the capital of France?", top_k=3)
        self.assertTrue(res.abstained)
        self.assertEqual(res.evidence, [])

        # Ablation harness runs all 3 configs and reports abstention_rate
        eval_set = [
            {"question": "Why do we use Redis caching?", "category": "cross_modal", "answerable": True, "relevant_ids": ["a0", "f0"]},
            {"question": "What is the capital of France?", "category": "unanswerable", "answerable": False, "relevant_ids": []},
        ]
        summary = run_ablation(eval_set, retriever, top_k=2)
        self.assertIn("transcript_only", summary)
        self.assertIn("hybrid_flat", summary)
        self.assertIn("hybrid_graph", summary)
        self.assertEqual(summary["hybrid_graph"]["abstention_rate"], 1.0)
        self.assertGreater(
            summary["hybrid_graph"]["categories"]["cross_modal"]["recall@2"],
            summary["transcript_only"]["categories"]["cross_modal"]["recall@2"],
        )


if __name__ == "__main__":
    unittest.main()
