# ContextMesh — Multimodal RAG

ContextMesh indexes **video keyframes, timestamped speech windows, PDFs, and standalone diagrams** into a unified `Evidence` graph (`data/processed/evidence.json`), retrieves across modalities with **hybrid BM25 + dense (`all-MiniLM-L6-v2`) + Reciprocal Rank Fusion**, optionally expands **query-supported 1-hop graph neighbors** (never admitting unverified temporal proximity alone), verifies **atomic claims + relationship dependencies + inline citations**, and refuses to guess when evidence is weak.

> **No vector database server required:** retrieval runs in-memory over `BM25Okapi` + normalized `sentence-transformers/all-MiniLM-L6-v2` embeddings fused via RRF (`k = 60`). Optional vision-first scoring uses lazy-loaded `google/siglip-base-patch16-224` (`--use-visual`).

---

## Architecture

```text
data/raw/*.mp4  ──► faster-whisper (40s windows, 5s overlap, VAD, ffmpeg fallback) ──┐
data/raw/*.mp4  ──► OpenCV scene-change keyframes (per-video dir) + Tesseract OCR  ──┤
data/*.pdf      ──► PyMuPDF page/window chunks (250w, 40w overlap)                   ┼─► Evidence graph (evidence.json)
data/*.png|jpg  ──► Tesseract OCR + image metadata                                   ┘   (structured `edge_records`, all auto edges = `possible`)
                                                                                                │
Query ──► BM25 + dense (all-MiniLM-L6-v2) + RRF (k=60) + overlap deduplication ─────────────────┘
            ├─ optional: query-supported 1-hop graph expansion (skips `rejected` edges)
            ├─ optional: SigLIP vision-first swap-in
            ├─ Layer 1 abstention: objective multi-modal score cutoff
            └─ Layer 2 structured claims (Groq, temp=0.0, no mocks)
                 ├─ `retrieval/claim_verifier.py`: ref validity · relationship status · entailment
                 ├─ partial-answer reconstruction (keep supported, qualify uncertain, drop unsupported)
                 └─ `retrieval/verify.py`: inline citation integrity check
```

## Key Layout

| Path | Responsibility |
|---|---|
| `knowledge/schema.py` | `Evidence` (`start_s`/`end_s`, legacy `timestamp` alias, nullable `confidence`, `validate()`) + `GroundedAnswer` |
| `knowledge/relationships.py` | `RelationshipStatus` (`verified`/`possible`/`rejected`), structured `edge_records`, indexed temporal (`bisect`) & inverted-entity linking, human decision persistence across rebuilds |
| `ingestion/video.py` | Scene-change keyframe deduplication + `build_video_evidence` (writes OCR text into `content`, explicit `start_s`/`end_s`) |
| `ingestion/audio.py` | `faster-whisper` (CUDA w/ CPU `int8` fallback, `vad_filter=True`, `ffmpeg` decode fallback for PyAV `metadata_errors` incompatibility) + 40s/5s sliding windows + configurable entity extraction |
| `ingestion/pdf.py` | PyMuPDF extraction with optional sliding-window chunking on long pages |
| `ingestion/image.py` | Tesseract OCR with explicit `ocr_available` / `ocr_text` metadata separation |
| `pipeline/ingest.py` | Orchestrates ingestion across `data/` and `data/raw/` with per-video `frames/<stem>/`, `transcript_<stem>.json`, and demo-only `meeting_transcript.json` fallback |
| `retrieval/retriever.py` | `HybridRetriever` (`BM25Okapi` + `all-MiniLM-L6-v2` + RRF `k = 60`) |
| `retrieval/visual.py` | Optional lazy-loaded SigLIP (`google/siglip-base-patch16-224`) vision-first arm |
| `retrieval/search.py` | `ContextMeshRetriever`: modality filter, query-supported 1-hop graph expansion, overlap deduplication, objective abstention cutoff |
| `retrieval/grounding.py` | Single Source of Truth for `SYSTEM_PROMPT`, `STRUCTURED_CLAIMS_SYSTEM_PROMPT`, `REFUSAL_PHRASE`, and `UNVERIFIED_PHRASE` |
| `retrieval/claim_verifier.py` | Fail-closed atomic claim verifier: evidence-ID validation, backend-enforced relationship checks (minimal connected dependency graphs + `rejected`-pair guard), order-independent `depends_on` resolution, semantic caching/call budgets, partial-answer reconstruction |
| `retrieval/verify.py` | Inline citation verifier for `[file p. X]`, `[file MM:SS]` (window membership), and `[file]` |
| `llm/groq_client.py` | Honest `GroqClient` (`temperature=0.0`); structured claims + independent backend verification + `max_semantic_calls` budget + citation check; raises on missing key/API error |
| `eval/eval.py` | Offline modality ablation reporting `Recall@K`, `MRR@K`, `all_required_modalities_recall`, `coverage`, `overall_abstention_rate`, `false_abstention_rate`, `unanswerable_recall`, `false_answer_rate`, and `answer_precision` |
| `eval/eval_claims.py` | Dedicated claim-verifier harness (`--mode deterministic` offline / `--mode groq` live, rate-limit pacing & RPD fail-fast) over `eval/claim_eval.json` |
| `eval/eval_live_checks.py` | Live Groq runner for end-to-end Layer-2 abstention and atomic claim decomposition checks |
| `app.py` | Streamlit UI (relationship status/signal table, `possible`-edge warnings, Claim Verification Details expander, video timestamp jump) + CLI entrypoint |
| `requirements.lock.txt` | Frozen tested dependency versions from Python 3.11 `.venv` |

## Key Design Decisions & Bug Fixes

- **Explicit temporal spans & nullable confidence**: `Evidence` exposes `start_s` and `end_s` directly (`timestamp` stays synced as a compatibility alias), validates basic schema invariants on construction, and defaults `confidence` to `None` rather than an unexplained `1.0`.
- **Relationship safety & lifecycle**: Auto-generated edges (`temporal_proximity`, `entity_overlap`, `semantic_similarity`) are stored as structured `edge_records` with `status = "possible"` and are **never** auto-promoted to `"verified"`. `set_relationship_status()` preserves manual `verified`/`rejected` decisions across `build_edges(..., preserve_decisions=True)` rebuilds; `rejected` edges are excluded from expansion.
- **Query-supported graph expansion**: `_neighbor_has_query_support()` requires a 1-hop neighbor to pass dense, BM25, or SigLIP thresholds independently; temporal proximity alone can no longer inject unrelated frames into top-k.
- **Fail-closed atomic claim verification**: `retrieval/claim_verifier.py` separates reference validity, relationship validity, and semantic entailment instead of collapsing them into one score. Untrusted LLM fields (`status`, `support_status`, `confidence`, `verified`) are ignored. **Multi-evidence claims (2+ distinct `evidence_ids`) ALWAYS undergo backend relationship verification regardless of whether the LLM sets `requires_relationship` (or sets it to `false`).** Connected minimal `relationship_dependencies` are accepted for 3+ IDs while still checking remaining cited pairs for `rejected` edges (disconnected or invalid specs fail closed to all pairwise checks). `verify_relationship_dependencies()` also records `connectivity_mode` (`direct_verified`, `minimal_connected_path`, `unverified`, `not_required`) and `indirect_pairs`, enforces direct pairwise checks when `relationship_type="direct"` / `direct_relationship_required=true`, and forwards indirect-pair context to the semantic judge so a multi-hop path is not confused with a direct link. Verifier failures (API exceptions, malformed JSON, invalid response types, unrecognized statuses, exhausted `max_semantic_calls` budgets, and missing checkers) return `checked=False` with an explicit `error_kind`, classify as `uncertain` (never `unsupported`), are never cached, and are **omitted from the final reconstructed answer** while retained in `claim_results` metadata (Option B). `verify_claims()` resolves `depends_on` order-independently (failing closed on cycles and duplicate `claim_id`s) and rejects empty claim text.
- **Ingestion bug fixes caught on real multi-video runs**:
  1. `faster-whisper==1.2.1` + `av==19.2.0` fails with `open() got an unexpected keyword argument 'metadata_errors'`; `ingestion/audio.py` now catches that `TypeError` and decodes 16 kHz mono float32 waveforms via `ffmpeg`.
  2. `pipeline/ingest.py` previously fell back to `data/meeting_transcript.json` for *any* video whose audio failed; fallback is now restricted strictly to `meeting.mp4`, with per-video `transcript_<stem>.json` files.
  3. Keyframes now write to `data/processed/frames/<stem>/` instead of colliding on `frame_000000.jpg` across videos.
- **Honest abstention metrics**: Replaced the misnamed `abstention_rate` (`unanswerable_abstained / unanswerable_total`) in `eval/eval.py` with `coverage`, `overall_abstention_rate`, `false_abstention_rate`, `unanswerable_recall`, `false_answer_rate`, and `answer_precision` (explicitly labeled as offline retrieval-hit precision among answered questions), plus `all_required_modalities_recall` for cross-modal co-retrieval.
- **Scene-change keyframes (`diff_threshold=0.85`, `pixel_diff_threshold=0.01`, `min_interval_s=3.0`)**: Pairs HSV histogram Bhattacharyya distance with downsampled grayscale changed-pixel ratio `mean(|Δ| > 0.08) > 0.01`.

---

## Evaluation Results (Offline, No Groq Key)

### A. Starter Fixture (`eval/eval_set.json`, 9 nodes, 13 questions)

Saved in [eval/results.json](eval/results.json) and [eval/results_visual.json](eval/results_visual.json):

| Config | `audio_only` (n=2) | `pdf_only` (n=2) | `visual_diagram` (n=2) | `cross_modal` (n=2) | **OVERALL R@5** (n=8) | **MRR@5** | `all_modalities_recall` (n=2) | `answer_precision` (n=10) |
|---|---|---|---|---|---|---|---|---|
| `transcript_only` | 1.000 | 0.000 | 0.000 | 0.417 | **0.354** | 0.438 | 0.000 | 0.400 |
| `hybrid_flat` | 1.000 | 1.000 | 0.500 | 1.000 | **0.875** | 0.875 | 1.000 | 0.700 |
| `hybrid_graph` | 1.000 | 1.000 | 0.500 | 1.000 | **0.875** | 0.875 | 1.000 | 0.700 |
| `hybrid_graph_visual` (SigLIP) | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** | 0.900 | 1.000 | 0.800 |

Layer-1 abstention (all configs): `coverage = 0.769 (10/13)`, `overall_abstention_rate = 0.231 (3/13)`, `false_abstention_rate = 0.000 (0/8)`, `unanswerable_recall = 0.600 (3/5)`, `false_answer_rate = 0.400 (2/5)`.

### B. Combined Dev Set (`eval/eval_set_real.json`, 29 nodes, 30 questions)

Adds a real 52.8s short video (`data/raw/reel.mp4`, Whisper `small.en` CPU `int8`: 2 windows from 23 segments, 18 OCR keyframes) alongside the 9-node starter fixture. Saved in [eval/results_real.json](eval/results_real.json):

| Config | `audio_only` (n=4) | `video_only` (n=5) | `pdf_only` (n=2) | `visual_diagram` (n=3) | `cross_modal` (n=6) | **OVERALL R@5** (n=20) | **MRR@5** | `all_modalities_recall` (n=6) | `answer_precision` (n=25) |
|---|---|---|---|---|---|---|---|---|---|
| `transcript_only` | 1.000 | 0.000 | 0.000 | 0.000 | 0.472 | **0.342** | 0.475 | 0.000 | 0.400 |
| `hybrid_flat` | 1.000 | 1.000 | 1.000 | 0.667 | 1.000 | **0.950** | 0.900 | 1.000 | 0.760 |
| `hybrid_graph` | 1.000 | 1.000 | 1.000 | 0.667 | 0.917 | **0.925** | 0.875 | 0.833 | 0.760 |
| `hybrid_graph_visual` (SigLIP) | 1.000 | 1.000 | 1.000 | 1.000 | 0.833 | **0.950** | 0.885 | 0.667 | 0.800 |

Layer-1 abstention (all configs): `coverage = 0.833 (25/30)`, `overall_abstention_rate = 0.167 (5/30)`, `false_abstention_rate = 0.000 (0/20)`, `unanswerable_recall = 0.500 (5/10)`, `false_answer_rate = 0.500 (5/10)`.

**Key findings & caveats:**
1. **Graph expansion is not yet beating `hybrid_flat` on this corpus**: In `eval_set_real.json`, `hybrid_graph` regressed `cross_modal` R@5 (`1.000 -> 0.917`) and `all_modalities_recall` (`1.000 -> 0.833`) because generic `possible` entity edges (e.g., `reel_audio_1` sharing `"english"` with earlier frames `reel_frame_9..21`) boosted nearby/shared-term candidates ahead of direct hits.
2. **SigLIP visual swap-in trades cross-modal coverage for diagram recall**: `hybrid_graph_visual` recovered `diagram_image` (`visual_diagram`: `0.667 -> 1.000`, `answer_precision`: `0.760 -> 0.800`), but dropped `all_modalities_recall` (`0.833 -> 0.667`) when replacing a tail text slot removed the last item of a required modality.
3. **Graph edge audit (29-node combined graph)**: 43 undirected edges, **0 `verified` / 43 `possible` / 0 `rejected`** (`18` temporal-only, `8` entity-only, `2` semantic-only, `15` multi-signal).
4. **Keyframe interval sweep on `reel.mp4` (52.8s animated short video)**: `min_interval_s=1.0` → 49 frames, `1.5` → 34, `2.0` → 27, `3.0` → 18 (continuous animation triggers `pixel_diff > 0.01` on nearly every allowed step).

### C. Claim-Verifier Evaluation (`eval/claim_eval.json`, 66 author-curated cases)

Covers `entailed` (12), `entailed_verified_relationship` (4, including a 3-node minimal dependency chain), `contradicted` (12), `insufficient` (12), `unsupported_cross_modal_relationship` (6), `omitted_flag_bypass` (4), `rejected_relationship` (4), `unsupported_same_modality_relationship` (4), `missing_reference` (2), `fabricated_reference` (2), `compound_claim` (2), and `prompt_injection_and_override` (2).

> **Honesty note:** `claim_eval.json` is an author-curated benchmark grounded in the fixture, `reel.mp4`, and controlled edge cases — not an independent multi-annotator human study.

Saved in [eval/claim_results_deterministic.json](eval/claim_results_deterministic.json) and [eval/claim_results_groq.json](eval/claim_results_groq.json):

| Metric | `--mode deterministic` | `--mode groq` (`openai/gpt-oss-20b`) |
|---|---|---|
| `reference_validation_accuracy` | `1.000` | `1.000` |
| `relationship_verification_accuracy` | `1.000` | `1.000` |
| `claim_support_precision` | `None` | `1.000` |
| `claim_support_recall` | `0.000` | `1.000` |
| `false_supported_rate` | `0.000` | `0.000` |
| `false_unsupported_rate` | `0.000` | `0.000` |
| `false_entailed_rate` | `0.000` | `0.000` |
| `exact_status_accuracy` | `0.348` | `1.000` |

Semantic confusion matrix (`openai/gpt-oss-20b`, 62 LLM-judged cases):
- `entailed` → `entailed: 16`
- `contradicted` → `contradicted: 12`
- `insufficient` → `insufficient: 33`, `contradicted: 1` (`insuff_11`: "five proprietary LLMs across ten languages" vs "on one tested model")

Partial `openai/gpt-oss-120b` note: hit the org's 100 requests/day (RPD) limit after case `44/66`. On those 44 live calls: `16/16` entailed passed, `12/12` contradicted passed, `12/12` insufficient passed, and `4/4` unverified cross-modal cases returned `uncertain` — **including `cross_modal_04`, where the `120b` semantic judge falsely returned `entailed` yet the deterministic backend relationship check still caught it and returned `uncertain`.**

### D. Live Layer-2 Abstention & Atomic Claim Decomposition (`qwen/qwen3.8-27b`)

- **Layer-2 Abstention** ([eval/abstention_layer2_results.json](eval/abstention_layer2_results.json)):
  - `combined_unanswerable_recall`: **`1.000` (10/10)** — Layer 1 caught 5/5 off-topic queries; Layer 2 refused 5/5 in-domain unanswerable queries with exact `REFUSAL_PHRASE` (`false_answered = 0/10`).
  - Answerable sanity checks: `0/4` false abstentions, and the backend-enforced relationship check qualified unverified multi-evidence claims as `Unverified / uncertain` live while preserving supported single-evidence facts.
- **Atomic Claim Decomposition** ([eval/decomposition_results_groq.json](eval/decomposition_results_groq.json), 8 cases):
  - `parse_success_rate`: `0.875` (7/8 — the mixed answerable + unanswerable question `decomp_unanswerable_mix` returned exact `REFUSAL_PHRASE` rather than emitting the supported half).
  - `avg_claims_per_answer`: `3.14`
  - `fact_group_recall`: `0.952` (20/21)
  - `distinct_atomic_ratio`: `0.810` (17/21 — list/range facts occasionally stayed in one claim)
  - `fabricated_id_count`: `0`
  - `forbidden_unsupported_leak_count`: `0`

---

## Remaining Manual Validation Work

These items still require longer real recordings or independent human annotators:
1. **Independent human-labeled claim benchmark**: Expand `eval/claim_eval.json` with independent human annotations over real technical talks (and avoid relying solely on author-curated examples).
2. **Partial-refusal prompt tuning**: Decide whether mixed answerable + unanswerable questions (like `decomp_unanswerable_mix`) should emit supported facts for the answerable part while refusing the missing part.
2. **Larger real-talk benchmark**: Add 20–30 minute technical talks (`.mp4`) + matching decks (`.pdf`) to `data/raw/` and expand `eval/eval_set_real.json` from 30 curated questions to 50–100 hand-labeled questions (including misleading-temporal and cross-modal contradiction cases).
3. **Human-labeled relationship & entity checks**: Label 50–100 sampled audio–frame edges (`verified`/`rejected`) and 20–30 entity-extraction excerpts to measure precision/recall per signal.
4. **Missed-slide rate on labeled slide talks**: Measure missed-slide vs duplicate rates against manually timestamped rapid (<3 s) slide transitions before changing `min_interval_s`, `diff_threshold`, or `pixel_diff_threshold`.

---

## Quick Start

```bash
# 1. System dependency: Tesseract OCR (e.g., tesseract / tesseract-ocr)
tesseract --version

# 2. Create venv & install dependencies (Python 3.11 recommended)
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
# Or reproduce the exact tested environment:
uv pip install --python .venv/bin/python -r requirements.lock.txt

# 3. (Optional) Configure Groq API key for live answer synthesis & claim checking
cp .env.example .env
# Edit .env and set GROQ_API_KEY=...

# 4. Ingest videos/PDFs/images in data/raw/ and data/
.venv/bin/python -m pipeline.ingest

# 5. Run full test suite (50 tests) & offline evals
.venv/bin/pytest tests/ -v
.venv/bin/python eval/eval.py --eval-set eval/eval_set_real.json --use-visual --output eval/results_real.json
.venv/bin/python eval/eval_claims.py --mode deterministic --output eval/claim_results_deterministic.json
# Live semantic verifier benchmark (requires GROQ_API_KEY in .env):
# .venv/bin/python eval/eval_claims.py --mode groq --output eval/claim_results_groq.json

# 6. Query via CLI or launch Streamlit UI
.venv/bin/python app.py "What architecture was proposed to reduce database load?"
.venv/bin/streamlit run app.py
```
