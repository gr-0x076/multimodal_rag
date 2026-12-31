# ContextMesh — Multimodal RAG

ContextMesh indexes **video keyframes, timestamped speech windows, PDFs, and standalone diagrams** into a unified `Evidence` graph (`data/processed/evidence.json`), retrieves across modalities with **hybrid BM25 + dense (`all-MiniLM-L6-v2`) + Reciprocal Rank Fusion**, optionally expands **1-hop graph neighbors** that compete on relevance, verifies inline citations (`[file p. X]`, `[file MM:SS]`, `[file]`), and refuses to guess when evidence is weak.

> **No vector database server required:** retrieval runs in-memory over `BM25Okapi` + normalized `sentence-transformers/all-MiniLM-L6-v2` embeddings fused via RRF (`k = 60`). Optional vision-first scoring uses lazy-loaded `google/siglip-base-patch16-224` (`--use-visual`).

---

## Architecture

```text
data/raw/*.mp4  ──► faster-whisper (40s windows, 5s overlap, VAD) ──┐
data/raw/*.mp4  ──► OpenCV scene-change keyframes + Tesseract OCR ─┤
data/*.pdf      ──► PyMuPDF page/window chunks (250w, 40w overlap) ┼─► Evidence graph (evidence.json)
data/*.png|jpg  ──► Tesseract OCR + image metadata ────────────────┘   (temporal + entity + semantic edges)
                                                                             │
Query ──► BM25 + dense (all-MiniLM-L6-v2) + RRF (k=60) ──────────────────────┘
            ├─ optional: re-scored 1-hop graph expansion
            ├─ optional: SigLIP vision-first swap-in
            ├─ Layer 1 abstention: objective multi-modal score cutoff
            └─ Layer 2 synthesis + citation verifier (Groq, temp=0.0, no mocks)
```

## Key Layout

| Path | Responsibility |
|---|---|
| `knowledge/schema.py` | `Evidence` / `GroundedAnswer` dataclasses + shared `format_timestamp` helpers |
| `ingestion/video.py` | Scene-change keyframe deduplication + `build_video_evidence` (writes OCR text into `content`) |
| `ingestion/audio.py` | `faster-whisper` (CUDA w/ CPU `int8` fallback, `vad_filter=True`) + 40s/5s sliding windows + domain-agnostic entity extraction |
| `ingestion/pdf.py` | PyMuPDF extraction with optional sliding-window chunking on long pages |
| `ingestion/image.py` | Tesseract OCR with explicit `ocr_available` / `ocr_text` metadata separation |
| `knowledge/relationships.py` | Generic 3-tier cross-modal edges: temporal overlap, entity overlap, dense cosine similarity |
| `pipeline/ingest.py` | Orchestrates ingestion across `data/` and `data/raw/` → `data/processed/evidence.json` |
| `retrieval/retriever.py` | `HybridRetriever` (`BM25Okapi` + `all-MiniLM-L6-v2` + RRF `k = 60`) |
| `retrieval/visual.py` | Optional lazy-loaded SigLIP (`google/siglip-base-patch16-224`) vision-first arm |
| `retrieval/search.py` | `ContextMeshRetriever`: modality filter, re-scored 1-hop graph expansion, objective abstention cutoff |
| `retrieval/grounding.py` | Single Source of Truth for `SYSTEM_PROMPT`, `REFUSAL_PHRASE`, and `UNVERIFIED_PHRASE` |
| `retrieval/verify.py` | Inline citation verifier for `[file p. X]`, `[file MM:SS]` (window membership), and `[file]` |
| `llm/groq_client.py` | Thin `GroqClient` (`temperature=0.0`); raises on missing key/API error (no canned fallback) |
| `eval/eval.py` | Offline 3-config modality ablation (`transcript_only` vs `hybrid_flat` vs `hybrid_graph`) |
| `app.py` | Streamlit UI (graph/visual toggles, video timestamp jump) + CLI entrypoint |

## Design & Parameter Choices

- **Scene-change keyframes (`diff_threshold=0.85`, `pixel_diff_threshold=0.01`, `min_interval_s=3.0`)**: pairs HSV histogram Bhattacharyya distance (full color/layout cuts) with downsampled grayscale changed-pixel ratio `mean(|Δ| > 0.08) > 0.01`. Empirically on white-background text slides, histograms discarded spatial layout (`0.016–0.044` across transitions vs `0.048` within-slide), while changed-pixel ratio cleanly separated within-slide (`0.0001`) from slide transitions (`0.018–0.022`, >180x gap).
- **Whisper sliding windows (`window_s=40.0`, `overlap_s=5.0`, `vad_filter=True`)**: ~40s holds a complete thought; 5s overlap protects boundary sentences; `vad_filter=True` prevents Whisper hallucinations on silent spans.
- **No hardcoded domain keyword lists**: `extract_entities` uses surface cues (acronyms, mixed-case identifiers, mid-sentence capitalization); cross-modal linking combines temporal proximity (`±6s`), shared entities, and dense cosine similarity (`>= 0.55`).
- **Re-scored graph expansion**: 1-hop neighbors compete against direct hits for slots `2..top_k` (protecting rank 1) instead of being blindly appended or silently truncated.
- **Two-layer abstention**: Layer 1 checks best signal across BM25/dense/optional SigLIP (`min_dense=0.25`, `min_bm25=0.1` with `dense>=0.12`, `min_visual=0.15`) and catches off-topic queries offline; Layer 2 (`SYSTEM_PROMPT` + `REFUSAL_PHRASE`) handles in-domain unanswerable queries when `GROQ_API_KEY` is configured.

---

## Starter-Fixture Ablation Results

Run offline (no Groq key required) on the **9-node starter fixture** (`data/architecture.pdf`, `data/diagram.png`, `data/meeting_transcript.json`, plus synthetic 15s `meeting.mp4`) with English Tesseract OCR enabled:

```bash
.venv/bin/python eval/eval.py --use-visual --output eval/results_visual.json
```

| Config | `audio_only` (n=2) | `pdf_only` (n=2) | `visual_diagram` (n=2) | `cross_modal` (n=2) | **OVERALL R@5** (n=8) | **MRR@5** | Offline `abstention_rate` (n=5) |
|---|---|---|---|---|---|---|---|
| `transcript_only` | 1.000 | 0.000 | 0.000 | 0.417 | **0.354** | 0.438 | 0.600 (3/5) |
| `hybrid_flat` | 1.000 | 1.000 | 0.500 | 1.000 | **0.875** | 0.875 | 0.600 (3/5) |
| `hybrid_graph` | 1.000 | 1.000 | 0.500 | 1.000 | **0.875** | 0.875 | 0.600 (3/5) |
| `hybrid_graph_visual` (SigLIP) | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** | 0.900 | 0.600 (3/5) |

> **Findings & Caveats:**
> 1. These numbers are from the **small starter fixture** (9 nodes), not a real 20–30 minute talk yet. Drop a real `.mp4` talk + slide PDF + diagrams into `data/raw/`, re-run ingestion, expand `eval/eval_set.json` to 20–30 hand-labeled questions, and re-run `eval/eval.py`.
> 2. Real OCR mangled `diagram.png` (low-DPI bitmap text) into `'#pplication / RedisCache / Dotatase'`, so text-only hybrid retrieval missed it (`visual_diagram = 0.500`). Adding the **SigLIP vision-first arm** (`--use-visual`) recovered `diagram_image` directly from pixels (`0.500 -> 1.000`, `MRR@5: 0.875 -> 0.900`).
> 3. Offline `abstention_rate` is `3/5` because Layer 1 catches off-topic queries (`capital of France`, `Kubernetes Helm`, `TLS gRPC`), while in-domain unanswerable queries (`AWS RDS pricing`, `ML algorithm to train Redis`) share corpus terms and are caught by **Layer 2** (verified live with Groq `openai/gpt-oss-120b`).
> 4. Optional `--use-visual` requires `sentencepiece>=0.2.0` (alongside `transformers` + `torch`).

---

## Quick Start

```bash
# 1. Create venv & install dependencies (Python 3.11 recommended)
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt

# 2. (Optional) Configure Groq API key for answer synthesis
cp .env.example .env
# Edit .env and set GROQ_API_KEY=...

# 3. Add a real talk (.mp4), slide PDF, and diagrams to data/raw/, then ingest:
.venv/bin/python -m pipeline.ingest

# 4. Run tests & offline ablation eval
.venv/bin/pytest tests/ -v
.venv/bin/python eval/eval.py --output eval/results.json

# 5. Query via CLI or launch Streamlit UI
.venv/bin/python app.py "What architecture was proposed to reduce database load?"
.venv/bin/streamlit run app.py
```
