import glob
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure workspace root is on sys.path
root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from knowledge.schema import Evidence
from knowledge.relationships import (
    DEFAULT_SEMANTIC_THRESHOLD,
    TEMPORAL_TOLERANCE_S,
    build_relationship_graph,
)
from ingestion.audio import (
    extract_audio_evidence,
    extract_entities,
    segments_to_audio_evidence,
)
from ingestion.video import extract_video_evidence
from ingestion.pdf import extract_pdf
from ingestion.image import extract_image

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_transcript(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _dedupe_paths(paths: List[str]) -> List[str]:
    seen = set()
    unique: List[str] = []
    for p in paths:
        resolved = str(Path(p).resolve())
        if resolved not in seen:
            seen.add(resolved)
            unique.append(p)
    return sorted(unique)


def _load_default_encoder(model_name: str = DEFAULT_EMBEDDING_MODEL):
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(model_name)
    except Exception as e:
        print(f"Notice: Dense encoder unavailable ({e}). Proceeding with temporal + entity edges only.")
        return None


def ingest_all(
    data_dir: str = "data",
    processed_dir: str = "data/processed",
    temporal_tolerance_s: float = TEMPORAL_TOLERANCE_S,
    semantic_threshold: float = DEFAULT_SEMANTIC_THRESHOLD,
    use_semantic_edges: bool = True,
    whisper_model: str = "small.en",
    window_s: float = 40.0,
    overlap_s: float = 5.0,
    diff_threshold: float = 0.85,
    pixel_diff_threshold: float = 0.01,
    min_interval_s: float = 3.0,
    encoder: Optional[Any] = None,
) -> List[Evidence]:
    """
    Run unified multimodal ingestion over videos, audio, PDFs, and images.
    Persists the connected Evidence graph to `data/processed/evidence.json`.
    """
    os.makedirs(processed_dir, exist_ok=True)
    audio_evidences: List[Evidence] = []
    frame_evidences: List[Evidence] = []
    pdf_evidences: List[Evidence] = []
    image_evidences: List[Evidence] = []

    # 1. Ingest Video & Audio (prefer data/raw/*.mp4, then data/*.mp4)
    video_candidates = _dedupe_paths(
        glob.glob(os.path.join(data_dir, "raw", "*.mp4"))
        + glob.glob(os.path.join(data_dir, "*.mp4"))
    )

    if video_candidates:
        for video_path in video_candidates:
            source_name = os.path.basename(video_path)
            source_stem = Path(source_name).stem
            per_video_transcript = os.path.join(processed_dir, f"transcript_{source_stem}.json")
            per_video_frames_dir = os.path.join(processed_dir, "frames", source_stem)
            print(f"\n[1/4] Ingesting Video & Audio: {video_path}")
            vid_audio: List[Evidence] = []
            try:
                vid_audio = extract_audio_evidence(
                    video_path,
                    output_transcript_path=per_video_transcript,
                    source_name=source_name,
                    model_size=whisper_model,
                    window_s=window_s,
                    overlap_s=overlap_s,
                )
            except Exception as e:
                print(f"Notice during audio extraction for {source_name}: {e}")

            if not vid_audio and source_name.lower() == "meeting.mp4":
                # Only fall back to fixture transcript for the synthetic demo video
                fallback_paths = [
                    os.path.join(data_dir, "raw", "meeting_transcript.json"),
                    os.path.join(data_dir, "meeting_transcript.json"),
                ]
                for fallback_path in fallback_paths:
                    if os.path.exists(fallback_path):
                        print(f"  - No speech extracted for demo fixture; using fallback transcript: {fallback_path}")
                        transcript = load_transcript(fallback_path)
                        vid_audio = segments_to_audio_evidence(
                            transcript,
                            source_name=source_name,
                            confidence=0.9,
                        )
                        with open(per_video_transcript, "w", encoding="utf-8") as f:
                            json.dump(transcript, f, indent=2, ensure_ascii=False)
                        break
            elif not vid_audio:
                print(f"  - No speech extracted for {source_name}; skipping fixture fallback to avoid cross-video pollution.")

            if vid_audio and (len(video_candidates) == 1 or source_name.lower() == "meeting.mp4"):
                with open(os.path.join(processed_dir, "transcript.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        [
                            {
                                "start": ev.start_s,
                                "end": ev.end_s,
                                "timestamp": ev.metadata.get("timestamp"),
                                "text": ev.content,
                            }
                            for ev in vid_audio
                        ],
                        f,
                        indent=2,
                        ensure_ascii=False,
                    )

            audio_evidences.extend(vid_audio)

            # Extract deduplicated scene-change keyframes into a per-video directory
            # so multiple videos never overwrite each other's frame_XXXXXX.jpg files.
            vid_frames = extract_video_evidence(
                video_path,
                output_dir=per_video_frames_dir,
                source_name=source_name,
                mode="scene",
                diff_threshold=diff_threshold,
                pixel_diff_threshold=pixel_diff_threshold,
                min_interval_s=min_interval_s,
                run_ocr=True,
            )
            frame_evidences.extend(vid_frames)
    else:
        transcript_candidates = [
            os.path.join(processed_dir, "transcript.json"),
            os.path.join(data_dir, "raw", "meeting_transcript.json"),
            os.path.join(data_dir, "meeting_transcript.json"),
        ]
        for t_path in transcript_candidates:
            if os.path.exists(t_path):
                print(f"\n[1/4] No MP4 found; loading transcript from {t_path}")
                transcript = load_transcript(t_path)
                audio_evidences = segments_to_audio_evidence(
                    transcript,
                    source_name="meeting.mp4",
                    confidence=0.95,
                )
                break

    # 2. Ingest PDFs
    pdf_candidates = _dedupe_paths(
        glob.glob(os.path.join(data_dir, "raw", "*.pdf"))
        + glob.glob(os.path.join(data_dir, "*.pdf"))
    )
    print(f"\n[2/4] Ingesting PDFs: {len(pdf_candidates)} found.")
    for pdf_file in pdf_candidates:
        print(f"  - Processing PDF: {pdf_file}")
        extracted = extract_pdf(pdf_file)
        for ev in extracted:
            ev.entities = extract_entities(ev.content)
        pdf_evidences.extend(extracted)

    # 3. Ingest Standalone Images / Diagrams
    image_extensions = ("*.png", "*.jpg", "*.jpeg", "*.webp")
    raw_images: List[str] = []
    for ext in image_extensions:
        raw_images.extend(glob.glob(os.path.join(data_dir, "raw", ext)))
        raw_images.extend(glob.glob(os.path.join(data_dir, ext)))
    processed_resolved = str(Path(processed_dir).resolve())
    image_candidates = [
        img for img in _dedupe_paths(raw_images)
        if not str(Path(img).resolve()).startswith(processed_resolved)
    ]
    print(f"\n[3/4] Ingesting Standalone Images: {len(image_candidates)} found.")
    for img_file in image_candidates:
        print(f"  - Processing Image: {img_file}")
        ev = extract_image(img_file)
        ocr_text = ev.metadata.get("ocr_text", "")
        ev.entities = extract_entities(ocr_text)
        image_evidences.append(ev)

    # 4. Build Cross-Modal Relationship Graph (Temporal + Entity + Semantic)
    print("\n[4/4] Building Cross-Modal Evidence Graph...")
    all_evidences = audio_evidences + frame_evidences + pdf_evidences + image_evidences
    active_encoder = encoder if encoder is not None else (
        _load_default_encoder() if use_semantic_edges else None
    )
    edges = build_relationship_graph(
        all_evidences,
        temporal_window=temporal_tolerance_s,
        entity_min_overlap=1,
        semantic_threshold=semantic_threshold,
        encoder=active_encoder,
    )

    # 5. Persist Unified Evidence JSON
    evidence_output_path = os.path.join(processed_dir, "evidence.json")
    with open(evidence_output_path, "w", encoding="utf-8") as f:
        json.dump([ev.to_dict() for ev in all_evidences], f, indent=2, ensure_ascii=False)

    edge_count = sum(len(nbrs) for nbrs in edges.values()) // 2
    print("\n" + "=" * 55)
    print(" Unified Ingestion Summary")
    print(f"   Audio Windows  : {len(audio_evidences)}")
    print(f"   Video Keyframes: {len(frame_evidences)}")
    print(f"   PDF Chunks     : {len(pdf_evidences)}")
    print(f"   Images         : {len(image_evidences)}")
    print(f"   Total Evidence : {len(all_evidences)}")
    print(f"   Graph Edges    : {edge_count}")
    print(f" Saved evidence graph to: {evidence_output_path}")
    print("=" * 55)

    return all_evidences


if __name__ == "__main__":
    ingest_all()
