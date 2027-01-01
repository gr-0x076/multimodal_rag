import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure workspace root is on sys.path
root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from knowledge.schema import Evidence, format_timestamp_range

# Generic English function words ignored when extracting capitalized entities.
# Deliberately contains NO domain-specific vocabulary.
_COMMON_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "been", "being",
    "but", "by", "can", "could", "did", "do", "does", "for", "from", "going",
    "had", "has", "have", "he", "her", "here", "his", "how", "if", "in",
    "into", "is", "it", "its", "just", "let", "may", "might", "more", "most",
    "must", "next", "no", "not", "now", "of", "on", "one", "or", "our",
    "out", "over", "see", "she", "should", "so", "some", "such", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "to", "today", "up", "us", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "why", "will", "with", "would",
    "you", "your", "chapter", "overview", "section", "page", "slide", "figure",
    "frame", "image", "table", "title", "time", "using", "video",
}


def extract_entities(
    text: str,
    stopwords: Optional[set] = None,
    extractor: Optional[Any] = None,
) -> List[str]:
    """
    Domain-agnostic entity extractor using surface cues only (no hardcoded domain list):
      - Acronyms (2+ uppercase letters, e.g., API, TTL, SQL, GPU)
      - CamelCase / mixed-case technical identifiers (e.g., PostgreSQL, ContextMesh, FastAPI)
      - Capitalized proper nouns appearing outside sentence-start positions

    Callers may supply a custom `stopwords` set or a callable `extractor(text)`
    to plug in an alternative NER strategy.
    """
    if not text:
        return []
    if extractor is not None:
        return sorted({str(e).strip() for e in extractor(text) if str(e).strip()}, key=lambda s: s.lower())

    active_stopwords = _COMMON_STOPWORDS if stopwords is None else stopwords
    found = set()
    # Split into rough sentences so we can tell sentence-initial capitalization
    # apart from mid-sentence proper nouns.
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    for sent in sentences:
        tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9_.-]*\b", sent)
        for idx, raw in enumerate(tokens):
            token = raw.strip("._-")
            if len(token) < 2:
                continue
            low = token.lower()
            if low in active_stopwords:
                continue
            # Contractions / sentence fillers like "We're"
            if len(token) <= 2 and not token.isupper():
                continue

            is_acronym = token.isupper() and any(ch.isalpha() for ch in token) and len(token) >= 2
            is_mixed_case = (
                any(ch.isupper() for ch in token[1:]) and any(ch.islower() for ch in token)
            )
            is_mid_sentence_cap = idx > 0 and token[0].isupper()

            if is_acronym or is_mixed_case or is_mid_sentence_cap:
                found.add(token)

    return sorted(found, key=lambda s: s.lower())


def merge_segments_to_windows(
    segments: List[Dict[str, Any]],
    window_s: float = 40.0,
    overlap_s: float = 5.0,
) -> List[Dict[str, Any]]:
    """
    Merge Whisper timestamped segments into sliding windows with overlap.

    Why 40s / 5s: ~40s fits a complete technical thought; 5s overlap mirrors
    PDF chunk overlap so a sentence crossing a boundary stays intact in >= 1 window.
    """
    if not segments:
        return []

    cleaned = [
        {
            "start": round(float(s["start"]), 2),
            "end": round(float(s["end"]), 2),
            "text": str(s["text"]).strip(),
        }
        for s in segments
        if str(s.get("text", "")).strip()
    ]
    if not cleaned:
        return []

    windows: List[Dict[str, Any]] = []
    cur: List[Dict[str, Any]] = []
    w_start = cleaned[0]["start"]

    for seg in cleaned:
        if cur and (seg["end"] - w_start > window_s):
            w_end = cur[-1]["end"]
            windows.append({
                "start": round(w_start, 2),
                "end": round(w_end, 2),
                "timestamp": format_timestamp_range(w_start, w_end),
                "text": " ".join(s["text"] for s in cur),
            })
            # Step back by overlap_s and retain overlapping trailing segments
            next_start = max(w_start + 0.01, w_end - overlap_s)
            cur = [s for s in cur if s["end"] > next_start]
            w_start = cur[0]["start"] if cur else seg["start"]
        cur.append(seg)

    if cur:
        w_end = cur[-1]["end"]
        windows.append({
            "start": round(cur[0]["start"], 2),
            "end": round(w_end, 2),
            "timestamp": format_timestamp_range(cur[0]["start"], w_end),
            "text": " ".join(s["text"] for s in cur),
        })

    return windows


def _ensure_ffmpeg_on_path() -> None:
    """Expose imageio_ffmpeg binary on PATH if system ffmpeg is missing."""
    import shutil

    if shutil.which("ffmpeg"):
        return
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        ffmpeg_dir = os.path.dirname(ffmpeg_exe)
        target_ffmpeg = os.path.join(ffmpeg_dir, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if not os.path.exists(target_ffmpeg) and os.path.exists(ffmpeg_exe):
            shutil.copyfile(ffmpeg_exe, target_ffmpeg)
        if ffmpeg_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


def _decode_audio_ffmpeg(video_path: str, sampling_rate: int = 16000):
    """Decode audio stream to 16 kHz mono float32 waveform via ffmpeg."""
    import shutil
    import subprocess
    import numpy as np

    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-nostdin",
            "-threads", "0",
            "-i", video_path,
            "-f", "s16le",
            "-ac", "1",
            "-acodec", "pcm_s16le",
            "-ar", str(sampling_rate),
            "-",
        ],
        check=True,
        capture_output=True,
    )
    return np.frombuffer(proc.stdout, np.int16).astype(np.float32) / 32768.0


def _run_faster_whisper(video_path: str, model_size: str, device: str, compute_type: str) -> List[Dict[str, Any]]:
    from faster_whisper import WhisperModel

    print(f"Loading faster-whisper model ('{model_size}' on {device}/{compute_type})...")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    # vad_filter=True drops silent spans so Whisper doesn't hallucinate phrases on silence.
    try:
        raw_segments, _info = model.transcribe(video_path, beam_size=5, vad_filter=True)
    except TypeError as e:
        if "metadata_errors" not in str(e):
            raise
        # Newer PyAV releases removed the `metadata_errors` kwarg expected by faster-whisper.
        print("Notice: PyAV metadata_errors incompatibility detected; decoding audio via ffmpeg.")
        audio_array = _decode_audio_ffmpeg(video_path, sampling_rate=16000)
        raw_segments, _info = model.transcribe(audio_array, beam_size=5, vad_filter=True)
    return [
        {
            "start": round(float(seg.start), 2),
            "end": round(float(seg.end), 2),
            "text": seg.text.strip(),
        }
        for seg in raw_segments
        if seg.text.strip()
    ]


def _transcribe_with_faster_whisper(video_path: str, model_size: str) -> List[Dict[str, Any]]:
    device = "cpu"
    compute_type = "int8"
    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
            compute_type = "float16"
    except ImportError:
        pass

    try:
        return _run_faster_whisper(video_path, model_size, device, compute_type)
    except Exception as e:
        if device == "cuda" and ("libcublas" in str(e).lower() or "cuda" in str(e).lower()):
            print(f"Notice: CUDA transcription failed ({e}); retrying on CPU (int8).")
            return _run_faster_whisper(video_path, model_size, "cpu", "int8")
        raise


def _transcribe_with_openai_whisper(video_path: str, model_size: str) -> List[Dict[str, Any]]:
    import whisper

    print(f"Loading openai-whisper model ('{model_size}')...")
    model = whisper.load_model(model_size)
    result = model.transcribe(video_path, verbose=False)
    return [
        {
            "start": round(float(seg["start"]), 2),
            "end": round(float(seg["end"]), 2),
            "text": seg["text"].strip(),
        }
        for seg in result.get("segments", [])
        if seg.get("text", "").strip()
    ]


def transcribe_video(
    video_path: str,
    output_path: Optional[str] = None,
    model_size: str = "small.en",
    window_s: float = 40.0,
    overlap_s: float = 5.0,
    backend: str = "auto",
) -> List[Dict[str, Any]]:
    """
    Transcribe video/audio into sliding timestamped windows.

    Backend selection:
      - `auto` (default): prefers `faster-whisper` (faster on CPU/RTX 3050),
        falls back to `openai-whisper`.
      - `faster-whisper`: require faster-whisper.
      - `openai-whisper`: require openai-whisper.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found at: {video_path}")

    _ensure_ffmpeg_on_path()

    print(f"Transcribing audio from: {video_path}...")
    raw_segments: List[Dict[str, Any]]
    if backend == "faster-whisper":
        raw_segments = _transcribe_with_faster_whisper(video_path, model_size)
    elif backend == "openai-whisper":
        raw_segments = _transcribe_with_openai_whisper(video_path, model_size)
    elif backend == "auto":
        try:
            raw_segments = _transcribe_with_faster_whisper(video_path, model_size)
        except ImportError:
            raw_segments = _transcribe_with_openai_whisper(video_path, "base" if model_size == "small.en" else model_size)
    else:
        raise ValueError(f"Unknown Whisper backend: {backend!r}")

    windows = merge_segments_to_windows(raw_segments, window_s=window_s, overlap_s=overlap_s)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(windows, f, indent=2, ensure_ascii=False)
        print(f"Transcript saved to {output_path} ({len(windows)} windows from {len(raw_segments)} segments)")

    return windows


def segments_to_audio_evidence(
    segments: List[Dict[str, Any]],
    source_name: str,
    confidence: float = 0.95,
) -> List[Evidence]:
    """Convert timestamped transcript segments/windows into Evidence objects."""
    source_clean = Path(source_name).stem.lower()
    evidence_list: List[Evidence] = []

    for i, seg in enumerate(segments):
        start_time = round(float(seg["start"]), 2)
        end_time = round(float(seg["end"]), 2)
        text = str(seg["text"]).strip()
        if not text:
            continue

        ts_range = seg.get("timestamp") or format_timestamp_range(start_time, end_time)
        evidence_list.append(
            Evidence(
                id=f"{source_clean}_audio_{i}",
                content=text,
                modality="audio",
                source=source_name,
                start_s=start_time,
                end_s=end_time,
                timestamp=start_time,
                entities=extract_entities(text),
                confidence=confidence,
                relationships=[],
                metadata={
                    "start_s": start_time,
                    "end_s": end_time,
                    "start": start_time,
                    "end": end_time,
                    "duration": round(end_time - start_time, 2),
                    "timestamp": ts_range,
                },
            )
        )
    return evidence_list


def extract_audio_evidence(
    video_path: str,
    output_transcript_path: Optional[str] = None,
    source_name: Optional[str] = None,
    model_size: str = "small.en",
    window_s: float = 40.0,
    overlap_s: float = 5.0,
    backend: str = "auto",
) -> List[Evidence]:
    """Transcribe a video/audio file into windowed audio Evidence objects."""
    source = source_name or os.path.basename(video_path)
    windows = transcribe_video(
        video_path,
        output_path=output_transcript_path,
        model_size=model_size,
        window_s=window_s,
        overlap_s=overlap_s,
        backend=backend,
    )
    return segments_to_audio_evidence(windows, source_name=source, confidence=0.95)


if __name__ == "__main__":
    test_video = sys.argv[1] if len(sys.argv) > 1 else "data/raw/meeting.mp4"
    if os.path.exists(test_video):
        evidences = extract_audio_evidence(test_video, "data/processed/transcript.json")
        print(f"Extracted {len(evidences)} audio evidence window(s).")
    else:
        print(f"File not found: {test_video}. Place a talk video in data/raw/.")
