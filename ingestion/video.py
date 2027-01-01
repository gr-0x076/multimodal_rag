import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Ensure workspace root is on sys.path
root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from knowledge.schema import Evidence, format_timestamp
from ingestion.image import extract_image
from ingestion.audio import extract_entities


def _frame_histogram(frame: np.ndarray) -> np.ndarray:
    """Compute a normalized HSV color histogram (H+S+V) robust to minor lighting shifts."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 16, 16], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def _frame_gray_thumb(frame: np.ndarray, size: Tuple[int, int] = (160, 90)) -> np.ndarray:
    """Downsampled grayscale thumbnail to catch text-only slide swaps on white backgrounds."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def extract_keyframes(
    video_path: str,
    output_dir: str = "data/processed/frames",
    diff_threshold: float = 0.85,
    pixel_diff_threshold: float = 0.01,
    min_interval_s: float = 3.0,
) -> List[Dict[str, Any]]:
    """
    Scene-change keyframe deduplication.

    Keeps a frame only when the scene meaningfully changes — via either:
      1. HSV histogram Bhattacharyya distance > `diff_threshold` (full color/layout cut), OR
      2. Changed-pixel ratio `mean(|thumb - prev_thumb| > 0.08) > pixel_diff_threshold`
         (spatial metric that catches text-only slide swaps on white backgrounds where
         color histograms discard layout and barely move — empirically ~0.0001 within-slide
         vs ~0.018–0.022 at slide transitions, >180x separation).

    Returns metadata dicts: `[{"timestamp", "filename", "path", "hist_diff", "pixel_diff"}, ...]`.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found at: {video_path}")

    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or frame_count <= 0:
            raise ValueError(f"Could not read valid video metadata from {video_path}")

        duration = frame_count / fps
        print(f"Video FPS: {fps:.2f} | Duration: {duration:.2f}s | Mode: scene-change")

        prev_hist: Optional[np.ndarray] = None
        prev_thumb: Optional[np.ndarray] = None
        last_kept_s = -min_interval_s
        extracted: List[Dict[str, Any]] = []
        # Check every ~0.5s instead of decoding histograms for every single 30/60fps frame
        sample_step = max(1, int(round(fps * 0.5)))
        frame_idx = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % sample_step == 0:
                t = frame_idx / fps
                hist = _frame_histogram(frame)
                thumb = _frame_gray_thumb(frame)

                if prev_hist is None or prev_thumb is None:
                    hist_diff = 1.0
                    pixel_diff = 1.0
                    is_new_scene = True
                else:
                    hist_diff = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                    pixel_diff = float(np.mean(np.abs(thumb - prev_thumb) > 0.08))
                    is_new_scene = (hist_diff > diff_threshold) or (pixel_diff > pixel_diff_threshold)

                enough_time = (t - last_kept_s) >= min_interval_s
                if is_new_scene and enough_time:
                    filename = f"frame_{int(t):06d}.jpg"
                    frame_path = os.path.join(output_dir, filename)
                    cv2.imwrite(frame_path, frame)
                    print(
                        f"Saved keyframe at {format_timestamp(t)} ({t:.2f}s) "
                        f"[hist={hist_diff:.3f}, px_ratio={pixel_diff:.4f}] -> {frame_path}"
                    )
                    extracted.append({
                        "timestamp": round(t, 2),
                        "filename": filename,
                        "path": frame_path,
                        "hist_diff": round(hist_diff, 4),
                        "pixel_diff": round(pixel_diff, 4),
                    })
                    last_kept_s = t
                    prev_hist = hist
                    prev_thumb = thumb

            frame_idx += 1
    finally:
        cap.release()

    return extracted


def extract_frames(
    video_path: str,
    output_dir: str = "data/processed/frames",
    interval_seconds: float = 5.0,
    mode: str = "scene",
    diff_threshold: float = 0.85,
    pixel_diff_threshold: float = 0.01,
    min_interval_s: float = 3.0,
) -> List[Dict[str, Any]]:
    """
    Extract video frames. Defaults to scene-change deduplication (`mode="scene"`).
    Fixed-interval sampling (`mode="fixed"`) is kept only for baseline comparisons.
    """
    if mode == "scene":
        return extract_keyframes(
            video_path,
            output_dir=output_dir,
            diff_threshold=diff_threshold,
            pixel_diff_threshold=pixel_diff_threshold,
            min_interval_s=min_interval_s,
        )
    if mode != "fixed":
        raise ValueError(f"Unsupported frame extraction mode: {mode!r}")

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found at: {video_path}")

    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    extracted: List[Dict[str, Any]] = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or frame_count <= 0:
            raise ValueError(f"Could not read valid video metadata from {video_path}")
        duration = frame_count / fps
        current_time = 0.0
        while current_time < duration:
            cap.set(cv2.CAP_PROP_POS_MSEC, current_time * 1000)
            ok, frame = cap.read()
            if ok:
                filename = f"frame_{int(current_time):06d}.jpg"
                frame_path = os.path.join(output_dir, filename)
                cv2.imwrite(frame_path, frame)
                extracted.append({
                    "timestamp": round(current_time, 2),
                    "filename": filename,
                    "path": frame_path,
                })
            current_time += interval_seconds
    finally:
        cap.release()
    return extracted


def build_video_evidence(
    frame_path: str,
    timestamp_s: float,
    source: str,
    ev_id: Optional[str] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Evidence:
    """
    Build a searchable `video_frame` Evidence object with OCR text in `content`
    and citation provenance (`timestamp`, `timestamp_s`, `frame_path`) in metadata.

    Separating searchable content from citation metadata fixes the bug where
    frames previously held only placeholder strings invisible to text retrieval.
    """
    ts_str = format_timestamp(timestamp_s)
    source_clean = Path(source).stem.lower()
    node_id = ev_id or f"{source_clean}_frame_{int(timestamp_s)}"

    ocr_text = ""
    ocr_available = False
    if frame_path and os.path.exists(frame_path):
        img_ev = extract_image(frame_path)
        ocr_available = bool(img_ev.metadata.get("ocr_available", False))
        ocr_text = img_ev.metadata.get("ocr_text", "").strip()

    content = (
        f"[Frame at {ts_str}] {ocr_text}"
        if ocr_text
        else f"[Frame at {ts_str}] (no extractable text)"
    )

    metadata: Dict[str, Any] = {
        "frame_path": str(Path(frame_path).resolve()) if frame_path else "",
        "filename": os.path.basename(frame_path) if frame_path else "",
        "timestamp_s": round(float(timestamp_s), 2),
        "timestamp": ts_str,
        "ocr_text": ocr_text,
        "ocr_available": ocr_available,
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    rounded_ts = round(float(timestamp_s), 2)
    return Evidence(
        id=node_id,
        content=content,
        modality="video_frame",
        source=source,
        start_s=rounded_ts,
        end_s=rounded_ts,
        timestamp=rounded_ts,
        entities=extract_entities(ocr_text),
        confidence=0.9 if ocr_text else 0.4,
        relationships=[],
        metadata=metadata,
    )


def extract_video_evidence(
    video_path: str,
    output_dir: str = "data/processed/frames",
    interval_seconds: float = 5.0,
    source_name: Optional[str] = None,
    mode: str = "scene",
    diff_threshold: float = 0.85,
    pixel_diff_threshold: float = 0.01,
    min_interval_s: float = 3.0,
    run_ocr: bool = True,
) -> List[Evidence]:
    """Extract deduplicated keyframes from a video and OCR them into Evidence objects."""
    source = source_name or os.path.basename(video_path)
    frames = extract_frames(
        video_path,
        output_dir=output_dir,
        interval_seconds=interval_seconds,
        mode=mode,
        diff_threshold=diff_threshold,
        pixel_diff_threshold=pixel_diff_threshold,
        min_interval_s=min_interval_s,
    )

    evidence_list: List[Evidence] = []
    for frame_info in frames:
        t = frame_info["timestamp"]
        frame_path = frame_info["path"]
        extra = {
            "filename": frame_info["filename"],
            "extraction_mode": mode,
        }
        if "hist_diff" in frame_info:
            extra["hist_diff"] = frame_info["hist_diff"]
            extra["pixel_diff"] = frame_info["pixel_diff"]

        if run_ocr:
            ev = build_video_evidence(
                frame_path=frame_path,
                timestamp_s=t,
                source=source,
                extra_metadata=extra,
            )
        else:
            ts_str = format_timestamp(t)
            source_clean = Path(source).stem.lower()
            extra.update({"frame_path": str(Path(frame_path).resolve()), "timestamp_s": t, "timestamp": ts_str})
            ev = Evidence(
                id=f"{source_clean}_frame_{int(t)}",
                content=f"[Frame at {ts_str}] (OCR pending)",
                modality="video_frame",
                source=source,
                start_s=t,
                end_s=t,
                timestamp=t,
                entities=[],
                confidence=0.5,
                relationships=[],
                metadata=extra,
            )
        evidence_list.append(ev)

    return evidence_list


if __name__ == "__main__":
    test_video = sys.argv[1] if len(sys.argv) > 1 else "data/raw/meeting.mp4"
    if os.path.exists(test_video):
        evidences = extract_video_evidence(test_video, "data/processed/frames")
        print(f"Extracted {len(evidences)} keyframe evidence item(s).")
    else:
        print(f"File not found: {test_video}. Place a talk video in data/raw/.")
