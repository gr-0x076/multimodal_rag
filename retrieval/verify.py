"""
ContextMesh — Multimodal Citation Verification.

Verifies every inline citation emitted by the LLM against the actually-retrieved
Evidence objects:
  - PDF pages:    [filename p. X]
  - Audio/Frames: [filename MM:SS] (checks [start_s, end_s] window membership)
  - Images:       [filename]

Unverified citations are stripped. If no verified citation remains on a
non-refusal answer, returns UNVERIFIED_PHRASE instead of trusting LLM memory.
"""

import re
from typing import List, Set, Tuple

from knowledge.schema import Evidence
from retrieval.grounding import REFUSAL_PHRASE, UNVERIFIED_PHRASE

_PAGE_RE = re.compile(r"\[([\w.\-]+)\s+p\.\s*(\d+)\]")
_TS_RE = re.compile(r"\[([\w.\-]+)\s+(\d{2}):(\d{2})(?:\s*[-–]\s*(\d{2}):(\d{2}))?\]")
_IMG_RE = re.compile(r"\[([\w.\-]+\.(?:png|jpg|jpeg|webp))\]", re.IGNORECASE)


def _ts_to_seconds(mm: str, ss: str) -> int:
    return int(mm) * 60 + int(ss)


def _audio_window_bounds(ev: Evidence) -> Tuple[float, float]:
    start = ev.start_s
    if start is None:
        start = ev.metadata.get("start_s", ev.metadata.get("start", ev.timestamp or 0.0))
    end = ev.end_s
    if end is None:
        end = ev.metadata.get("end_s", ev.metadata.get("end", start))
    return float(start), float(end)


def verify_answer_with_citations(
    answer: str,
    evidence: List[Evidence],
    ts_tolerance_s: float = 1.0,
) -> Tuple[str, List[str]]:
    """
    Validate inline citations against retrieved Evidence.
    Returns `(cleaned_answer, verified_citations)`.
    """
    if REFUSAL_PHRASE in answer:
        return REFUSAL_PHRASE, []

    valid_pages: Set[Tuple[str, int]] = {
        (ev.source, int(ev.page))
        for ev in evidence
        if ev.modality == "pdf" and ev.page is not None
    }
    valid_ranges: List[Tuple[str, float, float]] = []
    for ev in evidence:
        if ev.modality == "audio" and (ev.start_s is not None or ev.timestamp is not None):
            s, e = _audio_window_bounds(ev)
            valid_ranges.append((ev.source, s - ts_tolerance_s, e + ts_tolerance_s))
        elif ev.modality == "video_frame" and (ev.start_s is not None or ev.timestamp is not None):
            t = float(
                ev.start_s
                if ev.start_s is not None
                else ev.metadata.get("timestamp_s", ev.timestamp)
            )
            valid_ranges.append((ev.source, t - ts_tolerance_s, t + ts_tolerance_s))
    valid_images: Set[str] = {
        ev.source.lower() for ev in evidence if ev.modality == "image"
    }

    verified: List[str] = []

    def check_page(match: re.Match) -> str:
        src, page_num = match.group(1), int(match.group(2))
        if (src, page_num) in valid_pages:
            tag = match.group(0)
            if tag not in verified:
                verified.append(tag)
            return tag
        return ""

    def check_ts(match: re.Match) -> str:
        src = match.group(1)
        start_s = _ts_to_seconds(match.group(2), match.group(3))
        end_s = (
            _ts_to_seconds(match.group(4), match.group(5))
            if match.group(4) is not None and match.group(5) is not None
            else start_s
        )
        if end_s >= start_s and any(
            r_src == src and lo <= start_s and end_s <= hi
            for r_src, lo, hi in valid_ranges
        ):
            tag = match.group(0)
            if tag not in verified:
                verified.append(tag)
            return tag
        return ""

    def check_img(match: re.Match) -> str:
        src = match.group(1)
        if src.lower() in valid_images:
            tag = match.group(0)
            if tag not in verified:
                verified.append(tag)
            return tag
        return ""

    cleaned = _PAGE_RE.sub(check_page, answer)
    cleaned = _TS_RE.sub(check_ts, cleaned)
    cleaned = _IMG_RE.sub(check_img, cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()

    if not verified:
        return UNVERIFIED_PHRASE, []
    return cleaned, verified


def verify_answer(answer: str, evidence: List[Evidence]) -> str:
    """Convenience wrapper returning only the verified answer text."""
    cleaned, _ = verify_answer_with_citations(answer, evidence)
    return cleaned
