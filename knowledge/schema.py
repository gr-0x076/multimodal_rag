from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple

VALID_MODALITIES = frozenset({"pdf", "image", "audio", "video_frame", "text"})


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS."""
    total_seconds = max(0, int(round(seconds)))
    mins, secs = divmod(total_seconds, 60)
    return f"{mins:02d}:{secs:02d}"


def format_timestamp_range(start_s: float, end_s: float) -> str:
    """Format a [start_s, end_s] span as MM:SS-MM:SS."""
    return f"{format_timestamp(start_s)}-{format_timestamp(end_s)}"


def _to_optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    return float(value)


@dataclass
class Evidence:
    """
    Unified Evidence Object Schema for ContextMesh Multimodal RAG.
    All ingestion pipelines (Video, Audio, PDF, Image) produce Evidence objects
    conforming to this contract.

    Temporal fields `start_s` and `end_s` are first-class attributes so
    downstream modules do not need modality-specific metadata parsing.
    `timestamp` is retained as a backwards-compatible alias for `start_s`.
    `confidence` defaults to `None` rather than an unexplained `1.0` so
    missing calibration is explicit.
    """
    id: str
    content: str
    modality: str                                        # 'pdf', 'image', 'audio', 'video_frame', 'text'
    source: str                                          # Original file name (e.g., 'architecture.pdf', 'talk.mp4')
    start_s: Optional[float] = None                      # Start timestamp in seconds (audio/video/frames)
    end_s: Optional[float] = None                        # End timestamp in seconds (audio window or frame instant)
    timestamp: Optional[float] = None                    # Backwards-compatible alias for start_s
    page: Optional[int] = None                           # Page number (for PDF / multi-page documents)
    entities: List[str] = field(default_factory=list)    # Extracted domain-agnostic entities
    confidence: Optional[float] = None                   # Optional confidence score (0.0 to 1.0), None if unspecified
    relationships: List[str] = field(default_factory=list)  # IDs of non-rejected connected Evidence objects
    metadata: Dict[str, Any] = field(default_factory=dict)  # Modality-specific provenance metadata

    def __post_init__(self) -> None:
        if self.start_s is not None:
            self.start_s = float(self.start_s)
        if self.end_s is not None:
            self.end_s = float(self.end_s)
        if self.timestamp is not None:
            self.timestamp = float(self.timestamp)

        # Backfill explicit temporal fields from legacy timestamp / metadata keys
        if self.start_s is None:
            if self.timestamp is not None:
                self.start_s = self.timestamp
            else:
                meta_start = self.metadata.get(
                    "start_s",
                    self.metadata.get("start", self.metadata.get("timestamp_s")),
                )
                self.start_s = _to_optional_float(meta_start)

        if self.timestamp is None and self.start_s is not None:
            self.timestamp = self.start_s

        if self.end_s is None:
            meta_end = self.metadata.get("end_s", self.metadata.get("end"))
            self.end_s = _to_optional_float(meta_end)
            if self.end_s is None and self.modality == "video_frame" and self.start_s is not None:
                self.end_s = self.start_s

        if self.page is not None:
            self.page = int(self.page)

        if self.confidence is not None:
            self.confidence = float(self.confidence)

        self.validate()

    def validate(self) -> None:
        """Validate core schema and provenance invariants."""
        if not self.id or not str(self.id).strip():
            raise ValueError("Evidence.id must be a non-empty string.")
        if not self.source or not str(self.source).strip():
            raise ValueError(f"Evidence {self.id!r}: source must be a non-empty string.")
        if self.modality not in VALID_MODALITIES:
            raise ValueError(
                f"Evidence {self.id!r}: invalid modality {self.modality!r}; "
                f"expected one of {sorted(VALID_MODALITIES)}."
            )
        if self.confidence is not None and not (0.0 <= self.confidence <= 1.0):
            raise ValueError(
                f"Evidence {self.id!r}: confidence {self.confidence} must be within [0.0, 1.0]."
            )
        if self.start_s is not None and self.end_s is not None and self.end_s < self.start_s:
            raise ValueError(
                f"Evidence {self.id!r}: end_s ({self.end_s}) cannot be earlier than start_s ({self.start_s})."
            )
        if self.page is not None and self.page < 1:
            raise ValueError(f"Evidence {self.id!r}: page ({self.page}) must be >= 1.")

    def temporal_span(self) -> Optional[Tuple[float, float]]:
        """Return `(start_s, end_s)` when temporal information is available."""
        if self.start_s is None:
            return None
        return (self.start_s, self.end_s if self.end_s is not None else self.start_s)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "modality": self.modality,
            "source": self.source,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "timestamp": self.timestamp,
            "page": self.page,
            "entities": self.entities,
            "confidence": self.confidence,
            "relationships": self.relationships,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Evidence":
        raw_conf = data.get("confidence")
        return cls(
            id=data["id"],
            content=data["content"],
            modality=data["modality"],
            source=data["source"],
            start_s=data.get("start_s"),
            end_s=data.get("end_s"),
            timestamp=data.get("timestamp"),
            page=data.get("page"),
            entities=list(data.get("entities", [])),
            confidence=float(raw_conf) if raw_conf is not None else None,
            relationships=list(data.get("relationships", [])),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class GroundedAnswer:
    """
    Standard answer contract returned by the ContextMesh QA pipeline.
    Tracks grounding citations and explicit abstention state.
    """
    query: str
    answer: str
    cited_evidence: List[Evidence] = field(default_factory=list)
    modalities_used: List[str] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)
    refused: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "cited_evidence": [ev.to_dict() for ev in self.cited_evidence],
            "modalities_used": self.modalities_used,
            "citations": self.citations,
            "refused": self.refused,
            "metadata": self.metadata,
        }
