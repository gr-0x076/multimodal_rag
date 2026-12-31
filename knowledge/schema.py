from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS."""
    total_seconds = max(0, int(round(seconds)))
    mins, secs = divmod(total_seconds, 60)
    return f"{mins:02d}:{secs:02d}"


def format_timestamp_range(start_s: float, end_s: float) -> str:
    """Format a [start_s, end_s] span as MM:SS-MM:SS."""
    return f"{format_timestamp(start_s)}-{format_timestamp(end_s)}"


@dataclass
class Evidence:
    """
    Unified Evidence Object Schema for ContextMesh Multimodal RAG.
    All ingestion pipelines (Video, Audio, PDF, Image) produce Evidence objects
    conforming to this contract.
    """
    id: str
    content: str
    modality: str                                        # 'pdf', 'image', 'audio', 'video_frame', 'text'
    source: str                                          # Original file name (e.g., 'architecture.pdf', 'talk.mp4')
    timestamp: Optional[float] = None                    # Start timestamp in seconds (for audio/video/frames)
    page: Optional[int] = None                           # Page number (for PDF / multi-page documents)
    entities: List[str] = field(default_factory=list)    # Extracted domain-agnostic entities
    confidence: float = 1.0                              # Confidence score (0.0 to 1.0)
    relationships: List[str] = field(default_factory=list)  # IDs of connected Evidence objects
    metadata: Dict[str, Any] = field(default_factory=dict)  # Modality-specific provenance metadata

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "modality": self.modality,
            "source": self.source,
            "timestamp": self.timestamp,
            "page": self.page,
            "entities": self.entities,
            "confidence": self.confidence,
            "relationships": self.relationships,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Evidence":
        return cls(
            id=data["id"],
            content=data["content"],
            modality=data["modality"],
            source=data["source"],
            timestamp=data.get("timestamp"),
            page=data.get("page"),
            entities=list(data.get("entities", [])),
            confidence=float(data.get("confidence", 1.0)),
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
