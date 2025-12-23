"""
RAGFlow common models.

Provides shared data models used across all RAGFlow components.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class ResponseStatus(str, Enum):
    """Status of a RAG response."""

    SUCCESS = "success"
    PARTIAL = "partial"
    NO_ANSWER = "no_answer"
    ERROR = "error"


class ConfidenceLevel(str, Enum):
    """Confidence level for responses."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    VERY_LOW = "very_low"


@dataclass
class SourceAttribution:
    """Attribution to a source document.

    Tracks which parts of a response came from which source documents,
    enabling transparency and fact-checking.

    Attributes:
        source_id: Unique identifier of the source document.
        chunk_id: Identifier of the specific chunk within the document.
        content: The relevant content from the source.
        relevance_score: Semantic similarity score (0-1).
        start_char: Start position in the response (if applicable).
        end_char: End position in the response (if applicable).
        metadata: Additional source metadata.
    """

    source_id: str
    chunk_id: str
    content: str
    relevance_score: float
    start_char: int | None = None
    end_char: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    """A chunk of content retrieved from the knowledge base.

    Attributes:
        id: Unique chunk identifier.
        content: The text content of the chunk.
        source_id: Document ID this chunk belongs to.
        score: Retrieval/relevance score.
        metadata: Chunk metadata (title, author, date, etc.).
        embedding: Optional embedding vector.
    """

    id: str
    content: str
    source_id: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None


@dataclass
class VerificationResult:
    """Result of verification process (CoVe or Self-RAG).

    Attributes:
        verified: Whether the content passed verification.
        confidence: Confidence score of verification (0-1).
        issues: List of detected issues/inconsistencies.
        corrections: Suggested corrections if issues found.
    """

    verified: bool
    confidence: float
    issues: list[str] = field(default_factory=list)
    corrections: dict[str, str] = field(default_factory=dict)


@dataclass
class RAGResponse:
    """Complete RAG response with metadata and attributions.

    This is the primary response object returned by RAGFlow services.

    Attributes:
        content: The generated response text.
        status: Response status (success, partial, no_answer, error).
        confidence: Confidence level of the response.
        confidence_score: Numeric confidence score (0-1).
        sources: Source attributions for the response.
        retrieved_chunks: Raw retrieved chunks before generation.
        verification: Optional verification result.
        reasoning_steps: Steps taken during agentic reasoning.
        metadata: Additional response metadata.
        created_at: Timestamp of response creation.
        session_id: Session identifier if applicable.
        query: Original query that generated this response.

    Example:
        >>> response = RAGResponse(
        ...     content="Python was created by Guido van Rossum...",
        ...     status=ResponseStatus.SUCCESS,
        ...     confidence=ConfidenceLevel.HIGH,
        ...     confidence_score=0.95,
        ...     sources=[SourceAttribution(...)]
        ... )
    """

    content: str
    status: ResponseStatus
    confidence: ConfidenceLevel
    confidence_score: float
    sources: list[SourceAttribution] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    verification: VerificationResult | None = None
    reasoning_steps: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    session_id: str | None = None
    query: str | None = None

    @property
    def is_confident(self) -> bool:
        """Check if response has high confidence."""
        return self.confidence in (ConfidenceLevel.HIGH, ConfidenceLevel.MEDIUM)

    @property
    def has_sources(self) -> bool:
        """Check if response has source attributions."""
        return len(self.sources) > 0

    @property
    def source_count(self) -> int:
        """Get number of source attributions."""
        return len(self.sources)

    def to_dict(self) -> dict[str, Any]:
        """Convert response to dictionary."""
        return {
            "content": self.content,
            "status": self.status.value,
            "confidence": self.confidence.value,
            "confidence_score": self.confidence_score,
            "sources": [
                {
                    "source_id": s.source_id,
                    "chunk_id": s.chunk_id,
                    "relevance_score": s.relevance_score,
                    "metadata": s.metadata,
                }
                for s in self.sources
            ],
            "reasoning_steps": self.reasoning_steps,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "session_id": self.session_id,
        }


@dataclass
class QueryContext:
    """Context for a RAG query.

    Attributes:
        query: The user's query text.
        session_id: Session identifier for conversation history.
        user_id: Optional user identifier.
        history: Previous conversation messages.
        filters: Metadata filters for retrieval.
        max_sources: Maximum sources to retrieve.
        include_reasoning: Whether to include reasoning steps.
        metadata: Additional query context.
    """

    query: str
    session_id: str | None = None
    user_id: str | None = None
    history: list[dict[str, str]] = field(default_factory=list)
    filters: dict[str, Any] | None = None
    max_sources: int = 10
    include_reasoning: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
