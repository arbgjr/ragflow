"""
Document chunking models.

Defines data models for various chunking strategies.
"""

from dataclasses import dataclass, field
from enum import Enum


class ChunkingStrategy(str, Enum):
    """Strategy for chunking documents."""

    FIXED_SIZE = "fixed_size"  # Fixed character/token count
    SENTENCE = "sentence"  # Sentence boundaries
    PARAGRAPH = "paragraph"  # Paragraph boundaries
    SEMANTIC = "semantic"  # Semantic similarity
    HIERARCHICAL = "hierarchical"  # Multi-level chunks
    SLIDING_WINDOW = "sliding_window"  # Overlapping windows
    RECURSIVE = "recursive"  # Recursive splitting


@dataclass
class ChunkMetadata:
    """Metadata for a document chunk.

    Attributes:
        source: Source document identifier.
        chunk_index: Index within the document.
        total_chunks: Total chunks from this document.
        start_char: Starting character position.
        end_char: Ending character position.
        level: Hierarchy level (for hierarchical chunking).
        parent_id: Parent chunk ID (for hierarchical).
        overlap_with_previous: Overlap with previous chunk.
    """

    source: str
    chunk_index: int
    total_chunks: int = 0
    start_char: int = 0
    end_char: int = 0
    level: int = 0
    parent_id: str | None = None
    overlap_with_previous: int = 0


@dataclass
class Chunk:
    """A document chunk.

    Attributes:
        id: Unique chunk identifier.
        content: Chunk text content.
        metadata: Chunk metadata.
        embedding: Embedding vector (if computed).
    """

    id: str
    content: str
    metadata: ChunkMetadata
    embedding: list[float] | None = None

    @property
    def token_estimate(self) -> int:
        """Estimate token count (rough: chars / 4)."""
        return len(self.content) // 4


@dataclass
class ChunkingConfig:
    """Configuration for chunking.

    Attributes:
        strategy: Chunking strategy to use.
        chunk_size: Target chunk size in characters.
        chunk_overlap: Overlap between chunks.
        min_chunk_size: Minimum chunk size.
        max_chunk_size: Maximum chunk size.
        separators: Separators for recursive chunking.
        respect_sentence_boundaries: Try to break at sentences.
        hierarchical_levels: Number of levels for hierarchical.
    """

    strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE
    chunk_size: int = 512
    chunk_overlap: int = 50
    min_chunk_size: int = 100
    max_chunk_size: int = 2000
    separators: list[str] = field(
        default_factory=lambda: ["\n\n", "\n", ". ", " ", ""]
    )
    respect_sentence_boundaries: bool = True
    hierarchical_levels: int = 3


@dataclass
class ChunkingResult:
    """Result of chunking operation.

    Attributes:
        chunks: List of generated chunks.
        total_chunks: Total number of chunks.
        average_size: Average chunk size.
        strategy_used: Strategy that was used.
    """

    chunks: list[Chunk]
    total_chunks: int = 0
    average_size: float = 0.0
    strategy_used: ChunkingStrategy = ChunkingStrategy.RECURSIVE

    def __post_init__(self) -> None:
        """Compute derived fields."""
        self.total_chunks = len(self.chunks)
        if self.chunks:
            self.average_size = sum(len(c.content) for c in self.chunks) / len(
                self.chunks
            )
