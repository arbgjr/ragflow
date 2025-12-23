"""
Document chunking service implementation.

Implements various chunking strategies for document processing.
"""

import logging
import re
import uuid
from typing import Iterator

from ragflow.chunking.models import (
    Chunk,
    ChunkingConfig,
    ChunkingResult,
    ChunkingStrategy,
    ChunkMetadata,
)

logger = logging.getLogger(__name__)


class ChunkingService:
    """Service for chunking documents.

    Implements multiple chunking strategies:
    - FIXED_SIZE: Fixed character count chunks
    - SENTENCE: Split at sentence boundaries
    - PARAGRAPH: Split at paragraph boundaries
    - SEMANTIC: (requires embeddings) semantic similarity
    - HIERARCHICAL: Multi-level chunks
    - SLIDING_WINDOW: Overlapping windows
    - RECURSIVE: Recursive splitting with separators

    Example:
        >>> service = ChunkingService()
        >>> result = service.chunk(document_text, source="doc1")
        >>> for chunk in result.chunks:
        ...     print(chunk.content[:50])
    """

    def __init__(self, config: ChunkingConfig | None = None):
        """Initialize chunking service.

        Args:
            config: Chunking configuration.
        """
        self.config = config or ChunkingConfig()

    def chunk(
        self,
        text: str,
        source: str = "unknown",
        strategy: ChunkingStrategy | None = None,
    ) -> ChunkingResult:
        """Chunk a document.

        Args:
            text: Document text to chunk.
            source: Source document identifier.
            strategy: Strategy to use (uses config default if not specified).

        Returns:
            ChunkingResult with generated chunks.
        """
        strategy = strategy or self.config.strategy

        if strategy == ChunkingStrategy.FIXED_SIZE:
            chunks = list(self._fixed_size_chunks(text, source))
        elif strategy == ChunkingStrategy.SENTENCE:
            chunks = list(self._sentence_chunks(text, source))
        elif strategy == ChunkingStrategy.PARAGRAPH:
            chunks = list(self._paragraph_chunks(text, source))
        elif strategy == ChunkingStrategy.SLIDING_WINDOW:
            chunks = list(self._sliding_window_chunks(text, source))
        elif strategy == ChunkingStrategy.RECURSIVE:
            chunks = list(self._recursive_chunks(text, source))
        elif strategy == ChunkingStrategy.HIERARCHICAL:
            chunks = list(self._hierarchical_chunks(text, source))
        else:
            chunks = list(self._recursive_chunks(text, source))

        return ChunkingResult(
            chunks=chunks,
            strategy_used=strategy,
        )

    def _fixed_size_chunks(
        self,
        text: str,
        source: str,
    ) -> Iterator[Chunk]:
        """Generate fixed-size chunks."""
        chunk_size = self.config.chunk_size
        overlap = self.config.chunk_overlap

        start = 0
        chunk_index = 0
        total_chunks = len(text) // (chunk_size - overlap) + 1

        while start < len(text):
            end = start + chunk_size

            # Adjust end if respecting sentence boundaries
            if self.config.respect_sentence_boundaries and end < len(text):
                # Try to find sentence end
                sentence_end = self._find_sentence_end(text, start, end)
                if sentence_end > start:
                    end = sentence_end

            content = text[start:end].strip()

            if len(content) >= self.config.min_chunk_size:
                yield Chunk(
                    id=str(uuid.uuid4()),
                    content=content,
                    metadata=ChunkMetadata(
                        source=source,
                        chunk_index=chunk_index,
                        total_chunks=total_chunks,
                        start_char=start,
                        end_char=end,
                        overlap_with_previous=overlap if chunk_index > 0 else 0,
                    ),
                )
                chunk_index += 1

            start = end - overlap

    def _sentence_chunks(
        self,
        text: str,
        source: str,
    ) -> Iterator[Chunk]:
        """Generate chunks at sentence boundaries."""
        sentences = self._split_sentences(text)

        current_chunk = []
        current_size = 0
        chunk_index = 0
        start_char = 0

        for sentence in sentences:
            sentence_len = len(sentence)

            if current_size + sentence_len > self.config.chunk_size and current_chunk:
                # Yield current chunk
                content = " ".join(current_chunk)
                yield Chunk(
                    id=str(uuid.uuid4()),
                    content=content,
                    metadata=ChunkMetadata(
                        source=source,
                        chunk_index=chunk_index,
                        start_char=start_char,
                        end_char=start_char + len(content),
                    ),
                )
                chunk_index += 1
                start_char += len(content) + 1
                current_chunk = []
                current_size = 0

            current_chunk.append(sentence)
            current_size += sentence_len + 1

        # Yield remaining
        if current_chunk:
            content = " ".join(current_chunk)
            if len(content) >= self.config.min_chunk_size:
                yield Chunk(
                    id=str(uuid.uuid4()),
                    content=content,
                    metadata=ChunkMetadata(
                        source=source,
                        chunk_index=chunk_index,
                        start_char=start_char,
                        end_char=start_char + len(content),
                    ),
                )

    def _paragraph_chunks(
        self,
        text: str,
        source: str,
    ) -> Iterator[Chunk]:
        """Generate chunks at paragraph boundaries."""
        paragraphs = text.split("\n\n")

        current_chunk = []
        current_size = 0
        chunk_index = 0
        start_char = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_len = len(para)

            # If single paragraph exceeds max, split it
            if para_len > self.config.max_chunk_size:
                # Yield current chunk first
                if current_chunk:
                    content = "\n\n".join(current_chunk)
                    yield Chunk(
                        id=str(uuid.uuid4()),
                        content=content,
                        metadata=ChunkMetadata(
                            source=source,
                            chunk_index=chunk_index,
                            start_char=start_char,
                            end_char=start_char + len(content),
                        ),
                    )
                    chunk_index += 1
                    start_char += len(content) + 2
                    current_chunk = []
                    current_size = 0

                # Split long paragraph by sentences
                for sub_chunk in self._sentence_chunks(para, source):
                    sub_chunk.metadata.chunk_index = chunk_index
                    yield sub_chunk
                    chunk_index += 1
                continue

            if current_size + para_len > self.config.chunk_size and current_chunk:
                content = "\n\n".join(current_chunk)
                yield Chunk(
                    id=str(uuid.uuid4()),
                    content=content,
                    metadata=ChunkMetadata(
                        source=source,
                        chunk_index=chunk_index,
                        start_char=start_char,
                        end_char=start_char + len(content),
                    ),
                )
                chunk_index += 1
                start_char += len(content) + 2
                current_chunk = []
                current_size = 0

            current_chunk.append(para)
            current_size += para_len + 2

        if current_chunk:
            content = "\n\n".join(current_chunk)
            if len(content) >= self.config.min_chunk_size:
                yield Chunk(
                    id=str(uuid.uuid4()),
                    content=content,
                    metadata=ChunkMetadata(
                        source=source,
                        chunk_index=chunk_index,
                        start_char=start_char,
                        end_char=start_char + len(content),
                    ),
                )

    def _sliding_window_chunks(
        self,
        text: str,
        source: str,
    ) -> Iterator[Chunk]:
        """Generate overlapping sliding window chunks."""
        chunk_size = self.config.chunk_size
        stride = chunk_size - self.config.chunk_overlap

        chunk_index = 0
        for start in range(0, len(text), stride):
            end = min(start + chunk_size, len(text))
            content = text[start:end].strip()

            if len(content) >= self.config.min_chunk_size:
                yield Chunk(
                    id=str(uuid.uuid4()),
                    content=content,
                    metadata=ChunkMetadata(
                        source=source,
                        chunk_index=chunk_index,
                        start_char=start,
                        end_char=end,
                        overlap_with_previous=self.config.chunk_overlap
                        if chunk_index > 0
                        else 0,
                    ),
                )
                chunk_index += 1

            if end >= len(text):
                break

    def _recursive_chunks(
        self,
        text: str,
        source: str,
        separators: list[str] | None = None,
    ) -> Iterator[Chunk]:
        """Recursively chunk using separators."""
        separators = separators or self.config.separators.copy()

        if not separators:
            # Base case: just split by size
            yield from self._fixed_size_chunks(text, source)
            return

        separator = separators[0]
        remaining_separators = separators[1:]

        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)

        current_chunk = []
        current_size = 0
        chunk_index = 0

        for split in splits:
            split_len = len(split)

            # If split is too large, recursively chunk it
            if split_len > self.config.chunk_size and remaining_separators:
                # Yield current chunk first
                if current_chunk:
                    content = separator.join(current_chunk)
                    if len(content) >= self.config.min_chunk_size:
                        yield Chunk(
                            id=str(uuid.uuid4()),
                            content=content,
                            metadata=ChunkMetadata(
                                source=source,
                                chunk_index=chunk_index,
                            ),
                        )
                        chunk_index += 1
                    current_chunk = []
                    current_size = 0

                # Recursively chunk the large split
                for sub_chunk in self._recursive_chunks(
                    split, source, remaining_separators
                ):
                    sub_chunk.metadata.chunk_index = chunk_index
                    yield sub_chunk
                    chunk_index += 1
                continue

            if current_size + split_len > self.config.chunk_size and current_chunk:
                content = separator.join(current_chunk)
                if len(content) >= self.config.min_chunk_size:
                    yield Chunk(
                        id=str(uuid.uuid4()),
                        content=content,
                        metadata=ChunkMetadata(
                            source=source,
                            chunk_index=chunk_index,
                        ),
                    )
                    chunk_index += 1
                current_chunk = []
                current_size = 0

            current_chunk.append(split)
            current_size += split_len + len(separator)

        if current_chunk:
            content = separator.join(current_chunk)
            if len(content) >= self.config.min_chunk_size:
                yield Chunk(
                    id=str(uuid.uuid4()),
                    content=content,
                    metadata=ChunkMetadata(
                        source=source,
                        chunk_index=chunk_index,
                    ),
                )

    def _hierarchical_chunks(
        self,
        text: str,
        source: str,
    ) -> Iterator[Chunk]:
        """Generate hierarchical multi-level chunks."""
        levels = self.config.hierarchical_levels

        # Level 0: Document summary (large chunks)
        # Level 1: Section chunks (medium)
        # Level 2: Paragraph chunks (small)

        level_sizes = [
            self.config.chunk_size * (2 ** (levels - i - 1)) for i in range(levels)
        ]

        for level in range(levels):
            chunk_size = level_sizes[level]
            overlap = min(self.config.chunk_overlap, chunk_size // 4)

            config = ChunkingConfig(
                chunk_size=chunk_size,
                chunk_overlap=overlap,
                min_chunk_size=chunk_size // 4,
            )

            parent_service = ChunkingService(config)
            result = parent_service.chunk(text, source, ChunkingStrategy.FIXED_SIZE)

            for chunk in result.chunks:
                chunk.metadata.level = level
                # Link to parent (higher level chunk)
                if level > 0:
                    parent_idx = chunk.metadata.chunk_index // 2
                    chunk.metadata.parent_id = f"{source}_L{level - 1}_{parent_idx}"
                chunk.id = f"{source}_L{level}_{chunk.metadata.chunk_index}"
                yield chunk

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        # Simple sentence splitting
        pattern = r"(?<=[.!?])\s+"
        sentences = re.split(pattern, text)
        return [s.strip() for s in sentences if s.strip()]

    def _find_sentence_end(self, text: str, start: int, end: int) -> int:
        """Find nearest sentence end in range."""
        search_text = text[start:end]

        # Look for sentence-ending punctuation
        for pattern in [". ", "! ", "? "]:
            last_pos = search_text.rfind(pattern)
            if last_pos != -1:
                return start + last_pos + 1

        return end
