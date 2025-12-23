"""Semantic cache models."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class CacheEntry:
    """A cached query-response pair."""

    query: str
    query_embedding: list[float]
    response_content: str
    confidence: float
    sources: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    expires_at: datetime | None = None
    hit_count: int = 0


@dataclass
class CacheStats:
    """Cache performance statistics."""

    total_entries: int = 0
    hit_count: int = 0
    miss_count: int = 0
    memory_bytes: int = 0
    avg_similarity: float = 0.0
    oldest_entry: datetime | None = None
    newest_entry: datetime | None = None

    @property
    def hit_rate(self) -> float:
        """Calculate cache hit rate."""
        total = self.hit_count + self.miss_count
        return self.hit_count / total if total > 0 else 0.0
