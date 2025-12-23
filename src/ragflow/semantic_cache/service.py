"""Semantic caching service for RAG queries."""

import logging
from datetime import datetime, timedelta
from typing import Any

from ragflow.semantic_cache.models import CacheEntry, CacheStats


logger = logging.getLogger(__name__)


class SemanticCacheService:
    """Semantic cache for RAG query-response pairs.

    Uses vector similarity to find cached responses for semantically
    similar queries.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.95,
        ttl_seconds: int = 3600,
        max_entries: int = 1000,
    ) -> None:
        """Initialize the semantic cache.

        Args:
            similarity_threshold: Minimum similarity for cache hit (0-1).
            ttl_seconds: Time-to-live for cache entries in seconds.
            max_entries: Maximum number of entries to cache.
        """
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._cache: dict[str, CacheEntry] = {}
        self._stats = CacheStats()

    async def get(
        self,
        query: str,
        query_embedding: list[float],
    ) -> dict[str, Any] | None:
        """Look up a cached response for a similar query.

        Args:
            query: The query text.
            query_embedding: Vector embedding of the query.

        Returns:
            Cached response dict or None if not found.
        """
        now = datetime.utcnow()

        for entry in self._cache.values():
            # Check expiration
            if entry.expires_at and entry.expires_at < now:
                continue

            # Calculate similarity
            similarity = self._cosine_similarity(
                query_embedding, entry.query_embedding
            )

            if similarity >= self.similarity_threshold:
                entry.hit_count += 1
                self._stats.hit_count += 1
                logger.debug(
                    "Cache hit for query (similarity=%.3f): %s",
                    similarity,
                    query[:50],
                )
                return {
                    "content": entry.response_content,
                    "confidence": entry.confidence,
                    "sources": entry.sources,
                    "metadata": {
                        **entry.metadata,
                        "cache_similarity": similarity,
                        "cache_hits": entry.hit_count,
                    },
                }

        self._stats.miss_count += 1
        return None

    async def set(
        self,
        query: str,
        query_embedding: list[float],
        response: dict[str, Any],
        ttl_override: int | None = None,
    ) -> None:
        """Cache a query-response pair.

        Args:
            query: The query text.
            query_embedding: Vector embedding of the query.
            response: Response data to cache.
            ttl_override: Optional TTL override in seconds.
        """
        # Evict if at capacity
        if len(self._cache) >= self.max_entries:
            await self._evict_oldest()

        ttl = ttl_override or self.ttl_seconds
        now = datetime.utcnow()

        entry = CacheEntry(
            query=query,
            query_embedding=query_embedding,
            response_content=response.get("content", ""),
            confidence=response.get("confidence", 0.0),
            sources=response.get("sources", []),
            metadata=response.get("metadata", {}),
            created_at=now,
            expires_at=now + timedelta(seconds=ttl),
        )

        # Use query hash as key
        key = self._hash_query(query)
        self._cache[key] = entry
        self._stats.total_entries = len(self._cache)

        logger.debug("Cached response for query: %s", query[:50])

    async def invalidate(self, query: str) -> bool:
        """Invalidate a cached entry.

        Args:
            query: The query to invalidate.

        Returns:
            True if an entry was removed, False otherwise.
        """
        key = self._hash_query(query)
        if key in self._cache:
            del self._cache[key]
            self._stats.total_entries = len(self._cache)
            return True
        return False

    async def clear(self) -> int:
        """Clear all cached entries.

        Returns:
            Number of entries cleared.
        """
        count = len(self._cache)
        self._cache.clear()
        self._stats = CacheStats()
        return count

    def get_stats(self) -> CacheStats:
        """Get cache statistics.

        Returns:
            Current cache statistics.
        """
        if self._cache:
            entries = list(self._cache.values())
            self._stats.oldest_entry = min(e.created_at for e in entries)
            self._stats.newest_entry = max(e.created_at for e in entries)
        return self._stats

    async def _evict_oldest(self) -> None:
        """Evict the oldest cache entry."""
        if not self._cache:
            return

        oldest_key = min(
            self._cache.keys(),
            key=lambda k: self._cache[k].created_at,
        )
        del self._cache[oldest_key]
        self._stats.total_entries = len(self._cache)

    def _hash_query(self, query: str) -> str:
        """Generate a hash key for a query."""
        import hashlib
        return hashlib.sha256(query.encode()).hexdigest()[:16]

    def _cosine_similarity(
        self,
        vec1: list[float],
        vec2: list[float],
    ) -> float:
        """Calculate cosine similarity between two vectors."""
        if len(vec1) != len(vec2):
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = sum(a * a for a in vec1) ** 0.5
        norm2 = sum(b * b for b in vec2) ** 0.5

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)
