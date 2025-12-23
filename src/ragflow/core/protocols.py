"""
RAGFlow protocols for provider abstractions.

Defines the interfaces that external providers must implement to integrate
with RAGFlow. This allows RAGFlow to remain provider-agnostic.
"""

from abc import abstractmethod
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class EmbeddingProviderProtocol(Protocol):
    """Protocol for embedding generation providers.

    Implementations must provide methods to generate embeddings for
    text content. Examples: OpenAI embeddings, Sentence Transformers.

    Example:
        >>> class OpenAIEmbeddings:
        ...     async def embed(self, text: str) -> list[float]:
        ...         # Generate embedding via OpenAI API
        ...         return [0.1, 0.2, ...]
        ...
        ...     async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        ...         return [await self.embed(t) for t in texts]
    """

    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        """Generate embedding for a single text.

        Args:
            text: Text to embed.

        Returns:
            Embedding vector as a list of floats.
        """
        ...

    @abstractmethod
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors.
        """
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the dimension of generated embeddings."""
        ...


@runtime_checkable
class LLMProviderProtocol(Protocol):
    """Protocol for LLM generation providers.

    Implementations must provide methods to generate text responses.
    Examples: OpenAI GPT, Anthropic Claude, Ollama.

    Example:
        >>> class OpenAIProvider:
        ...     async def generate(
        ...         self,
        ...         messages: list[dict],
        ...         **kwargs
        ...     ) -> dict[str, Any]:
        ...         # Call OpenAI API
        ...         return {"content": "Response...", "model": "gpt-4"}
    """

    @abstractmethod
    async def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate a response from the LLM.

        Args:
            messages: List of message dicts with "role" and "content".
            temperature: Sampling temperature (0-2).
            max_tokens: Maximum tokens to generate.
            **kwargs: Additional provider-specific parameters.

        Returns:
            Dict containing at least "content" key with response text.
        """
        ...

    @abstractmethod
    async def generate_structured(
        self,
        messages: list[dict[str, str]],
        response_schema: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate a structured response matching a schema.

        Args:
            messages: List of message dicts.
            response_schema: JSON schema for expected response.
            **kwargs: Additional parameters.

        Returns:
            Parsed response matching the schema.
        """
        ...


@runtime_checkable
class SearchProviderProtocol(Protocol):
    """Protocol for search/retrieval providers.

    Implementations must provide methods to search and retrieve
    documents from a knowledge base. Examples: Elasticsearch,
    Pinecone, Qdrant, PostgreSQL pgvector.

    Example:
        >>> class VectorDBSearch:
        ...     async def search(
        ...         self,
        ...         query_embedding: list[float],
        ...         top_k: int = 10,
        ...         filters: dict | None = None,
        ...     ) -> list[dict]:
        ...         # Search vector database
        ...         return [{"id": "1", "content": "...", "score": 0.95}]
    """

    @abstractmethod
    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """Search for similar documents by embedding.

        Args:
            query_embedding: Query embedding vector.
            top_k: Maximum results to return.
            filters: Optional metadata filters.
            min_score: Minimum similarity score threshold.

        Returns:
            List of document dicts with id, content, score, and metadata.
        """
        ...

    @abstractmethod
    async def hybrid_search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 10,
        semantic_weight: float = 0.7,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Perform hybrid semantic + lexical search.

        Args:
            query: Original query text for lexical search.
            query_embedding: Query embedding for semantic search.
            top_k: Maximum results to return.
            semantic_weight: Weight for semantic vs lexical (0-1).
            filters: Optional metadata filters.

        Returns:
            List of document dicts with combined scores.
        """
        ...


@runtime_checkable
class StorageProviderProtocol(Protocol):
    """Protocol for document storage providers.

    Implementations must provide methods to store and retrieve
    documents and their metadata.

    Example:
        >>> class PostgresStorage:
        ...     async def store_document(
        ...         self,
        ...         doc_id: str,
        ...         content: str,
        ...         embedding: list[float],
        ...         metadata: dict,
        ...     ) -> None:
        ...         # Store in PostgreSQL
        ...         pass
    """

    @abstractmethod
    async def store_document(
        self,
        doc_id: str,
        content: str,
        embedding: list[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Store a document with its embedding.

        Args:
            doc_id: Unique document identifier.
            content: Document text content.
            embedding: Document embedding vector.
            metadata: Optional metadata dict.
        """
        ...

    @abstractmethod
    async def get_document(self, doc_id: str) -> dict[str, Any] | None:
        """Retrieve a document by ID.

        Args:
            doc_id: Document identifier.

        Returns:
            Document dict or None if not found.
        """
        ...

    @abstractmethod
    async def delete_document(self, doc_id: str) -> bool:
        """Delete a document by ID.

        Args:
            doc_id: Document identifier.

        Returns:
            True if deleted, False if not found.
        """
        ...

    @abstractmethod
    async def store_batch(
        self,
        documents: list[dict[str, Any]],
    ) -> int:
        """Store multiple documents in a batch.

        Args:
            documents: List of document dicts with id, content, embedding, metadata.

        Returns:
            Number of documents successfully stored.
        """
        ...


@runtime_checkable
class RerankingProviderProtocol(Protocol):
    """Protocol for reranking providers.

    Implementations must provide methods to rerank retrieved documents
    based on query relevance. Examples: Cohere Rerank, Jina Reranker.

    Example:
        >>> class CohereReranker:
        ...     async def rerank(
        ...         self,
        ...         query: str,
        ...         documents: list[dict],
        ...         top_k: int = 10,
        ...     ) -> list[dict]:
        ...         # Rerank via Cohere API
        ...         return reranked_docs
    """

    @abstractmethod
    async def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Rerank documents by relevance to query.

        Args:
            query: Query text.
            documents: Documents to rerank.
            top_k: Maximum documents to return after reranking.

        Returns:
            Reranked documents with updated scores.
        """
        ...


@runtime_checkable
class CacheProviderProtocol(Protocol):
    """Protocol for caching providers.

    Implementations must provide methods to cache and retrieve
    responses based on semantic similarity.

    Example:
        >>> class SemanticCache:
        ...     async def get(
        ...         self,
        ...         query_embedding: list[float],
        ...         threshold: float = 0.95,
        ...     ) -> dict | None:
        ...         # Check cache for similar query
        ...         return cached_response
    """

    @abstractmethod
    async def get(
        self,
        query_embedding: list[float],
        threshold: float = 0.95,
    ) -> dict[str, Any] | None:
        """Get cached response for semantically similar query.

        Args:
            query_embedding: Query embedding vector.
            threshold: Similarity threshold for cache hit.

        Returns:
            Cached response dict or None.
        """
        ...

    @abstractmethod
    async def set(
        self,
        query: str,
        query_embedding: list[float],
        response: dict[str, Any],
        ttl_seconds: int | None = None,
    ) -> None:
        """Cache a response for a query.

        Args:
            query: Original query text.
            query_embedding: Query embedding vector.
            response: Response to cache.
            ttl_seconds: Time-to-live in seconds.
        """
        ...

    @abstractmethod
    async def invalidate(self, pattern: str | None = None) -> int:
        """Invalidate cache entries.

        Args:
            pattern: Optional pattern to match keys.

        Returns:
            Number of entries invalidated.
        """
        ...
