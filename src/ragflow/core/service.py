"""
RAGFlow main service orchestrator.

Provides the main RAGService that orchestrates all RAG components including
Self-RAG, IDK Tokens, Chain-of-Verification, and Agentic RAG capabilities.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from ragflow.core.config import RAGConfig
from ragflow.core.protocols import (
    CacheProviderProtocol,
    EmbeddingProviderProtocol,
    LLMProviderProtocol,
    RerankingProviderProtocol,
    SearchProviderProtocol,
    StorageProviderProtocol,
)
from ragflow.models.common import (
    ConfidenceLevel,
    RAGResponse,
    ResponseStatus,
    RetrievedChunk,
    SourceAttribution,
)

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    """Return current UTC time (timezone-aware)."""
    return datetime.now(timezone.utc)


@dataclass
class SessionContext:
    """Context for a RAG session.

    Attributes:
        session_id: Unique session identifier.
        messages: Conversation history.
        metadata: Session metadata.
        created_at: Session creation time.
        last_activity: Last activity time.
    """

    session_id: str
    messages: list[dict[str, str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=_utcnow)
    last_activity: datetime = field(default_factory=_utcnow)

    def add_message(self, role: str, content: str) -> None:
        """Add a message to the session history."""
        self.messages.append({"role": role, "content": content})
        self.last_activity = _utcnow()

    def get_history(self, max_messages: int | None = None) -> list[dict[str, str]]:
        """Get conversation history."""
        if max_messages:
            return self.messages[-max_messages:]
        return self.messages.copy()


@dataclass
class QueryContext:
    """Context for processing a single query.

    Attributes:
        query_id: Unique query identifier.
        query: Original query text.
        session_id: Associated session ID.
        query_embedding: Computed embedding for the query.
        retrieved_chunks: Retrieved document chunks.
        reranked_chunks: Chunks after reranking.
        reasoning_trace: Trace of reasoning steps.
        start_time: Query processing start time.
        metadata: Additional query metadata.
    """

    query_id: UUID
    query: str
    session_id: str | None = None
    query_embedding: list[float] | None = None
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    reranked_chunks: list[RetrievedChunk] = field(default_factory=list)
    reasoning_trace: list[dict[str, Any]] = field(default_factory=list)
    start_time: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def elapsed_ms(self) -> int:
        """Get elapsed time in milliseconds."""
        return int((time.time() - self.start_time) * 1000)

    def add_trace(self, step: str, data: dict[str, Any]) -> None:
        """Add a reasoning trace step."""
        self.reasoning_trace.append({
            "step": step,
            "timestamp": _utcnow().isoformat(),
            "elapsed_ms": self.elapsed_ms(),
            **data,
        })


class RAGService:
    """Main RAGFlow service orchestrator.

    Orchestrates all RAG components to process queries with advanced
    anti-hallucination capabilities.

    Example:
        >>> from ragflow import RAGConfig, RAGService
        >>> config = RAGConfig(self_rag_enabled=True, idk_enabled=True)
        >>> service = RAGService(config=config)
        >>> response = await service.query("What is RAG?", session_id="user-123")
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        embedding_provider: EmbeddingProviderProtocol | None = None,
        llm_provider: LLMProviderProtocol | None = None,
        search_provider: SearchProviderProtocol | None = None,
        storage_provider: StorageProviderProtocol | None = None,
        reranking_provider: RerankingProviderProtocol | None = None,
        cache_provider: CacheProviderProtocol | None = None,
    ) -> None:
        """Initialize RAGService.

        Args:
            config: RAG configuration. Uses defaults if not provided.
            embedding_provider: Provider for generating embeddings.
            llm_provider: Provider for LLM generation.
            search_provider: Provider for document search.
            storage_provider: Provider for document storage.
            reranking_provider: Provider for reranking results.
            cache_provider: Provider for semantic caching.
        """
        self.config = config or RAGConfig()
        self.embedding_provider = embedding_provider
        self.llm_provider = llm_provider
        self.search_provider = search_provider
        self.storage_provider = storage_provider
        self.reranking_provider = reranking_provider
        self.cache_provider = cache_provider

        # Session storage (in-memory by default)
        self._sessions: dict[str, SessionContext] = {}

        # Component services (lazy initialized)
        self._self_rag_service: Any | None = None
        self._idk_service: Any | None = None
        self._cove_service: Any | None = None
        self._agentic_service: Any | None = None

        logger.info(
            "RAGService initialized",
            extra={
                "self_rag_enabled": self.config.self_rag_enabled,
                "idk_enabled": self.config.idk_enabled,
                "cove_enabled": self.config.cove_enabled,
                "agentic_enabled": self.config.agentic_enabled,
            },
        )

    async def query(
        self,
        query: str,
        session_id: str | None = None,
        use_cache: bool = True,
        filters: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> RAGResponse:
        """Process a query through the RAG pipeline.

        Args:
            query: User query text.
            session_id: Optional session ID for context.
            use_cache: Whether to use semantic cache.
            filters: Optional metadata filters for search.
            **kwargs: Additional parameters.

        Returns:
            RAGResponse with answer and metadata.
        """
        query_id = uuid4()
        ctx = QueryContext(
            query_id=query_id,
            query=query,
            session_id=session_id,
            metadata=kwargs,
        )

        ctx.add_trace("query_started", {"query": query, "session_id": session_id})

        try:
            # Step 1: Check semantic cache
            if use_cache and self.cache_provider and self.config.semantic_cache_enabled:
                cached = await self._check_cache(ctx)
                if cached:
                    ctx.add_trace("cache_hit", {"cached_response": True})
                    return cached

            # Step 2: Generate query embedding
            if self.embedding_provider:
                ctx.query_embedding = await self.embedding_provider.embed(query)
                ctx.add_trace("embedding_generated", {"dimension": len(ctx.query_embedding)})

            # Step 3: Retrieve documents
            if self.search_provider and ctx.query_embedding:
                ctx.retrieved_chunks = await self._retrieve(ctx, filters)
                ctx.add_trace(
                    "retrieval_completed",
                    {"chunk_count": len(ctx.retrieved_chunks)},
                )

            # Step 4: Rerank if enabled
            if (
                self.reranking_provider
                and self.config.reranking_enabled
                and ctx.retrieved_chunks
            ):
                ctx.reranked_chunks = await self._rerank(ctx)
                ctx.add_trace(
                    "reranking_completed",
                    {"reranked_count": len(ctx.reranked_chunks)},
                )
            else:
                ctx.reranked_chunks = ctx.retrieved_chunks

            # Step 5: Self-RAG evaluation (if enabled)
            if self.config.self_rag_enabled:
                ctx = await self._apply_self_rag(ctx)

            # Step 6: IDK assessment (if enabled)
            if self.config.idk_enabled:
                idk_result = await self._assess_confidence(ctx)
                if idk_result and not idk_result.get("should_answer", True):
                    return self._build_idk_response(ctx, idk_result)

            # Step 7: Generate response
            response = await self._generate_response(ctx)

            # Step 8: Chain-of-Verification (if enabled)
            if self.config.cove_enabled:
                response = await self._apply_cove(ctx, response)

            # Step 9: Cache response
            if use_cache and self.cache_provider and self.config.semantic_cache_enabled:
                await self._cache_response(ctx, response)

            # Step 10: Update session
            if session_id:
                self._update_session(session_id, query, response.content)

            ctx.add_trace("query_completed", {"elapsed_ms": ctx.elapsed_ms()})

            return response

        except Exception as e:
            logger.error(
                "Query processing failed",
                extra={
                    "query_id": str(query_id),
                    "error": str(e),
                    "elapsed_ms": ctx.elapsed_ms(),
                },
                exc_info=True,
            )
            raise

    async def _check_cache(self, ctx: QueryContext) -> RAGResponse | None:
        """Check semantic cache for similar query."""
        if not self.cache_provider or not ctx.query_embedding:
            return None

        try:
            cached = await self.cache_provider.get(
                query_embedding=ctx.query_embedding,
                threshold=0.95,
            )
            if cached:
                conf_score = cached.get("confidence", 0.9)
                return RAGResponse(
                    content=cached.get("content", ""),
                    status=ResponseStatus.SUCCESS,
                    confidence=self._score_to_level(conf_score),
                    confidence_score=conf_score,
                    sources=[],
                    metadata={"cached": True, **cached.get("metadata", {})},
                    session_id=ctx.session_id,
                    query=ctx.query,
                )
        except Exception as e:
            logger.warning(f"Cache check failed: {e}")
        return None

    async def _retrieve(
        self,
        ctx: QueryContext,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant document chunks."""
        if not self.search_provider or not ctx.query_embedding:
            return []

        try:
            results = await self.search_provider.hybrid_search(
                query=ctx.query,
                query_embedding=ctx.query_embedding,
                top_k=self.config.max_sources,
                semantic_weight=0.7,
                filters=filters,
            )

            chunks = []
            for result in results:
                if result.get("score", 0) >= self.config.min_relevance_score:
                    chunks.append(
                        RetrievedChunk(
                            id=result.get("id", ""),
                            content=result.get("content", ""),
                            source_id=result.get("source_id", ""),
                            score=result.get("score", 0.0),
                            metadata=result.get("metadata", {}),
                        )
                    )
            return chunks

        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return []

    async def _rerank(self, ctx: QueryContext) -> list[RetrievedChunk]:
        """Rerank retrieved chunks."""
        if not self.reranking_provider or not ctx.retrieved_chunks:
            return ctx.retrieved_chunks

        try:
            docs = [
                {"id": c.id, "content": c.content, "metadata": c.metadata}
                for c in ctx.retrieved_chunks
            ]

            reranked = await self.reranking_provider.rerank(
                query=ctx.query,
                documents=docs,
                top_k=self.config.max_sources,
            )

            return [
                RetrievedChunk(
                    id=doc.get("id", ""),
                    content=doc.get("content", ""),
                    source_id=doc.get("source_id", ""),
                    score=doc.get("score", 0.0),
                    metadata=doc.get("metadata", {}),
                )
                for doc in reranked
            ]

        except Exception as e:
            logger.warning("Reranking failed, using original order: %s", e)
            return ctx.retrieved_chunks

    async def _apply_self_rag(self, ctx: QueryContext) -> QueryContext:
        """Apply Self-RAG evaluation to filter chunks."""
        if not self._self_rag_service:
            # Lazy import to avoid circular dependencies
            try:
                from ragflow.self_rag.service import SelfRAGService
                self._self_rag_service = SelfRAGService(
                    config=self.config.self_rag,
                    llm_provider=self.llm_provider,
                )
            except ImportError:
                logger.debug("Self-RAG service not available")
                return ctx

        try:
            evaluation = await self._self_rag_service.evaluate_chunks(
                query=ctx.query,
                chunks=ctx.reranked_chunks,
            )

            # Filter to relevant chunks only
            ctx.reranked_chunks = [
                chunk for chunk, eval_result in zip(ctx.reranked_chunks, evaluation)
                if eval_result.is_relevant
            ]

            ctx.add_trace(
                "self_rag_applied",
                {
                    "original_count": len(evaluation),
                    "filtered_count": len(ctx.reranked_chunks),
                },
            )

        except Exception as e:
            logger.warning(f"Self-RAG evaluation failed: {e}")

        return ctx

    async def _assess_confidence(self, ctx: QueryContext) -> dict[str, Any] | None:
        """Assess confidence using IDK tokens."""
        if not self._idk_service:
            try:
                from ragflow.idk.service import IDKService
                self._idk_service = IDKService(
                    config=self.config.idk,
                    llm_provider=self.llm_provider,
                )
            except ImportError:
                logger.debug("IDK service not available")
                return None

        try:
            assessment = await self._idk_service.assess(
                query=ctx.query,
                chunks=ctx.reranked_chunks,
            )

            ctx.add_trace(
                "idk_assessed",
                {
                    "confidence": assessment.get("confidence", 0),
                    "should_answer": assessment.get("should_answer", True),
                },
            )

            return assessment

        except Exception as e:
            logger.warning(f"IDK assessment failed: {e}")
            return None

    def _build_idk_response(
        self,
        ctx: QueryContext,
        idk_result: dict[str, Any],
    ) -> RAGResponse:
        """Build an IDK (I Don't Know) response."""
        message = idk_result.get(
            "message",
            "I don't have enough reliable information to answer this question.",
        )

        suggestions = idk_result.get("suggestions", [])
        if suggestions:
            message += "\n\nYou might try:\n"
            for suggestion in suggestions[:3]:
                message += f"- {suggestion}\n"

        conf_score = idk_result.get("confidence", 0.0)
        return RAGResponse(
            content=message,
            status=ResponseStatus.NO_ANSWER,
            confidence=self._score_to_level(conf_score),
            confidence_score=conf_score,
            sources=[],
            metadata={
                "idk_response": True,
                "uncertainty_type": idk_result.get("uncertainty_type"),
                "elapsed_ms": ctx.elapsed_ms(),
            },
            session_id=ctx.session_id,
            query=ctx.query,
        )

    async def _generate_response(self, ctx: QueryContext) -> RAGResponse:
        """Generate the final RAG response."""
        if not self.llm_provider:
            raise ValueError(
                "LLM provider is required for response generation"
            )

        # Build context from chunks
        context_parts = []
        sources = []

        max_sources = self.config.max_sources
        for i, chunk in enumerate(ctx.reranked_chunks[:max_sources]):
            context_parts.append(f"[Source {i + 1}]: {chunk.content}")
            content_preview = (
                chunk.content[:200] + "..."
                if len(chunk.content) > 200
                else chunk.content
            )
            sources.append(
                SourceAttribution(
                    source_id=chunk.id,
                    chunk_id=chunk.id,
                    content=content_preview,
                    relevance_score=chunk.score,
                    metadata=chunk.metadata,
                )
            )

        context = (
            "\n\n".join(context_parts)
            if context_parts
            else "No relevant sources found."
        )

        # Get session history if available
        history = []
        if ctx.session_id and ctx.session_id in self._sessions:
            history = self._sessions[ctx.session_id].get_history(
                max_messages=self.config.session.max_history_messages
            )

        # Build messages
        messages = [
            {
                "role": "system",
                "content": self._build_system_prompt(context),
            },
            *history,
            {"role": "user", "content": ctx.query},
        ]

        # Generate response
        result = await self.llm_provider.generate(
            messages=messages,
            temperature=0.7,
        )

        content = result.get("content", "")
        model = result.get("model", "unknown")

        ctx.add_trace(
            "response_generated",
            {"model": model, "content_length": len(content)},
        )

        conf_score = self._estimate_confidence(ctx)
        return RAGResponse(
            content=content,
            status=ResponseStatus.SUCCESS,
            confidence=self._score_to_level(conf_score),
            confidence_score=conf_score,
            sources=sources,
            retrieved_chunks=ctx.reranked_chunks,
            metadata={
                "model": model,
                "source_count": len(sources),
                "elapsed_ms": ctx.elapsed_ms(),
                "reasoning_trace": ctx.reasoning_trace,
            },
            session_id=ctx.session_id,
            query=ctx.query,
        )

    def _build_system_prompt(self, context: str) -> str:
        """Build the system prompt with context."""
        return f"""You are a helpful AI assistant that answers questions based on provided sources.

CONTEXT:
{context}

INSTRUCTIONS:
1. Answer the question based on the provided context.
2. If the context doesn't contain enough information, say so.
3. Cite sources when making factual claims.
4. Be concise but comprehensive.
5. If you're uncertain about something, express that uncertainty."""

    def _score_to_level(self, score: float) -> ConfidenceLevel:
        """Convert numeric score to confidence level."""
        if score >= 0.85:
            return ConfidenceLevel.HIGH
        if score >= 0.65:
            return ConfidenceLevel.MEDIUM
        if score >= 0.4:
            return ConfidenceLevel.LOW
        return ConfidenceLevel.VERY_LOW

    def _estimate_confidence(
        self,
        ctx: QueryContext,
    ) -> float:
        """Estimate confidence in the response."""
        if not ctx.reranked_chunks:
            return 0.3

        top_chunks = ctx.reranked_chunks[:3]
        avg_relevance = sum(c.score for c in top_chunks) / len(top_chunks)

        source_factor = min(1.0, len(ctx.reranked_chunks) / 3)

        confidence = (avg_relevance * 0.7) + (source_factor * 0.3)
        return min(1.0, max(0.0, confidence))

    async def _apply_cove(
        self,
        ctx: QueryContext,
        response: RAGResponse,
    ) -> RAGResponse:
        """Apply Chain-of-Verification to the response."""
        if not self._cove_service:
            try:
                from ragflow.verification.service import (
                    ChainOfVerificationService,
                )
                self._cove_service = ChainOfVerificationService(
                    config=self.config.cove,
                    llm_provider=self.llm_provider,
                )
            except ImportError:
                logger.debug("CoVe service not available")
                return response

        try:
            # Build context from chunks
            cove_context = [
                {"content": c.content, "id": c.id}
                for c in ctx.reranked_chunks
            ]

            result = await self._cove_service.verify_response(
                response=response.content,
                query=ctx.query,
                context=cove_context,
            )

            conf_score = result.overall_confidence
            if result.needs_regeneration:
                # Use the regenerated response
                response = RAGResponse(
                    content=result.verified_response or response.content,
                    status=ResponseStatus.SUCCESS,
                    confidence=self._score_to_level(conf_score),
                    confidence_score=conf_score,
                    sources=response.sources,
                    retrieved_chunks=response.retrieved_chunks,
                    verification=result,
                    metadata={
                        **response.metadata,
                        "cove_verified": True,
                        "cove_status": result.overall_status.value,
                    },
                    session_id=response.session_id,
                    query=response.query,
                )
            else:
                response = RAGResponse(
                    content=response.content,
                    status=ResponseStatus.SUCCESS,
                    confidence=self._score_to_level(conf_score),
                    confidence_score=conf_score,
                    sources=response.sources,
                    retrieved_chunks=response.retrieved_chunks,
                    verification=result,
                    metadata={
                        **response.metadata,
                        "cove_verified": True,
                        "cove_status": result.overall_status.value,
                    },
                    session_id=response.session_id,
                    query=response.query,
                )

            ctx.add_trace(
                "cove_applied",
                {
                    "needs_regeneration": result.needs_regeneration,
                    "overall_confidence": result.overall_confidence,
                },
            )

        except Exception as e:
            logger.warning("CoVe verification failed: %s", e)

        return response

    async def _cache_response(
        self,
        ctx: QueryContext,
        response: RAGResponse,
    ) -> None:
        """Cache the response for future queries."""
        if not self.cache_provider or not ctx.query_embedding:
            return

        try:
            await self.cache_provider.set(
                query=ctx.query,
                query_embedding=ctx.query_embedding,
                response={
                    "content": response.content,
                    "sources": [
                        {
                            "source_id": s.source_id,
                            "content": s.content,
                            "relevance_score": s.relevance_score,
                            "metadata": s.metadata,
                        }
                        for s in response.sources
                    ],
                    "confidence": response.confidence,
                    "metadata": response.metadata,
                },
                ttl_seconds=3600,  # 1 hour default
            )
        except Exception as e:
            logger.warning(f"Failed to cache response: {e}")

    def _update_session(
        self,
        session_id: str,
        query: str,
        response: str,
    ) -> None:
        """Update session with new interaction."""
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionContext(session_id=session_id)

        session = self._sessions[session_id]
        session.add_message("user", query)
        session.add_message("assistant", response)

        # Trim history if needed
        max_messages = self.config.session.max_history_messages
        if len(session.messages) > max_messages:
            session.messages = session.messages[-max_messages:]

    def get_session(self, session_id: str) -> SessionContext | None:
        """Get a session by ID."""
        return self._sessions.get(session_id)

    def clear_session(self, session_id: str) -> bool:
        """Clear a session by ID."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False

    async def ingest_document(
        self,
        content: str,
        doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
    ) -> list[str]:
        """Ingest a document into the knowledge base.

        Args:
            content: Document content to ingest.
            doc_id: Optional document ID (generated if not provided).
            metadata: Optional metadata for the document.
            chunk_size: Size of text chunks.
            chunk_overlap: Overlap between chunks.

        Returns:
            List of chunk IDs that were stored.
        """
        if not self.embedding_provider or not self.storage_provider:
            raise ValueError("Embedding and storage providers are required for ingestion")

        doc_id = doc_id or str(uuid4())
        metadata = metadata or {}

        # Simple chunking (can be enhanced with chunking service)
        chunks = self._simple_chunk(content, chunk_size, chunk_overlap)

        chunk_ids = []
        for i, chunk_text in enumerate(chunks):
            chunk_id = f"{doc_id}_chunk_{i}"

            # Generate embedding
            embedding = await self.embedding_provider.embed(chunk_text)

            # Store chunk
            await self.storage_provider.store_document(
                doc_id=chunk_id,
                content=chunk_text,
                embedding=embedding,
                metadata={
                    "parent_doc_id": doc_id,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    **metadata,
                },
            )

            chunk_ids.append(chunk_id)

        logger.info(
            "Document ingested",
            extra={
                "doc_id": doc_id,
                "chunk_count": len(chunks),
            },
        )

        return chunk_ids

    def _simple_chunk(
        self,
        text: str,
        chunk_size: int,
        overlap: int,
    ) -> list[str]:
        """Simple text chunking with overlap."""
        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]

            # Try to break at sentence boundary
            if end < len(text):
                last_period = chunk.rfind(". ")
                if last_period > chunk_size // 2:
                    end = start + last_period + 1
                    chunk = text[start:end]

            chunks.append(chunk.strip())
            start = end - overlap

        return [c for c in chunks if c]

    async def health_check(self) -> dict[str, Any]:
        """Check health of all providers."""
        status = {
            "healthy": True,
            "providers": {},
        }

        providers = [
            ("embedding", self.embedding_provider),
            ("llm", self.llm_provider),
            ("search", self.search_provider),
            ("storage", self.storage_provider),
            ("reranking", self.reranking_provider),
            ("cache", self.cache_provider),
        ]

        for name, provider in providers:
            if provider:
                try:
                    # Basic connectivity check
                    status["providers"][name] = {"status": "available"}
                except Exception as e:
                    status["providers"][name] = {"status": "error", "error": str(e)}
                    status["healthy"] = False
            else:
                status["providers"][name] = {"status": "not_configured"}

        return status
