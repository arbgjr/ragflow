"""
Reranking service implementation.

Implements various reranking strategies for improved retrieval.
"""

import logging
import re
import time
from typing import Any

from ragflow.core.protocols import LLMProviderProtocol
from ragflow.reranking.models import (
    EnsembleConfig,
    LLMRerankConfig,
    RerankingConfig,
    RerankedResults,
    RerankerType,
    RerankResult,
)

logger = logging.getLogger(__name__)


class RerankingService:
    """Service for reranking retrieval results.

    Implements multiple reranking strategies:
    - CROSS_ENCODER: Use cross-encoder model for pair-wise scoring
    - LLM: Use LLM to rank documents
    - RECIPROCAL_RANK: Reciprocal rank fusion
    - ENSEMBLE: Combine multiple rerankers

    Example:
        >>> service = RerankingService(config, llm_provider)
        >>> reranked = await service.rerank(query, documents)
        >>> for result in reranked.top_k:
        ...     print(f"{result.new_rank}: {result.content[:50]}")
    """

    def __init__(
        self,
        config: RerankingConfig | None = None,
        llm_provider: LLMProviderProtocol | None = None,
        llm_config: LLMRerankConfig | None = None,
        ensemble_config: EnsembleConfig | None = None,
    ):
        """Initialize reranking service.

        Args:
            config: Main reranking configuration.
            llm_provider: LLM provider for LLM-based reranking.
            llm_config: Configuration for LLM reranking.
            ensemble_config: Configuration for ensemble reranking.
        """
        self.config = config or RerankingConfig()
        self.llm = llm_provider
        self.llm_config = llm_config or LLMRerankConfig()
        self.ensemble_config = ensemble_config or EnsembleConfig()
        self._cache: dict[str, RerankedResults] = {}
        self._cross_encoder = None

    async def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> RerankedResults:
        """Rerank documents for a query.

        Args:
            query: Query string.
            documents: List of documents to rerank.
            top_k: Number of results to return (uses config if not specified).

        Returns:
            RerankedResults with reranked documents.
        """
        top_k = top_k or self.config.top_k
        start_time = time.time()

        # Check cache
        cache_key = self._cache_key(query, documents)
        if self.config.use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        # Rerank based on type
        if self.config.reranker_type == RerankerType.CROSS_ENCODER:
            results = await self._cross_encoder_rerank(query, documents)
        elif self.config.reranker_type == RerankerType.LLM:
            results = await self._llm_rerank(query, documents)
        elif self.config.reranker_type == RerankerType.RECIPROCAL_RANK:
            results = self._reciprocal_rank_fusion(query, documents)
        elif self.config.reranker_type == RerankerType.ENSEMBLE:
            results = await self._ensemble_rerank(query, documents)
        else:
            # Default to score-based sorting
            results = self._score_based_rerank(documents)

        # Filter by threshold
        results = [r for r in results if r.relevance_score >= self.config.score_threshold]

        # Sort and limit
        results.sort(key=lambda r: r.relevance_score, reverse=True)
        results = results[:top_k]

        # Update ranks
        for i, result in enumerate(results):
            result.new_rank = i + 1

        elapsed = (time.time() - start_time) * 1000
        reranked = RerankedResults(
            query=query,
            results=results,
            reranker_type=self.config.reranker_type,
            processing_time_ms=elapsed,
        )

        # Cache results
        if self.config.use_cache:
            self._cache[cache_key] = reranked

        return reranked

    async def _cross_encoder_rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
    ) -> list[RerankResult]:
        """Rerank using cross-encoder model."""
        # Try to load cross-encoder if not loaded
        if self._cross_encoder is None:
            try:
                from sentence_transformers import CrossEncoder
                self._cross_encoder = CrossEncoder(self.config.model_name)
            except ImportError:
                logger.warning("sentence-transformers not available, falling back to LLM")
                if self.llm:
                    return await self._llm_rerank(query, documents)
                return self._score_based_rerank(documents)

        results = []
        pairs = [(query, self._get_content(doc)) for doc in documents]

        # Score in batches
        try:
            scores = self._cross_encoder.predict(
                pairs,
                batch_size=self.config.batch_size,
                show_progress_bar=False,
            )

            for i, (doc, score) in enumerate(zip(documents, scores)):
                results.append(
                    RerankResult(
                        document_id=self._get_id(doc),
                        original_rank=i + 1,
                        new_rank=0,  # Will be set after sorting
                        relevance_score=float(score),
                        content=self._get_content(doc),
                    )
                )
        except Exception as e:
            logger.error(f"Cross-encoder error: {e}")
            return self._score_based_rerank(documents)

        return results

    async def _llm_rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
    ) -> list[RerankResult]:
        """Rerank using LLM."""
        if not self.llm:
            logger.warning("LLM provider not available for reranking")
            return self._score_based_rerank(documents)

        results = []

        # Process in batches
        for batch_start in range(0, len(documents), self.llm_config.max_docs_per_call):
            batch = documents[batch_start:batch_start + self.llm_config.max_docs_per_call]
            batch_results = await self._llm_rank_batch(query, batch, batch_start)
            results.extend(batch_results)

        return results

    async def _llm_rank_batch(
        self,
        query: str,
        documents: list[dict[str, Any]],
        offset: int,
    ) -> list[RerankResult]:
        """Rank a batch of documents using LLM."""
        # Format documents for prompt
        doc_text = "\n".join(
            f"[{i + 1}] {self._get_content(doc)[:500]}"
            for i, doc in enumerate(documents)
        )

        prompt = self.llm_config.prompt_template.format(
            query=query,
            documents=doc_text,
        )

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(
                messages,
                temperature=self.llm_config.temperature,
                max_tokens=100,
            )
            ranking_text = result.get("content", "")
            ranking = self._parse_llm_ranking(ranking_text, len(documents))

            results = []
            for doc_idx, (doc, score) in enumerate(zip(documents, ranking)):
                results.append(
                    RerankResult(
                        document_id=self._get_id(doc),
                        original_rank=offset + doc_idx + 1,
                        new_rank=0,
                        relevance_score=score,
                        content=self._get_content(doc),
                    )
                )
            return results
        except Exception as e:
            logger.error(f"LLM reranking error: {e}")
            return [
                RerankResult(
                    document_id=self._get_id(doc),
                    original_rank=offset + i + 1,
                    new_rank=0,
                    relevance_score=1.0 / (i + 1),
                    content=self._get_content(doc),
                )
                for i, doc in enumerate(documents)
            ]

    def _parse_llm_ranking(
        self,
        text: str,
        num_docs: int,
    ) -> list[float]:
        """Parse LLM ranking output to scores."""
        # Try to extract document IDs/numbers from response
        numbers = re.findall(r"\b(\d+)\b", text)
        ranked_indices = []

        for num in numbers:
            idx = int(num) - 1  # Convert to 0-based
            if 0 <= idx < num_docs and idx not in ranked_indices:
                ranked_indices.append(idx)

        # Fill in missing indices
        for i in range(num_docs):
            if i not in ranked_indices:
                ranked_indices.append(i)

        # Convert ranks to scores (higher rank = higher score)
        scores = [0.0] * num_docs
        for rank, idx in enumerate(ranked_indices):
            scores[idx] = 1.0 / (rank + 1)

        return scores

    def _reciprocal_rank_fusion(
        self,
        query: str,
        documents: list[dict[str, Any]],
    ) -> list[RerankResult]:
        """Reciprocal rank fusion for multiple rankings."""
        k = 60  # RRF constant

        # Use original ranking with different sort keys
        rankings = []

        # Ranking by original score
        sorted_by_score = sorted(
            enumerate(documents),
            key=lambda x: self._get_score(x[1]),
            reverse=True,
        )
        rankings.append(sorted_by_score)

        # Ranking by content length (longer might be more comprehensive)
        sorted_by_length = sorted(
            enumerate(documents),
            key=lambda x: len(self._get_content(x[1])),
            reverse=True,
        )
        rankings.append(sorted_by_length)

        # Compute RRF scores
        rrf_scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, (idx, _) in enumerate(ranking):
                if idx not in rrf_scores:
                    rrf_scores[idx] = 0.0
                rrf_scores[idx] += 1.0 / (k + rank + 1)

        results = []
        for idx, doc in enumerate(documents):
            results.append(
                RerankResult(
                    document_id=self._get_id(doc),
                    original_rank=idx + 1,
                    new_rank=0,
                    relevance_score=rrf_scores.get(idx, 0.0),
                    content=self._get_content(doc),
                )
            )

        return results

    async def _ensemble_rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
    ) -> list[RerankResult]:
        """Ensemble multiple rerankers."""
        all_results: list[list[RerankResult]] = []
        weights = self.ensemble_config.weights

        for reranker_type in self.ensemble_config.rerankers:
            # Temporarily change reranker type
            original_type = self.config.reranker_type
            self.config.reranker_type = reranker_type

            try:
                if reranker_type == RerankerType.CROSS_ENCODER:
                    results = await self._cross_encoder_rerank(query, documents)
                elif reranker_type == RerankerType.LLM:
                    results = await self._llm_rerank(query, documents)
                elif reranker_type == RerankerType.RECIPROCAL_RANK:
                    results = self._reciprocal_rank_fusion(query, documents)
                else:
                    results = self._score_based_rerank(documents)
                all_results.append(results)
            except Exception as e:
                logger.warning(f"Ensemble reranker {reranker_type} failed: {e}")
            finally:
                self.config.reranker_type = original_type

        # Aggregate scores
        if not all_results:
            return self._score_based_rerank(documents)

        # Normalize weights
        effective_weights = weights[:len(all_results)]
        total_weight = sum(effective_weights)
        effective_weights = [w / total_weight for w in effective_weights]

        # Combine scores
        combined_scores: dict[str, float] = {}
        doc_map: dict[str, RerankResult] = {}

        for weight, results in zip(effective_weights, all_results):
            for result in results:
                if result.document_id not in combined_scores:
                    combined_scores[result.document_id] = 0.0
                    doc_map[result.document_id] = result
                combined_scores[result.document_id] += weight * result.relevance_score

        final_results = []
        for doc_id, score in combined_scores.items():
            result = doc_map[doc_id]
            final_results.append(
                RerankResult(
                    document_id=doc_id,
                    original_rank=result.original_rank,
                    new_rank=0,
                    relevance_score=score,
                    content=result.content,
                )
            )

        return final_results

    def _score_based_rerank(
        self,
        documents: list[dict[str, Any]],
    ) -> list[RerankResult]:
        """Simple score-based reranking (fallback)."""
        results = []
        for i, doc in enumerate(documents):
            score = self._get_score(doc)
            results.append(
                RerankResult(
                    document_id=self._get_id(doc),
                    original_rank=i + 1,
                    new_rank=0,
                    relevance_score=score,
                    content=self._get_content(doc),
                )
            )
        return results

    def _get_content(self, doc: dict[str, Any]) -> str:
        """Extract content from document."""
        return doc.get("content", doc.get("text", doc.get("body", "")))

    def _get_id(self, doc: dict[str, Any]) -> str:
        """Extract ID from document."""
        return str(doc.get("id", doc.get("_id", doc.get("chunk_id", ""))))

    def _get_score(self, doc: dict[str, Any]) -> float:
        """Extract score from document."""
        return float(doc.get("score", doc.get("similarity", doc.get("relevance", 0.5))))

    def _cache_key(
        self,
        query: str,
        documents: list[dict[str, Any]],
    ) -> str:
        """Generate cache key."""
        doc_ids = "_".join(self._get_id(d) for d in documents[:10])
        return f"{query[:100]}_{doc_ids}"

    def clear_cache(self) -> None:
        """Clear reranking cache."""
        self._cache.clear()
