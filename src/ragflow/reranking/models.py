"""
Reranking models.

Defines data models for document reranking.
"""

from dataclasses import dataclass, field
from enum import Enum


class RerankerType(str, Enum):
    """Type of reranker."""

    CROSS_ENCODER = "cross_encoder"  # Hugging Face cross-encoder
    COLBERT = "colbert"  # ColBERT reranker
    LLM = "llm"  # LLM-based reranking
    RECIPROCAL_RANK = "reciprocal_rank"  # Reciprocal rank fusion
    ENSEMBLE = "ensemble"  # Ensemble of rerankers
    COHERE = "cohere"  # Cohere rerank API


@dataclass
class RerankResult:
    """Result of reranking a single document.

    Attributes:
        document_id: ID of the document.
        original_rank: Original ranking position.
        new_rank: New ranking after rerank.
        relevance_score: Reranker relevance score.
        content: Document content.
    """

    document_id: str
    original_rank: int
    new_rank: int
    relevance_score: float
    content: str = ""


@dataclass
class RerankedResults:
    """Collection of reranked results.

    Attributes:
        query: Original query.
        results: List of reranked results.
        reranker_type: Type of reranker used.
        processing_time_ms: Processing time in milliseconds.
    """

    query: str
    results: list[RerankResult]
    reranker_type: RerankerType = RerankerType.CROSS_ENCODER
    processing_time_ms: float = 0.0

    @property
    def top_k(self) -> list[RerankResult]:
        """Get results sorted by new rank."""
        return sorted(self.results, key=lambda r: r.new_rank)


@dataclass
class RerankingConfig:
    """Configuration for reranking.

    Attributes:
        reranker_type: Type of reranker to use.
        model_name: Model name for cross-encoder/ColBERT.
        top_k: Number of results to return after reranking.
        batch_size: Batch size for processing.
        score_threshold: Minimum score threshold.
        use_cache: Whether to cache reranking results.
        cache_ttl_seconds: Cache TTL in seconds.
    """

    reranker_type: RerankerType = RerankerType.CROSS_ENCODER
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 5
    batch_size: int = 32
    score_threshold: float = 0.0
    use_cache: bool = True
    cache_ttl_seconds: int = 3600


@dataclass
class LLMRerankConfig:
    """Configuration for LLM-based reranking.

    Attributes:
        prompt_template: Template for reranking prompt.
        max_docs_per_call: Max docs to rank per LLM call.
        temperature: LLM temperature.
    """

    prompt_template: str = """Rank these documents by relevance to the query.

Query: {query}

Documents:
{documents}

Return document IDs in order of relevance (most relevant first):"""
    max_docs_per_call: int = 10
    temperature: float = 0.0


@dataclass
class EnsembleConfig:
    """Configuration for ensemble reranking.

    Attributes:
        rerankers: List of reranker types to ensemble.
        weights: Weights for each reranker.
        aggregation: How to aggregate scores.
    """

    rerankers: list[RerankerType] = field(
        default_factory=lambda: [RerankerType.CROSS_ENCODER, RerankerType.LLM]
    )
    weights: list[float] = field(default_factory=lambda: [0.6, 0.4])
    aggregation: str = "weighted_sum"
