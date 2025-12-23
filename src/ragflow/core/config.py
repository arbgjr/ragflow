"""
RAGFlow configuration models.

Provides comprehensive configuration for all RAG components including
Self-RAG, IDK Tokens, Chain-of-Verification, and Agentic RAG.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ReasoningStrategy(str, Enum):
    """Strategy for agentic reasoning."""

    SINGLE_STEP = "single_step"
    MULTI_STEP = "multi_step"
    CHAIN_OF_THOUGHT = "chain_of_thought"
    SELF_REFLECTION = "self_reflection"
    ADVERSARIAL = "adversarial"


class ConflictResolutionStrategy(str, Enum):
    """Strategy for resolving conflicts between sources."""

    RECENCY = "recency"
    AUTHORITY = "authority"
    CONSENSUS = "consensus"
    LLM_JUDGE = "llm_judge"


@dataclass
class SelfRAGConfig:
    """Configuration for Self-RAG behavior.

    Attributes:
        enabled: Enable/disable Self-RAG processing.
        relevance_threshold: Minimum confidence for RELEVANT classification (0.0-1.0).
        utility_min_threshold: Minimum utility score to accept response (1-5).
        max_parallel_documents: Maximum documents to evaluate in parallel.
        regeneration_on_low_utility: Auto-regenerate if utility below threshold.
    """

    enabled: bool = True
    relevance_threshold: float = 0.5
    utility_min_threshold: int = 3
    max_parallel_documents: int = 10
    regeneration_on_low_utility: bool = True

    def __post_init__(self) -> None:
        """Validate configuration values."""
        if not 0.0 <= self.relevance_threshold <= 1.0:
            raise ValueError(
                f"relevance_threshold must be between 0.0 and 1.0, "
                f"got {self.relevance_threshold}"
            )
        if not 1 <= self.utility_min_threshold <= 5:
            raise ValueError(
                f"utility_min_threshold must be between 1 and 5, "
                f"got {self.utility_min_threshold}"
            )


@dataclass
class IDKConfig:
    """Configuration for IDK (I Don't Know) tokens behavior.

    Attributes:
        enabled: Enable/disable IDK system.
        default_threshold: Default confidence threshold (balanced: 0.75).
        conservative_threshold: High-risk query threshold (0.9).
        liberal_threshold: Low-risk query threshold (0.5).
        enable_partial_responses: Allow responses with uncertainty caveats.
        max_assessment_time_ms: Maximum time for confidence assessment.
        signal_weights: Weights for different confidence signals.
    """

    enabled: bool = True
    default_threshold: float = 0.75
    conservative_threshold: float = 0.9
    liberal_threshold: float = 0.5
    enable_partial_responses: bool = True
    max_assessment_time_ms: int = 100
    signal_weights: dict[str, float] = field(
        default_factory=lambda: {
            "kb_coverage": 0.3,
            "isrel_score": 0.25,
            "model_uncertainty": 0.25,
            "question_complexity": 0.2,
        }
    )

    def __post_init__(self) -> None:
        """Validate threshold values."""
        for name, value in [
            ("default_threshold", self.default_threshold),
            ("conservative_threshold", self.conservative_threshold),
            ("liberal_threshold", self.liberal_threshold),
        ]:
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0, got {value}")

        if self.liberal_threshold > self.default_threshold:
            raise ValueError("liberal_threshold must be <= default_threshold")
        if self.default_threshold > self.conservative_threshold:
            raise ValueError("default_threshold must be <= conservative_threshold")


@dataclass
class CoVeConfig:
    """Configuration for Chain-of-Verification behavior.

    Attributes:
        enabled: Enable/disable CoVe verification.
        max_questions: Maximum verification questions to generate.
        regeneration_threshold: Confidence threshold for regeneration (0-1).
        max_regeneration_attempts: Maximum regeneration attempts.
    """

    enabled: bool = True
    max_questions: int = 5
    regeneration_threshold: float = 0.7
    max_regeneration_attempts: int = 2

    def __post_init__(self) -> None:
        """Validate configuration values."""
        if not 0.0 <= self.regeneration_threshold <= 1.0:
            raise ValueError(
                f"regeneration_threshold must be between 0.0 and 1.0, "
                f"got {self.regeneration_threshold}"
            )
        if self.max_questions < 1:
            raise ValueError(f"max_questions must be >= 1, got {self.max_questions}")


@dataclass
class AgenticConfig:
    """Configuration for Agentic RAG behavior.

    Attributes:
        enabled: Enable/disable agentic reasoning.
        default_strategy: Default reasoning strategy.
        max_reasoning_steps: Maximum steps in multi-step reasoning.
        conflict_resolution: Strategy for resolving source conflicts.
        fill_knowledge_gaps: Whether to attempt filling detected gaps.
        max_gap_fill_attempts: Maximum attempts to fill each gap.
    """

    enabled: bool = True
    default_strategy: ReasoningStrategy = ReasoningStrategy.MULTI_STEP
    max_reasoning_steps: int = 5
    conflict_resolution: ConflictResolutionStrategy = ConflictResolutionStrategy.RECENCY
    fill_knowledge_gaps: bool = True
    max_gap_fill_attempts: int = 2


@dataclass
class SessionConfig:
    """Configuration for session management.

    Attributes:
        max_history_messages: Maximum messages to retain in history.
        context_window_tokens: Maximum tokens for context window.
        session_timeout_minutes: Session timeout in minutes.
        persist_sessions: Whether to persist sessions to storage.
    """

    max_history_messages: int = 50
    context_window_tokens: int = 4000
    session_timeout_minutes: int = 60
    persist_sessions: bool = True


@dataclass
class RAGConfig:
    """Main configuration for RAGFlow service.

    Combines all component configurations into a single configuration object.

    Attributes:
        self_rag: Self-RAG configuration.
        idk: IDK tokens configuration.
        cove: Chain-of-Verification configuration.
        agentic: Agentic RAG configuration.
        session: Session management configuration.
        max_sources: Maximum sources to retrieve per query.
        min_relevance_score: Minimum relevance score for sources.
        reranking_enabled: Enable reranking of retrieved sources.
        semantic_cache_enabled: Enable semantic caching of responses.
        metadata: Additional metadata for custom extensions.

    Example:
        >>> config = RAGConfig(
        ...     self_rag=SelfRAGConfig(enabled=True),
        ...     idk=IDKConfig(default_threshold=0.8),
        ... )
    """

    self_rag: SelfRAGConfig = field(default_factory=SelfRAGConfig)
    idk: IDKConfig = field(default_factory=IDKConfig)
    cove: CoVeConfig = field(default_factory=CoVeConfig)
    agentic: AgenticConfig = field(default_factory=AgenticConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    max_sources: int = 10
    min_relevance_score: float = 0.5
    reranking_enabled: bool = True
    semantic_cache_enabled: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    # Convenience properties for backward compatibility
    @property
    def self_rag_enabled(self) -> bool:
        """Check if Self-RAG is enabled."""
        return self.self_rag.enabled

    @property
    def idk_enabled(self) -> bool:
        """Check if IDK tokens are enabled."""
        return self.idk.enabled

    @property
    def cove_enabled(self) -> bool:
        """Check if CoVe is enabled."""
        return self.cove.enabled

    @property
    def agentic_enabled(self) -> bool:
        """Check if Agentic RAG is enabled."""
        return self.agentic.enabled
