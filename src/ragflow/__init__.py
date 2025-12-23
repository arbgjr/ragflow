"""
RAGFlow: Advanced Retrieval-Augmented Generation Framework

A comprehensive RAG framework implementing state-of-the-art anti-hallucination
techniques including Self-RAG, IDK Tokens, Chain-of-Verification, and Agentic RAG.

Research origins:
- Self-RAG: Asai et al. (2023) "Self-RAG: Learning to Retrieve, Generate, and Critique"
- IDK Tokens: Kadavath et al. (2022), Lin et al. (2022)
- Chain-of-Verification: Dhuliawala et al. (2023)

Example:
    >>> from ragflow import RAGConfig, RAGService
    >>> config = RAGConfig(self_rag_enabled=True, idk_enabled=True)
    >>> service = RAGService(config=config)
    >>> response = await service.query("What is RAG?", session_id="user-123")
"""

from ragflow.core.config import RAGConfig, SessionConfig
from ragflow.core.protocols import (
    CacheProviderProtocol,
    EmbeddingProviderProtocol,
    LLMProviderProtocol,
    RerankingProviderProtocol,
    SearchProviderProtocol,
    StorageProviderProtocol,
)
from ragflow.core.service import RAGService
from ragflow.models.common import (
    ConfidenceLevel,
    RAGResponse,
    ResponseStatus,
    RetrievedChunk,
    SourceAttribution,
)

__version__ = "1.0.0"
__author__ = "Armando Barbosa Gomes Jr"

__all__ = [
    # Version
    "__version__",
    # Core
    "RAGConfig",
    "SessionConfig",
    "RAGService",
    # Models
    "RAGResponse",
    "RetrievedChunk",
    "SourceAttribution",
    "ResponseStatus",
    "ConfidenceLevel",
    # Protocols
    "CacheProviderProtocol",
    "EmbeddingProviderProtocol",
    "LLMProviderProtocol",
    "RerankingProviderProtocol",
    "SearchProviderProtocol",
    "StorageProviderProtocol",
]
