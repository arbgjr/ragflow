"""
RAGFlow core module.

Provides the main RAG service, configuration, and protocol definitions.
"""

from ragflow.core.config import RAGConfig, SessionConfig
from ragflow.core.protocols import (
    EmbeddingProviderProtocol,
    LLMProviderProtocol,
    SearchProviderProtocol,
    StorageProviderProtocol,
)
from ragflow.core.service import RAGService

__all__ = [
    "RAGConfig",
    "SessionConfig",
    "RAGService",
    "EmbeddingProviderProtocol",
    "LLMProviderProtocol",
    "SearchProviderProtocol",
    "StorageProviderProtocol",
]
