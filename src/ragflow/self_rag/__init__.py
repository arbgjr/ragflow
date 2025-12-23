"""
Self-RAG module.

Implements Self-Reflective RAG with reflection tokens for improved
response quality and hallucination reduction.

Based on: Asai et al. (2023) "Self-RAG: Learning to Retrieve, Generate, and Critique"
"""

from ragflow.self_rag.models import (
    ClaimVerification,
    DocumentEvaluation,
    ISRELToken,
    ISSUPToken,
    ReflectionConfig,
    ReflectionTokens,
    RetrieveToken,
    SelfRAGResult,
    UtilityRating,
)
from ragflow.self_rag.service import SelfRAGService

__all__ = [
    # Tokens
    "RetrieveToken",
    "ISRELToken",
    "ISSUPToken",
    "UtilityRating",
    # Models
    "DocumentEvaluation",
    "ClaimVerification",
    "ReflectionTokens",
    "ReflectionConfig",
    "SelfRAGResult",
    # Service
    "SelfRAGService",
]
