"""
Chain-of-Verification (CoVe) module.

Implements self-verification to reduce hallucinations by generating
verification questions and checking claims against evidence.

Research origins:
- Dhuliawala et al. (2023) "Chain-of-Verification Reduces Hallucination"
"""

from ragflow.verification.models import (
    ClaimType,
    ClaimVerificationResult,
    CoVeConfig,
    ResponseVerification,
    VerificationAnswer,
    VerificationMetrics,
    VerificationQuestion,
    VerificationStatus,
)
from ragflow.verification.service import ChainOfVerificationService

__all__ = [
    # Enums
    "VerificationStatus",
    "ClaimType",
    # Models
    "VerificationQuestion",
    "VerificationAnswer",
    "ClaimVerificationResult",
    "ResponseVerification",
    "CoVeConfig",
    "VerificationMetrics",
    # Service
    "ChainOfVerificationService",
]
