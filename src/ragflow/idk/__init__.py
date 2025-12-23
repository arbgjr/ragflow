"""
IDK (I Don't Know) module.

Implements anti-hallucination through confidence-gated answering.
When the system is uncertain, it abstains rather than hallucinating.

Research origins:
- Kadavath et al. (2022) "Language Models Know What They Don't Know"
- Lin et al. (2022) "Teaching Models to Express Uncertainty"
"""

from ragflow.idk.models import (
    CalibrationMetrics,
    CalibrationTarget,
    ConfidenceConfig,
    ConfidenceLevel,
    IDKResponse,
    IDKSuggestion,
    PartialResponse,
    UncertaintyAssessment,
    UncertaintyFactor,
    UncertaintyType,
)
from ragflow.idk.service import IDKService

__all__ = [
    # Enums
    "ConfidenceLevel",
    "UncertaintyType",
    "CalibrationTarget",
    # Models
    "UncertaintyFactor",
    "UncertaintyAssessment",
    "ConfidenceConfig",
    "CalibrationMetrics",
    "IDKSuggestion",
    "IDKResponse",
    "PartialResponse",
    # Service
    "IDKService",
]
