"""
IDK (I Don't Know) models.

Defines confidence levels, uncertainty types, and response models
for the IDK anti-hallucination system.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ConfidenceLevel(str, Enum):
    """Confidence level for responses.

    Maps to thresholds for response generation decisions.
    """

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    VERY_LOW = "very_low"

    @property
    def threshold(self) -> float:
        """Get numeric threshold for this confidence level."""
        mapping = {
            ConfidenceLevel.HIGH: 0.9,
            ConfidenceLevel.MEDIUM: 0.75,
            ConfidenceLevel.LOW: 0.5,
            ConfidenceLevel.VERY_LOW: 0.25,
        }
        return mapping[self]


class UncertaintyType(str, Enum):
    """Type of uncertainty detected.

    Different uncertainty types require different response strategies.
    """

    COMPLETE = "complete"  # Cannot answer at all
    PARTIAL = "partial"  # Can answer some aspects
    TEMPORAL = "temporal"  # Knowledge may be outdated
    GOT_PRUNED = "got_pruned"  # Information was pruned from context
    CONFLICTING = "conflicting"  # Sources conflict
    OUT_OF_SCOPE = "out_of_scope"  # Outside knowledge domain


class CalibrationTarget(str, Enum):
    """Target calibration level based on query risk.

    Different query types require different confidence thresholds.
    """

    CONSERVATIVE = "conservative"  # High-risk queries (medical, legal)
    BALANCED = "balanced"  # Normal queries
    LIBERAL = "liberal"  # Low-risk queries (casual chat)

    @property
    def threshold(self) -> float:
        """Get confidence threshold for this calibration."""
        mapping = {
            CalibrationTarget.CONSERVATIVE: 0.9,
            CalibrationTarget.BALANCED: 0.75,
            CalibrationTarget.LIBERAL: 0.5,
        }
        return mapping[self]


@dataclass
class UncertaintyFactor:
    """A factor contributing to uncertainty.

    Attributes:
        name: Name of the factor (e.g., "kb_coverage").
        weight: Weight of this factor in overall assessment.
        score: Score for this factor (0-1, higher = more certain).
        explanation: Explanation of how this factor was assessed.
    """

    name: str
    weight: float
    score: float
    explanation: str = ""

    @property
    def weighted_score(self) -> float:
        """Get weighted contribution to overall confidence."""
        return self.weight * self.score


@dataclass
class UncertaintyAssessment:
    """Complete uncertainty assessment for a query/response.

    Attributes:
        overall_confidence: Overall confidence score (0-1).
        confidence_level: Categorical confidence level.
        uncertainty_type: Primary type of uncertainty if present.
        factors: Individual uncertainty factors.
        should_abstain: Whether to abstain from answering.
        can_partial_answer: Whether a partial answer is possible.
        explanation: Human-readable explanation.
    """

    overall_confidence: float
    confidence_level: ConfidenceLevel
    uncertainty_type: UncertaintyType | None = None
    factors: list[UncertaintyFactor] = field(default_factory=list)
    should_abstain: bool = False
    can_partial_answer: bool = False
    explanation: str = ""

    @classmethod
    def from_factors(
        cls,
        factors: list[UncertaintyFactor],
        threshold: float = 0.75,
    ) -> "UncertaintyAssessment":
        """Create assessment from a list of factors.

        Args:
            factors: List of uncertainty factors.
            threshold: Confidence threshold for abstention decision.

        Returns:
            UncertaintyAssessment with calculated overall confidence.
        """
        if not factors:
            return cls(
                overall_confidence=0.0,
                confidence_level=ConfidenceLevel.VERY_LOW,
                should_abstain=True,
            )

        total_weight = sum(f.weight for f in factors)
        weighted_sum = sum(f.weighted_score for f in factors)
        overall = weighted_sum / total_weight if total_weight > 0 else 0.0

        if overall >= 0.9:
            level = ConfidenceLevel.HIGH
        elif overall >= 0.75:
            level = ConfidenceLevel.MEDIUM
        elif overall >= 0.5:
            level = ConfidenceLevel.LOW
        else:
            level = ConfidenceLevel.VERY_LOW

        return cls(
            overall_confidence=overall,
            confidence_level=level,
            factors=factors,
            should_abstain=overall < threshold,
            can_partial_answer=0.3 <= overall < threshold,
        )


@dataclass
class ConfidenceConfig:
    """Configuration for confidence assessment.

    Attributes:
        default_threshold: Default confidence threshold.
        conservative_threshold: Threshold for high-risk queries.
        liberal_threshold: Threshold for low-risk queries.
        enable_partial_responses: Allow partial responses.
        max_assessment_time_ms: Maximum time for assessment.
        signal_weights: Weights for different signals.
    """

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


@dataclass
class CalibrationMetrics:
    """Metrics for confidence calibration.

    Tracks the accuracy of confidence assessments over time.

    Attributes:
        total_queries: Total queries processed.
        correct_predictions: Correct confidence predictions.
        overconfident_errors: Times model was overconfident.
        underconfident_errors: Times model was underconfident.
        abstention_rate: Rate of abstentions.
        ece: Expected Calibration Error.
    """

    total_queries: int = 0
    correct_predictions: int = 0
    overconfident_errors: int = 0
    underconfident_errors: int = 0
    abstention_rate: float = 0.0
    ece: float = 0.0

    @property
    def accuracy(self) -> float:
        """Calculate prediction accuracy."""
        if self.total_queries == 0:
            return 0.0
        return self.correct_predictions / self.total_queries

    @property
    def is_well_calibrated(self) -> bool:
        """Check if model is well calibrated (ECE < 0.1)."""
        return self.ece < 0.1


@dataclass
class IDKSuggestion:
    """Suggestion for an IDK (abstention) response.

    Attributes:
        suggestion_type: Type of suggestion.
        message: Suggested message to user.
        alternatives: Alternative actions or resources.
        confidence_in_suggestion: Confidence in this suggestion.
    """

    suggestion_type: str
    message: str
    alternatives: list[str] = field(default_factory=list)
    confidence_in_suggestion: float = 0.0


@dataclass
class IDKResponse:
    """Response when system decides to abstain (I Don't Know).

    Attributes:
        abstained: Whether the system abstained.
        reason: Reason for abstention.
        uncertainty_type: Type of uncertainty.
        confidence_score: Confidence in abstention decision.
        suggestion: Suggested response to user.
        partial_answer: Partial answer if available.
        metadata: Additional metadata.
    """

    abstained: bool
    reason: str
    uncertainty_type: UncertaintyType
    confidence_score: float
    suggestion: IDKSuggestion | None = None
    partial_answer: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PartialResponse:
    """A partial response with explicit uncertainty.

    Used when the system can answer some but not all aspects.

    Attributes:
        content: The partial response content.
        answered_aspects: What was successfully answered.
        unanswered_aspects: What could not be answered.
        confidence_per_aspect: Confidence for each aspect.
        caveats: Explicit caveats and limitations.
    """

    content: str
    answered_aspects: list[str] = field(default_factory=list)
    unanswered_aspects: list[str] = field(default_factory=list)
    confidence_per_aspect: dict[str, float] = field(default_factory=dict)
    caveats: list[str] = field(default_factory=list)

    @property
    def overall_coverage(self) -> float:
        """Calculate what fraction of query was answered."""
        total = len(self.answered_aspects) + len(self.unanswered_aspects)
        if total == 0:
            return 1.0
        return len(self.answered_aspects) / total
