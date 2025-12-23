"""
Chain-of-Verification (CoVe) models.

Defines data models for the verification process that reduces
hallucinations through self-verification questions.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class VerificationStatus(str, Enum):
    """Status of a verification check."""

    VERIFIED = "verified"
    PARTIALLY_VERIFIED = "partially_verified"
    UNVERIFIED = "unverified"
    CONTRADICTED = "contradicted"
    INCONCLUSIVE = "inconclusive"


class ClaimType(str, Enum):
    """Type of claim being verified."""

    FACTUAL = "factual"
    NUMERICAL = "numerical"
    TEMPORAL = "temporal"
    ATTRIBUTION = "attribution"
    CAUSAL = "causal"
    COMPARATIVE = "comparative"


@dataclass
class VerificationQuestion:
    """A question generated to verify a claim.

    Attributes:
        question: The verification question text.
        target_claim: The claim this question is meant to verify.
        claim_type: Type of the claim being verified.
        expected_answer: Expected answer if claim is true.
        priority: Priority of this verification (1=highest).
    """

    question: str
    target_claim: str
    claim_type: ClaimType = ClaimType.FACTUAL
    expected_answer: str | None = None
    priority: int = 1


@dataclass
class VerificationAnswer:
    """Answer to a verification question.

    Attributes:
        question: The verification question.
        answer: The answer found.
        source_id: Source of the answer.
        confidence: Confidence in this answer.
        supports_claim: Whether answer supports the original claim.
    """

    question: VerificationQuestion
    answer: str
    source_id: str | None = None
    confidence: float = 0.0
    supports_claim: bool | None = None


@dataclass
class ClaimVerificationResult:
    """Result of verifying a single claim.

    Attributes:
        claim: The original claim text.
        claim_type: Type of the claim.
        status: Verification status.
        questions: Verification questions asked.
        answers: Answers received.
        confidence: Overall confidence in verification.
        evidence: Supporting evidence found.
        corrections: Corrections if claim was wrong.
    """

    claim: str
    claim_type: ClaimType
    status: VerificationStatus
    questions: list[VerificationQuestion] = field(default_factory=list)
    answers: list[VerificationAnswer] = field(default_factory=list)
    confidence: float = 0.0
    evidence: list[str] = field(default_factory=list)
    corrections: list[str] = field(default_factory=list)

    @property
    def is_verified(self) -> bool:
        """Check if claim is fully verified."""
        return self.status == VerificationStatus.VERIFIED

    @property
    def needs_correction(self) -> bool:
        """Check if claim needs correction."""
        return self.status in [
            VerificationStatus.CONTRADICTED,
            VerificationStatus.UNVERIFIED,
        ]


@dataclass
class ResponseVerification:
    """Complete verification result for a response.

    Attributes:
        original_response: The original response text.
        claims: Individual claims extracted and verified.
        overall_status: Overall verification status.
        overall_confidence: Overall confidence score.
        verified_response: Corrected response if needed.
        verification_summary: Human-readable summary.
    """

    original_response: str
    claims: list[ClaimVerificationResult] = field(default_factory=list)
    overall_status: VerificationStatus = VerificationStatus.INCONCLUSIVE
    overall_confidence: float = 0.0
    verified_response: str | None = None
    verification_summary: str = ""

    @property
    def claim_count(self) -> int:
        """Get total number of claims."""
        return len(self.claims)

    @property
    def verified_count(self) -> int:
        """Get number of verified claims."""
        return sum(1 for c in self.claims if c.is_verified)

    @property
    def verification_rate(self) -> float:
        """Get percentage of verified claims."""
        if not self.claims:
            return 1.0
        return self.verified_count / self.claim_count

    @property
    def corrections_needed(self) -> list[ClaimVerificationResult]:
        """Get claims that need correction."""
        return [c for c in self.claims if c.needs_correction]


@dataclass
class CoVeConfig:
    """Configuration for Chain-of-Verification.

    Attributes:
        enabled: Whether CoVe is enabled.
        max_questions_per_claim: Max verification questions per claim.
        min_confidence_threshold: Min confidence to accept verification.
        regeneration_threshold: Threshold below which to regenerate.
        max_verification_rounds: Max rounds of verification.
        parallel_verification: Whether to verify claims in parallel.
        include_source_verification: Verify source attributions.
        timeout_per_question_ms: Timeout per verification question.
    """

    enabled: bool = True
    max_questions_per_claim: int = 3
    min_confidence_threshold: float = 0.7
    regeneration_threshold: float = 0.5
    max_verification_rounds: int = 2
    parallel_verification: bool = True
    include_source_verification: bool = True
    timeout_per_question_ms: int = 5000


@dataclass
class VerificationMetrics:
    """Metrics for verification performance.

    Attributes:
        total_responses: Total responses verified.
        total_claims: Total claims checked.
        verified_claims: Successfully verified claims.
        corrected_claims: Claims that were corrected.
        regenerated_responses: Responses that were regenerated.
        avg_questions_per_claim: Average questions per claim.
        avg_verification_time_ms: Average verification time.
    """

    total_responses: int = 0
    total_claims: int = 0
    verified_claims: int = 0
    corrected_claims: int = 0
    regenerated_responses: int = 0
    avg_questions_per_claim: float = 0.0
    avg_verification_time_ms: float = 0.0

    @property
    def verification_rate(self) -> float:
        """Get overall verification success rate."""
        if self.total_claims == 0:
            return 0.0
        return self.verified_claims / self.total_claims

    @property
    def correction_rate(self) -> float:
        """Get rate of claims that needed correction."""
        if self.total_claims == 0:
            return 0.0
        return self.corrected_claims / self.total_claims
