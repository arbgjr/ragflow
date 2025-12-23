"""
Self-RAG models.

Defines reflection tokens and evaluation models for the Self-RAG system.
Based on Asai et al. (2023) "Self-RAG: Learning to Retrieve, Generate, and Critique".
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RetrieveToken(str, Enum):
    """Token indicating whether retrieval is needed.

    - YES: The query requires retrieval to answer properly.
    - NO: The query can be answered from model knowledge.
    - CONTINUE: Continue generating without retrieval.
    """

    YES = "yes"
    NO = "no"
    CONTINUE = "continue"


class ISRELToken(str, Enum):
    """ISREL (Is Relevant) token for document relevance.

    Evaluates whether a retrieved document is relevant to the query.
    """

    RELEVANT = "relevant"
    IRRELEVANT = "irrelevant"


class ISSUPToken(str, Enum):
    """ISSUP (Is Supported) token for claim verification.

    Evaluates whether a claim in the response is supported by sources.
    """

    FULLY_SUPPORTED = "fully_supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    NO_SUPPORT = "no_support"


class UtilityRating(int, Enum):
    """Utility rating for response quality (1-5 scale).

    Based on the original Self-RAG paper's utility assessment:
    - 5: Excellent - fully addresses the query with high quality
    - 4: Good - addresses most aspects with minor gaps
    - 3: Adequate - addresses core query but has limitations
    - 2: Poor - partially relevant but significant issues
    - 1: Irrelevant - does not address the query
    """

    EXCELLENT = 5
    GOOD = 4
    ADEQUATE = 3
    POOR = 2
    IRRELEVANT = 1


@dataclass
class DocumentEvaluation:
    """Evaluation result for a single document.

    Attributes:
        doc_id: Unique document identifier.
        isrel_token: Relevance classification.
        isrel_confidence: Confidence in relevance (0-1).
        content_summary: Brief summary of relevant content.
        key_claims: Claims from this document that may be used.
    """

    doc_id: str
    isrel_token: ISRELToken
    isrel_confidence: float
    content_summary: str = ""
    key_claims: list[str] = field(default_factory=list)

    @property
    def is_relevant(self) -> bool:
        """Check if document is classified as relevant."""
        return self.isrel_token == ISRELToken.RELEVANT


@dataclass
class ClaimVerification:
    """Verification result for a claim in the response.

    Attributes:
        claim: The claim text being verified.
        issup_token: Support level classification.
        issup_confidence: Confidence in support assessment (0-1).
        supporting_docs: Document IDs that support this claim.
        evidence_quotes: Relevant quotes from supporting docs.
    """

    claim: str
    issup_token: ISSUPToken
    issup_confidence: float
    supporting_docs: list[str] = field(default_factory=list)
    evidence_quotes: list[str] = field(default_factory=list)

    @property
    def is_supported(self) -> bool:
        """Check if claim has full or partial support."""
        return self.issup_token in (
            ISSUPToken.FULLY_SUPPORTED,
            ISSUPToken.PARTIALLY_SUPPORTED,
        )

    @property
    def support_level(self) -> float:
        """Get numeric support level (0-1)."""
        mapping = {
            ISSUPToken.FULLY_SUPPORTED: 1.0,
            ISSUPToken.PARTIALLY_SUPPORTED: 0.5,
            ISSUPToken.NO_SUPPORT: 0.0,
        }
        return mapping[self.issup_token]


@dataclass
class ReflectionTokens:
    """Complete set of reflection tokens for a response.

    Aggregates all Self-RAG tokens for a single response generation.

    Attributes:
        retrieve_token: Whether retrieval was needed.
        document_evals: Evaluations for each retrieved document.
        claim_verifications: Verifications for each claim in response.
        utility_rating: Overall utility rating (1-5).
        utility_explanation: Explanation for utility rating.
    """

    retrieve_token: RetrieveToken
    document_evals: list[DocumentEvaluation] = field(default_factory=list)
    claim_verifications: list[ClaimVerification] = field(default_factory=list)
    utility_rating: UtilityRating = UtilityRating.ADEQUATE
    utility_explanation: str = ""

    @property
    def relevant_docs(self) -> list[DocumentEvaluation]:
        """Get only relevant documents."""
        return [d for d in self.document_evals if d.is_relevant]

    @property
    def supported_claims(self) -> list[ClaimVerification]:
        """Get only supported claims."""
        return [c for c in self.claim_verifications if c.is_supported]

    @property
    def unsupported_claims(self) -> list[ClaimVerification]:
        """Get unsupported claims (potential hallucinations)."""
        return [c for c in self.claim_verifications if not c.is_supported]

    @property
    def overall_support_score(self) -> float:
        """Calculate overall support score for the response."""
        if not self.claim_verifications:
            return 1.0  # No claims to verify

        total = sum(c.support_level for c in self.claim_verifications)
        return total / len(self.claim_verifications)

    @property
    def should_regenerate(self) -> bool:
        """Check if response should be regenerated based on quality."""
        return (
            self.utility_rating.value < 3
            or self.overall_support_score < 0.5
            or len(self.unsupported_claims) > len(self.supported_claims)
        )


@dataclass
class ReflectionConfig:
    """Configuration for reflection token generation.

    Attributes:
        relevance_threshold: Minimum confidence for RELEVANT (0-1).
        support_threshold: Minimum confidence for SUPPORTED (0-1).
        utility_threshold: Minimum utility rating (1-5).
        max_parallel_docs: Maximum documents to evaluate in parallel.
        max_claims_to_verify: Maximum claims to verify per response.
        include_explanations: Whether to generate explanations.
    """

    relevance_threshold: float = 0.5
    support_threshold: float = 0.5
    utility_threshold: int = 3
    max_parallel_docs: int = 10
    max_claims_to_verify: int = 10
    include_explanations: bool = True

    def __post_init__(self) -> None:
        """Validate configuration values."""
        if not 0.0 <= self.relevance_threshold <= 1.0:
            raise ValueError(
                f"relevance_threshold must be between 0.0 and 1.0, "
                f"got {self.relevance_threshold}"
            )
        if not 0.0 <= self.support_threshold <= 1.0:
            raise ValueError(
                f"support_threshold must be between 0.0 and 1.0, "
                f"got {self.support_threshold}"
            )
        if not 1 <= self.utility_threshold <= 5:
            raise ValueError(
                f"utility_threshold must be between 1 and 5, "
                f"got {self.utility_threshold}"
            )


@dataclass
class SelfRAGResult:
    """Complete result of Self-RAG processing.

    Attributes:
        response: The generated response text.
        tokens: Reflection tokens for the response.
        regenerated: Whether the response was regenerated.
        regeneration_count: Number of regeneration attempts.
        final_utility: Final utility score after all processing.
        metadata: Additional processing metadata.
    """

    response: str
    tokens: ReflectionTokens
    regenerated: bool = False
    regeneration_count: int = 0
    final_utility: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_high_quality(self) -> bool:
        """Check if response meets quality thresholds."""
        return (
            self.tokens.utility_rating.value >= 3
            and self.tokens.overall_support_score >= 0.7
        )
