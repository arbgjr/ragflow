"""
IDK service implementation.

Provides the main service class for IDK (I Don't Know) processing
with confidence assessment and calibrated abstention.
"""

import logging
from typing import Any

from ragflow.core.protocols import LLMProviderProtocol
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

logger = logging.getLogger(__name__)


class IDKService:
    """Service for IDK (I Don't Know) processing.

    Implements confidence-gated answering to reduce hallucinations.
    When confidence is below threshold, the system abstains or provides
    a partial response with explicit uncertainty.

    Example:
        >>> service = IDKService(llm_provider=my_llm)
        >>> assessment = await service.assess_confidence(
        ...     query="What is the GDP of Mars?",
        ...     context=retrieved_docs,
        ... )
        >>> if assessment.should_abstain:
        ...     response = await service.generate_idk_response(assessment)
    """

    def __init__(
        self,
        llm_provider: LLMProviderProtocol,
        config: ConfidenceConfig | None = None,
    ):
        """Initialize IDK service.

        Args:
            llm_provider: LLM provider for confidence assessment.
            config: Configuration for IDK behavior.
        """
        self.llm = llm_provider
        self.config = config or ConfidenceConfig()
        self._metrics = CalibrationMetrics()

    async def assess_confidence(
        self,
        query: str,
        context: list[dict[str, Any]] | None = None,
        generated_response: str | None = None,
        calibration: CalibrationTarget = CalibrationTarget.BALANCED,
    ) -> UncertaintyAssessment:
        """Assess confidence for a query/response.

        Args:
            query: The user query.
            context: Retrieved context documents.
            generated_response: Optional pre-generated response.
            calibration: Calibration target based on query risk.

        Returns:
            UncertaintyAssessment with confidence scores.
        """
        factors = []

        # Factor 1: Knowledge base coverage
        kb_score = await self._assess_kb_coverage(query, context or [])
        factors.append(
            UncertaintyFactor(
                name="kb_coverage",
                weight=self.config.signal_weights.get("kb_coverage", 0.3),
                score=kb_score,
                explanation=f"KB coverage score: {kb_score:.2f}",
            )
        )

        # Factor 2: Document relevance (ISREL proxy)
        if context:
            isrel_score = await self._assess_relevance(query, context)
            factors.append(
                UncertaintyFactor(
                    name="isrel_score",
                    weight=self.config.signal_weights.get("isrel_score", 0.25),
                    score=isrel_score,
                    explanation=f"Document relevance: {isrel_score:.2f}",
                )
            )

        # Factor 3: Model uncertainty (self-consistency)
        if generated_response:
            model_score = await self._assess_model_uncertainty(
                query, generated_response
            )
            factors.append(
                UncertaintyFactor(
                    name="model_uncertainty",
                    weight=self.config.signal_weights.get("model_uncertainty", 0.25),
                    score=model_score,
                    explanation=f"Model certainty: {model_score:.2f}",
                )
            )

        # Factor 4: Question complexity
        complexity_score = await self._assess_complexity(query)
        factors.append(
            UncertaintyFactor(
                name="question_complexity",
                weight=self.config.signal_weights.get("question_complexity", 0.2),
                score=complexity_score,
                explanation=f"Question answerability: {complexity_score:.2f}",
            )
        )

        # Create assessment with appropriate threshold
        threshold = calibration.threshold
        assessment = UncertaintyAssessment.from_factors(factors, threshold)

        # Determine uncertainty type
        if assessment.should_abstain:
            assessment.uncertainty_type = await self._determine_uncertainty_type(
                query, context, factors
            )

        # Generate explanation
        assessment.explanation = self._generate_explanation(assessment, factors)

        return assessment

    async def generate_idk_response(
        self,
        assessment: UncertaintyAssessment,
        query: str,
    ) -> IDKResponse:
        """Generate an IDK response for abstention.

        Args:
            assessment: The uncertainty assessment.
            query: Original user query.

        Returns:
            IDKResponse with appropriate messaging.
        """
        uncertainty_type = assessment.uncertainty_type or UncertaintyType.COMPLETE

        # Generate appropriate message based on uncertainty type
        message, alternatives = self._get_idk_message(uncertainty_type, query)

        suggestion = IDKSuggestion(
            suggestion_type=uncertainty_type.value,
            message=message,
            alternatives=alternatives,
            confidence_in_suggestion=0.9,
        )

        # Try to generate partial answer if applicable
        partial_answer = None
        if assessment.can_partial_answer and self.config.enable_partial_responses:
            partial = await self._generate_partial_response(query, assessment)
            if partial:
                partial_answer = partial.content

        return IDKResponse(
            abstained=True,
            reason=assessment.explanation,
            uncertainty_type=uncertainty_type,
            confidence_score=1.0 - assessment.overall_confidence,
            suggestion=suggestion,
            partial_answer=partial_answer,
        )

    async def should_abstain(
        self,
        query: str,
        context: list[dict[str, Any]] | None = None,
        calibration: CalibrationTarget = CalibrationTarget.BALANCED,
    ) -> tuple[bool, UncertaintyAssessment]:
        """Quick check if system should abstain from answering.

        Args:
            query: The user query.
            context: Retrieved context documents.
            calibration: Calibration target.

        Returns:
            Tuple of (should_abstain, assessment).
        """
        assessment = await self.assess_confidence(query, context, None, calibration)
        return assessment.should_abstain, assessment

    async def _assess_kb_coverage(
        self,
        query: str,
        context: list[dict[str, Any]],
    ) -> float:
        """Assess how well the knowledge base covers the query."""
        if not context:
            return 0.0

        # Check if we have relevant documents
        total_score = sum(doc.get("score", 0.5) for doc in context[:5])
        avg_score = total_score / min(len(context), 5)

        # Penalize for few documents
        doc_count_factor = min(len(context) / 3.0, 1.0)

        return avg_score * doc_count_factor

    async def _assess_relevance(
        self,
        query: str,
        context: list[dict[str, Any]],
    ) -> float:
        """Assess overall relevance of retrieved documents."""
        if not context:
            return 0.0

        # Use retrieval scores as proxy
        scores = [doc.get("score", 0.5) for doc in context[:5]]
        return sum(scores) / len(scores) if scores else 0.0

    async def _assess_model_uncertainty(
        self,
        query: str,
        response: str,
    ) -> float:
        """Assess model's uncertainty about its response."""
        prompt = f"""Rate your confidence in this response on a scale of 0-1.

Query: {query}

Response:
{response}

Consider:
- Is this factually accurate?
- Could this be outdated?
- Are there aspects you're uncertain about?

Respond with just a number between 0.0 and 1.0:"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.1, max_tokens=10)
            text = result.get("content", "0.5")

            # Parse confidence
            import re

            match = re.search(r"(\d*\.?\d+)", text)
            if match:
                return min(1.0, max(0.0, float(match.group(1))))
            return 0.5
        except Exception as e:
            logger.warning(f"Error assessing model uncertainty: {e}")
            return 0.5

    async def _assess_complexity(self, query: str) -> float:
        """Assess query complexity (higher = easier to answer)."""
        prompt = f"""Rate how answerable this question is on a scale of 0-1.

Question: {query}

Consider:
- Is this a factual question with a clear answer?
- Is this subjective or opinion-based?
- Does this require real-time or personal information?
- Is this about hypothetical/fictional scenarios?

0.0 = Unanswerable (e.g., future predictions, personal opinions)
1.0 = Easily answerable (clear factual question)

Respond with just a number:"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.1, max_tokens=10)
            text = result.get("content", "0.5")

            import re

            match = re.search(r"(\d*\.?\d+)", text)
            if match:
                return min(1.0, max(0.0, float(match.group(1))))
            return 0.5
        except Exception as e:
            logger.warning(f"Error assessing complexity: {e}")
            return 0.5

    async def _determine_uncertainty_type(
        self,
        query: str,
        context: list[dict[str, Any]] | None,
        factors: list[UncertaintyFactor],
    ) -> UncertaintyType:
        """Determine the primary type of uncertainty."""
        # Check KB coverage
        kb_factor = next((f for f in factors if f.name == "kb_coverage"), None)
        if kb_factor and kb_factor.score < 0.3:
            if not context:
                return UncertaintyType.OUT_OF_SCOPE
            return UncertaintyType.COMPLETE

        # Check relevance
        isrel_factor = next((f for f in factors if f.name == "isrel_score"), None)
        if isrel_factor and isrel_factor.score < 0.3:
            return UncertaintyType.COMPLETE

        # Check complexity
        complexity_factor = next(
            (f for f in factors if f.name == "question_complexity"), None
        )
        if complexity_factor and complexity_factor.score < 0.3:
            return UncertaintyType.OUT_OF_SCOPE

        # Check for temporal uncertainty (heuristic)
        temporal_keywords = [
            "current",
            "now",
            "today",
            "latest",
            "recent",
            "2024",
            "2025",
        ]
        if any(kw in query.lower() for kw in temporal_keywords):
            return UncertaintyType.TEMPORAL

        # Default to partial if we have some confidence
        overall = sum(f.weighted_score for f in factors) / sum(
            f.weight for f in factors
        )
        if overall >= 0.3:
            return UncertaintyType.PARTIAL

        return UncertaintyType.COMPLETE

    def _generate_explanation(
        self,
        assessment: UncertaintyAssessment,
        factors: list[UncertaintyFactor],
    ) -> str:
        """Generate human-readable explanation for assessment."""
        lines = [f"Overall confidence: {assessment.overall_confidence:.1%}"]

        for factor in factors:
            lines.append(f"- {factor.name}: {factor.score:.1%} ({factor.explanation})")

        if assessment.should_abstain:
            lines.append(
                f"\nRecommendation: Abstain "
                f"(below {assessment.confidence_level.threshold:.0%} threshold)"
            )

        return "\n".join(lines)

    def _get_idk_message(
        self,
        uncertainty_type: UncertaintyType,
        query: str,
    ) -> tuple[str, list[str]]:
        """Get appropriate IDK message and alternatives."""
        messages = {
            UncertaintyType.COMPLETE: (
                "I don't have enough information to answer this question accurately.",
                [
                    "Try rephrasing the question",
                    "Check specialized sources",
                    "Consult domain experts",
                ],
            ),
            UncertaintyType.PARTIAL: (
                "I can only partially answer this question with confidence.",
                [
                    "Ask about specific aspects",
                    "Provide more context",
                ],
            ),
            UncertaintyType.TEMPORAL: (
                "This question may require more recent information than I have access to.",
                [
                    "Check current news sources",
                    "Verify with official sources",
                ],
            ),
            UncertaintyType.GOT_PRUNED: (
                "Some relevant information may have been omitted from my context.",
                [
                    "Rephrase for more specific context",
                    "Break into smaller questions",
                ],
            ),
            UncertaintyType.CONFLICTING: (
                "I found conflicting information about this topic.",
                [
                    "Check multiple sources",
                    "Look for authoritative sources",
                ],
            ),
            UncertaintyType.OUT_OF_SCOPE: (
                "This question appears to be outside my knowledge domain.",
                [
                    "Consult specialized resources",
                    "Try a different service",
                ],
            ),
        }

        return messages.get(
            uncertainty_type,
            (
                "I'm not confident enough to answer this question.",
                ["Try rephrasing", "Provide more context"],
            ),
        )

    async def _generate_partial_response(
        self,
        query: str,
        assessment: UncertaintyAssessment,
    ) -> PartialResponse | None:
        """Generate a partial response with explicit caveats."""
        prompt = f"""The user asked: {query}

I have limited confidence ({assessment.overall_confidence:.0%}) in answering fully.

Generate a partial response that:
1. Answers what you can with confidence
2. Explicitly states what you cannot answer
3. Includes appropriate caveats

Format:
ANSWERABLE: [aspects you can address]
UNANSWERABLE: [aspects you cannot address]
RESPONSE: [your partial response with caveats]"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.3, max_tokens=500)
            text = result.get("content", "")

            # Parse response
            answered = []
            unanswered = []
            content = text

            if "ANSWERABLE:" in text:
                answered = (
                    text.split("ANSWERABLE:")[1]
                    .split("UNANSWERABLE:")[0]
                    .strip()
                    .split(",")
                )
            if "UNANSWERABLE:" in text:
                unanswered = (
                    text.split("UNANSWERABLE:")[1]
                    .split("RESPONSE:")[0]
                    .strip()
                    .split(",")
                )
            if "RESPONSE:" in text:
                content = text.split("RESPONSE:")[1].strip()

            return PartialResponse(
                content=content,
                answered_aspects=[a.strip() for a in answered if a.strip()],
                unanswered_aspects=[u.strip() for u in unanswered if u.strip()],
                caveats=[
                    "This is a partial response with limited confidence.",
                    "Some aspects could not be addressed due to insufficient information.",
                ],
            )
        except Exception as e:
            logger.warning(f"Error generating partial response: {e}")
            return None

    @property
    def metrics(self) -> CalibrationMetrics:
        """Get current calibration metrics."""
        return self._metrics

    def update_metrics(
        self,
        predicted_confidence: float,
        was_correct: bool,
        abstained: bool = False,
    ) -> None:
        """Update calibration metrics with a new data point.

        Args:
            predicted_confidence: Confidence score predicted.
            was_correct: Whether the answer was correct.
            abstained: Whether the system abstained.
        """
        self._metrics.total_queries += 1

        if abstained:
            # Track abstention rate
            abstentions = int(
                self._metrics.abstention_rate
                * (self._metrics.total_queries - 1)
            )
            self._metrics.abstention_rate = (
                abstentions + 1
            ) / self._metrics.total_queries
            return

        # Track correctness
        if was_correct:
            self._metrics.correct_predictions += 1
        elif predicted_confidence > 0.7:
            self._metrics.overconfident_errors += 1
        elif predicted_confidence < 0.3 and was_correct:
            self._metrics.underconfident_errors += 1

        # Update ECE (simplified)
        # Full ECE calculation would require binning predictions
