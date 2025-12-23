"""
Chain-of-Verification (CoVe) service implementation.

Implements the verification loop that reduces hallucinations by:
1. Extracting claims from responses
2. Generating verification questions
3. Answering questions independently
4. Verifying and correcting claims
"""

import asyncio
import logging
import re
from typing import Any

from ragflow.core.protocols import LLMProviderProtocol, SearchProviderProtocol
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

logger = logging.getLogger(__name__)


class ChainOfVerificationService:
    """Service for Chain-of-Verification processing.

    Implements the CoVe algorithm:
    1. Generate baseline response
    2. Extract verifiable claims
    3. Generate verification questions for each claim
    4. Answer questions independently (without seeing original response)
    5. Compare answers to verify claims
    6. Regenerate response if needed, avoiding unsupported claims

    Example:
        >>> service = ChainOfVerificationService(llm, search)
        >>> verified = await service.verify_response(
        ...     response="Python was created in 1991 by Guido van Rossum.",
        ...     query="When was Python created?",
        ... )
        >>> print(verified.overall_status)
    """

    def __init__(
        self,
        llm_provider: LLMProviderProtocol,
        search_provider: SearchProviderProtocol | None = None,
        config: CoVeConfig | None = None,
    ):
        """Initialize CoVe service.

        Args:
            llm_provider: LLM for generating and answering questions.
            search_provider: Search provider for evidence retrieval.
            config: CoVe configuration.
        """
        self.llm = llm_provider
        self.search = search_provider
        self.config = config or CoVeConfig()
        self._metrics = VerificationMetrics()

    async def verify_response(
        self,
        response: str,
        query: str,
        context: list[dict[str, Any]] | None = None,
    ) -> ResponseVerification:
        """Verify a response using Chain-of-Verification.

        Args:
            response: The response to verify.
            query: Original user query.
            context: Optional context documents.

        Returns:
            ResponseVerification with verification results.
        """
        # Step 1: Extract claims
        claims = await self._extract_claims(response)

        if not claims:
            return ResponseVerification(
                original_response=response,
                overall_status=VerificationStatus.VERIFIED,
                overall_confidence=1.0,
                verified_response=response,
                verification_summary="No verifiable claims found.",
            )

        # Step 2: Verify each claim
        if self.config.parallel_verification:
            claim_results = await asyncio.gather(
                *[self._verify_claim(claim, query, context) for claim in claims]
            )
        else:
            claim_results = []
            for claim in claims:
                result = await self._verify_claim(claim, query, context)
                claim_results.append(result)

        # Step 3: Calculate overall verification
        verified_count = sum(1 for c in claim_results if c.is_verified)
        total_confidence = sum(c.confidence for c in claim_results)
        overall_confidence = (
            total_confidence / len(claim_results) if claim_results else 0.0
        )

        if verified_count == len(claim_results):
            overall_status = VerificationStatus.VERIFIED
        elif verified_count > len(claim_results) // 2:
            overall_status = VerificationStatus.PARTIALLY_VERIFIED
        elif any(c.status == VerificationStatus.CONTRADICTED for c in claim_results):
            overall_status = VerificationStatus.CONTRADICTED
        else:
            overall_status = VerificationStatus.UNVERIFIED

        # Step 4: Regenerate if needed
        verified_response = response
        if overall_confidence < self.config.regeneration_threshold:
            verified_response = await self._regenerate_response(
                query, response, claim_results, context
            )
            self._metrics.regenerated_responses += 1

        # Generate summary
        summary = self._generate_summary(claim_results, overall_status)

        # Update metrics
        self._metrics.total_responses += 1
        self._metrics.total_claims += len(claims)
        self._metrics.verified_claims += verified_count
        self._metrics.corrected_claims += sum(
            1 for c in claim_results if c.needs_correction
        )

        return ResponseVerification(
            original_response=response,
            claims=claim_results,
            overall_status=overall_status,
            overall_confidence=overall_confidence,
            verified_response=verified_response,
            verification_summary=summary,
        )

    async def _extract_claims(self, response: str) -> list[tuple[str, ClaimType]]:
        """Extract verifiable claims from a response."""
        prompt = f"""Extract all verifiable factual claims from this text.

Text:
{response}

For each claim, identify:
1. The exact claim text
2. The type: FACTUAL, NUMERICAL, TEMPORAL, ATTRIBUTION, CAUSAL, or COMPARATIVE

Format each as:
CLAIM: [claim text]
TYPE: [claim type]

Extract only claims that can be verified as true or false.
Skip opinions, subjective statements, and hedged language."""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.1, max_tokens=1000)
            text = result.get("content", "")
            return self._parse_claims(text)
        except Exception as e:
            logger.warning(f"Error extracting claims: {e}")
            return []

    def _parse_claims(self, text: str) -> list[tuple[str, ClaimType]]:
        """Parse extracted claims from LLM output."""
        claims = []
        pattern = r"CLAIM:\s*(.+?)(?:\n|$)TYPE:\s*(\w+)"
        matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)

        for claim_text, claim_type in matches:
            claim_text = claim_text.strip()
            try:
                ctype = ClaimType(claim_type.lower())
            except ValueError:
                ctype = ClaimType.FACTUAL
            claims.append((claim_text, ctype))

        return claims

    async def _verify_claim(
        self,
        claim_info: tuple[str, ClaimType],
        query: str,
        context: list[dict[str, Any]] | None,
    ) -> ClaimVerificationResult:
        """Verify a single claim."""
        claim_text, claim_type = claim_info

        # Generate verification questions
        questions = await self._generate_verification_questions(
            claim_text, claim_type, query
        )

        # Answer each question independently
        answers = []
        for question in questions[: self.config.max_questions_per_claim]:
            answer = await self._answer_question(question, context)
            answers.append(answer)

        # Determine verification status
        status, confidence, evidence, corrections = self._evaluate_answers(
            claim_text, questions, answers
        )

        return ClaimVerificationResult(
            claim=claim_text,
            claim_type=claim_type,
            status=status,
            questions=questions,
            answers=answers,
            confidence=confidence,
            evidence=evidence,
            corrections=corrections,
        )

    async def _generate_verification_questions(
        self,
        claim: str,
        claim_type: ClaimType,
        query: str,
    ) -> list[VerificationQuestion]:
        """Generate questions to verify a claim."""
        type_guidance = {
            ClaimType.FACTUAL: "Ask about the core facts",
            ClaimType.NUMERICAL: "Verify the specific numbers/quantities",
            ClaimType.TEMPORAL: "Verify dates, times, and sequences",
            ClaimType.ATTRIBUTION: "Verify who said/did what",
            ClaimType.CAUSAL: "Verify the cause-effect relationship",
            ClaimType.COMPARATIVE: "Verify the comparison is accurate",
        }

        prompt = f"""Generate verification questions for this claim.

Claim: {claim}
Claim type: {claim_type.value}
Original question: {query}

Guidance: {type_guidance.get(claim_type, "Verify the facts")}

Generate {self.config.max_questions_per_claim} specific questions that:
1. Can be answered independently (without seeing the claim)
2. Will help verify if the claim is accurate
3. Are specific and unambiguous

Format:
Q1: [question]
EXPECTED: [expected answer if claim is true]

Q2: [question]
EXPECTED: [expected answer if claim is true]"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.3, max_tokens=500)
            text = result.get("content", "")
            return self._parse_questions(text, claim, claim_type)
        except Exception as e:
            logger.warning(f"Error generating verification questions: {e}")
            return [
                VerificationQuestion(
                    question=f"Is it true that {claim}?",
                    target_claim=claim,
                    claim_type=claim_type,
                )
            ]

    def _parse_questions(
        self,
        text: str,
        claim: str,
        claim_type: ClaimType,
    ) -> list[VerificationQuestion]:
        """Parse verification questions from LLM output."""
        questions = []
        pattern = r"Q\d+:\s*(.+?)(?:\n|$)EXPECTED:\s*(.+?)(?:\n\n|\n(?=Q)|$)"
        matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)

        for i, (q_text, expected) in enumerate(matches):
            questions.append(
                VerificationQuestion(
                    question=q_text.strip(),
                    target_claim=claim,
                    claim_type=claim_type,
                    expected_answer=expected.strip(),
                    priority=i + 1,
                )
            )

        return questions

    async def _answer_question(
        self,
        question: VerificationQuestion,
        context: list[dict[str, Any]] | None,
    ) -> VerificationAnswer:
        """Answer a verification question independently."""
        # First try to find answer in context
        if context:
            context_text = "\n\n".join(
                doc.get("content", doc.get("text", "")) for doc in context[:5]
            )
        else:
            context_text = ""

        # If we have search provider, get additional evidence
        if self.search and not context:
            try:
                results = await self.search.search(question.question, limit=3)
                context_text = "\n\n".join(
                    r.get("content", r.get("text", "")) for r in results
                )
            except Exception as e:
                logger.warning(f"Search failed for verification: {e}")

        prompt = f"""Answer this question based only on the provided context.
If the context doesn't contain the answer, say "UNKNOWN".

Question: {question.question}

Context:
{context_text if context_text else "No context provided."}

Answer concisely and factually:"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.1, max_tokens=200)
            answer_text = result.get("content", "UNKNOWN").strip()

            # Determine if answer supports the claim
            supports = await self._check_support(
                question.target_claim, question.expected_answer, answer_text
            )

            return VerificationAnswer(
                question=question,
                answer=answer_text,
                source_id=None,  # Could extract from context
                confidence=0.8 if answer_text != "UNKNOWN" else 0.2,
                supports_claim=supports,
            )
        except Exception as e:
            logger.warning(f"Error answering verification question: {e}")
            return VerificationAnswer(
                question=question,
                answer="ERROR",
                confidence=0.0,
                supports_claim=None,
            )

    async def _check_support(
        self,
        claim: str,
        expected: str | None,
        actual: str,
    ) -> bool | None:
        """Check if an answer supports the claim."""
        if actual in ["UNKNOWN", "ERROR"]:
            return None

        prompt = f"""Does this answer support or contradict the claim?

Claim: {claim}
Expected answer: {expected or "Not specified"}
Actual answer: {actual}

Respond with only: SUPPORTS, CONTRADICTS, or INCONCLUSIVE"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.1, max_tokens=20)
            text = result.get("content", "").strip().upper()

            if "SUPPORTS" in text:
                return True
            elif "CONTRADICTS" in text:
                return False
            return None
        except Exception:
            return None

    def _evaluate_answers(
        self,
        claim: str,
        questions: list[VerificationQuestion],
        answers: list[VerificationAnswer],
    ) -> tuple[VerificationStatus, float, list[str], list[str]]:
        """Evaluate verification answers to determine claim status."""
        if not answers:
            return VerificationStatus.INCONCLUSIVE, 0.5, [], []

        supporting = sum(1 for a in answers if a.supports_claim is True)
        contradicting = sum(1 for a in answers if a.supports_claim is False)
        unknown = sum(1 for a in answers if a.supports_claim is None)

        total = len(answers)
        evidence = [a.answer for a in answers if a.supports_claim is True]
        corrections = [a.answer for a in answers if a.supports_claim is False]

        # Calculate confidence
        confidence = (
            sum(a.confidence for a in answers if a.supports_claim is not None) / total
        )

        # Determine status
        if contradicting > 0 and contradicting >= supporting:
            return VerificationStatus.CONTRADICTED, confidence, evidence, corrections
        elif supporting > total // 2:
            return VerificationStatus.VERIFIED, confidence, evidence, []
        elif supporting > 0:
            return VerificationStatus.PARTIALLY_VERIFIED, confidence, evidence, corrections
        elif unknown == total:
            return VerificationStatus.INCONCLUSIVE, 0.3, [], []
        else:
            return VerificationStatus.UNVERIFIED, confidence, [], corrections

    async def _regenerate_response(
        self,
        query: str,
        original_response: str,
        claim_results: list[ClaimVerificationResult],
        context: list[dict[str, Any]] | None,
    ) -> str:
        """Regenerate response avoiding unverified claims."""
        # Identify problematic claims
        bad_claims = [c.claim for c in claim_results if c.needs_correction]
        corrections = []
        for c in claim_results:
            if c.corrections:
                corrections.extend(c.corrections)

        prompt = f"""Regenerate this response, correcting inaccuracies.

Original question: {query}

Original response:
{original_response}

Claims that were found to be incorrect or unsupported:
{chr(10).join(f"- {c}" for c in bad_claims)}

Corrections found:
{chr(10).join(f"- {c}" for c in corrections) if corrections else "None available"}

Generate a corrected response that:
1. Removes or corrects unsupported claims
2. Maintains accuracy for verified information
3. Uses hedging language for uncertain claims
4. Is complete and helpful

Corrected response:"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.3, max_tokens=500)
            return result.get("content", original_response)
        except Exception as e:
            logger.warning(f"Error regenerating response: {e}")
            return original_response

    def _generate_summary(
        self,
        claim_results: list[ClaimVerificationResult],
        overall_status: VerificationStatus,
    ) -> str:
        """Generate human-readable verification summary."""
        verified = sum(1 for c in claim_results if c.is_verified)
        total = len(claim_results)

        lines = [
            f"Verification: {overall_status.value}",
            f"Claims: {verified}/{total} verified",
        ]

        for i, claim in enumerate(claim_results[:5]):
            status_icon = (
                "✓" if claim.is_verified else "✗" if claim.needs_correction else "?"
            )
            lines.append(f"  {status_icon} {claim.claim[:50]}...")

        return "\n".join(lines)

    @property
    def metrics(self) -> VerificationMetrics:
        """Get verification metrics."""
        return self._metrics
