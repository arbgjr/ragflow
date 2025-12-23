"""
Self-RAG service implementation.

Provides the main service class for Self-RAG processing with
reflection token generation and response quality assessment.
"""

import asyncio
import logging
from typing import Any

from ragflow.core.protocols import LLMProviderProtocol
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

logger = logging.getLogger(__name__)


class SelfRAGService:
    """Service for Self-Reflective RAG processing.

    Implements the Self-RAG algorithm with reflection tokens:
    1. RETRIEVE token: Decide if retrieval is needed
    2. ISREL tokens: Evaluate document relevance
    3. ISSUP tokens: Verify claim support
    4. Utility assessment: Rate response quality

    Example:
        >>> service = SelfRAGService(llm_provider=my_llm)
        >>> result = await service.process(
        ...     query="What is Python?",
        ...     documents=[{"id": "1", "content": "Python is..."}],
        ... )
        >>> print(result.tokens.utility_rating)
    """

    def __init__(
        self,
        llm_provider: LLMProviderProtocol,
        config: ReflectionConfig | None = None,
    ):
        """Initialize Self-RAG service.

        Args:
            llm_provider: LLM provider for token generation.
            config: Configuration for reflection behavior.
        """
        self.llm = llm_provider
        self.config = config or ReflectionConfig()

    async def process(
        self,
        query: str,
        documents: list[dict[str, Any]],
        context: str | None = None,
        max_regenerations: int = 2,
    ) -> SelfRAGResult:
        """Process a query with Self-RAG.

        Args:
            query: User query.
            documents: Retrieved documents to evaluate.
            context: Optional additional context.
            max_regenerations: Maximum regeneration attempts.

        Returns:
            SelfRAGResult with response and reflection tokens.
        """
        logger.info(f"Processing Self-RAG for query: {query[:50]}...")

        # Step 1: Determine if retrieval is needed
        retrieve_token = await self._generate_retrieve_token(query, context)

        if retrieve_token == RetrieveToken.NO:
            # Generate response without retrieval
            response = await self._generate_response(query, [], context)
            tokens = ReflectionTokens(retrieve_token=retrieve_token)
            return SelfRAGResult(response=response, tokens=tokens)

        # Step 2: Evaluate document relevance
        doc_evals = await self._evaluate_documents(query, documents)

        # Filter to relevant documents
        relevant_docs = [d for d in documents if self._is_doc_relevant(d, doc_evals)]

        # Step 3: Generate initial response
        response = await self._generate_response(query, relevant_docs, context)

        # Step 4: Extract and verify claims
        claims = await self._extract_claims(response)
        claim_verifications = await self._verify_claims(claims, relevant_docs)

        # Step 5: Assess utility
        utility_rating, utility_explanation = await self._assess_utility(
            query, response, doc_evals, claim_verifications
        )

        tokens = ReflectionTokens(
            retrieve_token=retrieve_token,
            document_evals=doc_evals,
            claim_verifications=claim_verifications,
            utility_rating=utility_rating,
            utility_explanation=utility_explanation,
        )

        result = SelfRAGResult(
            response=response,
            tokens=tokens,
            final_utility=utility_rating.value / 5.0,
        )

        # Step 6: Regenerate if needed
        regeneration_count = 0
        while tokens.should_regenerate and regeneration_count < max_regenerations:
            regeneration_count += 1
            logger.info(f"Regenerating response (attempt {regeneration_count})")

            response = await self._regenerate_response(
                query, relevant_docs, claim_verifications, context
            )

            claims = await self._extract_claims(response)
            claim_verifications = await self._verify_claims(claims, relevant_docs)
            utility_rating, utility_explanation = await self._assess_utility(
                query, response, doc_evals, claim_verifications
            )

            tokens = ReflectionTokens(
                retrieve_token=retrieve_token,
                document_evals=doc_evals,
                claim_verifications=claim_verifications,
                utility_rating=utility_rating,
                utility_explanation=utility_explanation,
            )

            result = SelfRAGResult(
                response=response,
                tokens=tokens,
                regenerated=True,
                regeneration_count=regeneration_count,
                final_utility=utility_rating.value / 5.0,
            )

        return result

    async def _generate_retrieve_token(
        self,
        query: str,
        context: str | None,
    ) -> RetrieveToken:
        """Generate RETRIEVE token to decide if retrieval is needed."""
        prompt = f"""Analyze if this query requires retrieval from a knowledge base.

Query: {query}
{"Context: " + context if context else ""}

Respond with exactly one of: YES, NO, CONTINUE
- YES: The query requires specific facts or information from documents
- NO: The query can be answered from general knowledge
- CONTINUE: Continue current generation without new retrieval

Your response:"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.1, max_tokens=10)
            token_str = result.get("content", "").strip().upper()

            if "YES" in token_str:
                return RetrieveToken.YES
            elif "NO" in token_str:
                return RetrieveToken.NO
            else:
                return RetrieveToken.CONTINUE
        except Exception as e:
            logger.warning(f"Error generating retrieve token: {e}")
            return RetrieveToken.YES  # Default to retrieval

    async def _evaluate_documents(
        self,
        query: str,
        documents: list[dict[str, Any]],
    ) -> list[DocumentEvaluation]:
        """Evaluate relevance of each document."""
        if not documents:
            return []

        # Evaluate in parallel with limit
        tasks = []
        for doc in documents[: self.config.max_parallel_docs]:
            tasks.append(self._evaluate_single_document(query, doc))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        evaluations = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.warning(f"Error evaluating document: {result}")
                # Default to irrelevant on error
                evaluations.append(
                    DocumentEvaluation(
                        doc_id=documents[i].get("id", str(i)),
                        isrel_token=ISRELToken.IRRELEVANT,
                        isrel_confidence=0.0,
                    )
                )
            else:
                evaluations.append(result)

        return evaluations

    async def _evaluate_single_document(
        self,
        query: str,
        doc: dict[str, Any],
    ) -> DocumentEvaluation:
        """Evaluate a single document for relevance."""
        doc_id = doc.get("id", "unknown")
        content = doc.get("content", "")[:2000]  # Limit content length

        prompt = f"""Evaluate if this document is relevant to the query.

Query: {query}

Document:
{content}

Respond in this format:
RELEVANT or IRRELEVANT
Confidence: 0.0-1.0
Summary: Brief summary of relevant content (if relevant)

Your response:"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.1, max_tokens=200)
            response_text = result.get("content", "")

            # Parse response
            is_relevant = "RELEVANT" in response_text.upper().split("\n")[0]
            confidence = self._extract_confidence(response_text)
            summary = self._extract_summary(response_text)

            return DocumentEvaluation(
                doc_id=doc_id,
                isrel_token=ISRELToken.RELEVANT if is_relevant else ISRELToken.IRRELEVANT,
                isrel_confidence=confidence,
                content_summary=summary,
            )
        except Exception as e:
            logger.warning(f"Error evaluating document {doc_id}: {e}")
            return DocumentEvaluation(
                doc_id=doc_id,
                isrel_token=ISRELToken.IRRELEVANT,
                isrel_confidence=0.0,
            )

    def _is_doc_relevant(
        self,
        doc: dict[str, Any],
        evaluations: list[DocumentEvaluation],
    ) -> bool:
        """Check if a document was evaluated as relevant."""
        doc_id = doc.get("id", "")
        for eval in evaluations:
            if eval.doc_id == doc_id:
                return (
                    eval.is_relevant
                    and eval.isrel_confidence >= self.config.relevance_threshold
                )
        return False

    async def _generate_response(
        self,
        query: str,
        documents: list[dict[str, Any]],
        context: str | None,
    ) -> str:
        """Generate response based on query and documents."""
        doc_content = "\n\n".join(
            f"[Document {i + 1}]: {d.get('content', '')[:1500]}"
            for i, d in enumerate(documents[:5])
        )

        prompt = f"""Answer the following query based on the provided documents.

Query: {query}
{"Context: " + context if context else ""}

Documents:
{doc_content if doc_content else "No documents available."}

Provide a comprehensive, accurate answer based on the documents. If the documents
don't contain sufficient information, acknowledge the limitation.

Your answer:"""

        messages = [{"role": "user", "content": prompt}]
        result = await self.llm.generate(messages, temperature=0.3, max_tokens=1000)
        return result.get("content", "")

    async def _extract_claims(self, response: str) -> list[str]:
        """Extract verifiable claims from a response."""
        prompt = f"""Extract the factual claims from this response that can be verified.

Response:
{response}

List each claim on a separate line. Focus on specific facts, not opinions.
Only include claims that could be verified against source documents.

Claims:"""

        messages = [{"role": "user", "content": prompt}]
        result = await self.llm.generate(messages, temperature=0.1, max_tokens=500)

        claims_text = result.get("content", "")
        claims = [
            c.strip().lstrip("-•*").strip()
            for c in claims_text.split("\n")
            if c.strip() and len(c.strip()) > 10
        ]

        return claims[: self.config.max_claims_to_verify]

    async def _verify_claims(
        self,
        claims: list[str],
        documents: list[dict[str, Any]],
    ) -> list[ClaimVerification]:
        """Verify each claim against source documents."""
        if not claims:
            return []

        tasks = [self._verify_single_claim(claim, documents) for claim in claims]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        verifications = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.warning(f"Error verifying claim: {result}")
                verifications.append(
                    ClaimVerification(
                        claim=claims[i],
                        issup_token=ISSUPToken.NO_SUPPORT,
                        issup_confidence=0.0,
                    )
                )
            else:
                verifications.append(result)

        return verifications

    async def _verify_single_claim(
        self,
        claim: str,
        documents: list[dict[str, Any]],
    ) -> ClaimVerification:
        """Verify a single claim against documents."""
        doc_content = "\n\n".join(
            f"[Doc {d.get('id', i)}]: {d.get('content', '')[:1000]}"
            for i, d in enumerate(documents[:5])
        )

        prompt = f"""Verify if this claim is supported by the documents.

Claim: {claim}

Documents:
{doc_content}

Respond in this format:
FULLY_SUPPORTED, PARTIALLY_SUPPORTED, or NO_SUPPORT
Confidence: 0.0-1.0
Supporting documents: [list doc IDs]
Evidence: [quote from document]

Your response:"""

        messages = [{"role": "user", "content": prompt}]
        result = await self.llm.generate(messages, temperature=0.1, max_tokens=300)

        response_text = result.get("content", "")

        # Parse support level
        if "FULLY_SUPPORTED" in response_text.upper():
            issup_token = ISSUPToken.FULLY_SUPPORTED
        elif "PARTIALLY_SUPPORTED" in response_text.upper():
            issup_token = ISSUPToken.PARTIALLY_SUPPORTED
        else:
            issup_token = ISSUPToken.NO_SUPPORT

        confidence = self._extract_confidence(response_text)
        supporting_docs = self._extract_doc_ids(response_text)
        evidence = self._extract_evidence(response_text)

        return ClaimVerification(
            claim=claim,
            issup_token=issup_token,
            issup_confidence=confidence,
            supporting_docs=supporting_docs,
            evidence_quotes=[evidence] if evidence else [],
        )

    async def _assess_utility(
        self,
        query: str,
        response: str,
        doc_evals: list[DocumentEvaluation],
        claim_verifications: list[ClaimVerification],
    ) -> tuple[UtilityRating, str]:
        """Assess overall utility of the response."""
        supported = sum(1 for c in claim_verifications if c.is_supported)
        total = len(claim_verifications)
        support_ratio = supported / total if total > 0 else 1.0

        relevant_docs = sum(1 for d in doc_evals if d.is_relevant)

        prompt = f"""Rate the utility of this response on a scale of 1-5.

Query: {query}

Response:
{response}

Statistics:
- Supported claims: {supported}/{total}
- Relevant documents used: {relevant_docs}/{len(doc_evals)}

Rating scale:
5 - Excellent: Fully addresses query with high accuracy
4 - Good: Addresses most aspects with minor gaps
3 - Adequate: Addresses core query but has limitations
2 - Poor: Partially relevant with significant issues
1 - Irrelevant: Does not address the query

Respond with:
Rating: [1-5]
Explanation: [brief explanation]"""

        messages = [{"role": "user", "content": prompt}]
        result = await self.llm.generate(messages, temperature=0.1, max_tokens=150)

        response_text = result.get("content", "")

        # Extract rating
        rating = 3  # Default
        for i in range(5, 0, -1):
            if str(i) in response_text:
                rating = i
                break

        # Adjust based on support ratio
        if support_ratio < 0.5:
            rating = min(rating, 2)
        elif support_ratio < 0.7:
            rating = min(rating, 3)

        utility_rating = UtilityRating(rating)
        explanation = response_text.split("Explanation:")[-1].strip() if "Explanation:" in response_text else ""

        return utility_rating, explanation

    async def _regenerate_response(
        self,
        query: str,
        documents: list[dict[str, Any]],
        failed_claims: list[ClaimVerification],
        context: str | None,
    ) -> str:
        """Regenerate response avoiding unsupported claims."""
        unsupported = [c for c in failed_claims if not c.is_supported]
        avoid_claims = "\n".join(f"- {c.claim}" for c in unsupported)

        doc_content = "\n\n".join(
            f"[Document {i + 1}]: {d.get('content', '')[:1500]}"
            for i, d in enumerate(documents[:5])
        )

        prompt = f"""Answer the following query based on the provided documents.
IMPORTANT: Avoid making claims that cannot be verified from the documents.

Query: {query}
{"Context: " + context if context else ""}

Documents:
{doc_content}

Claims to AVOID (not supported by documents):
{avoid_claims}

Provide a comprehensive, accurate answer. Only include claims that are
directly supported by the documents.

Your answer:"""

        messages = [{"role": "user", "content": prompt}]
        result = await self.llm.generate(messages, temperature=0.2, max_tokens=1000)
        return result.get("content", "")

    def _extract_confidence(self, text: str) -> float:
        """Extract confidence value from response text."""
        import re

        match = re.search(r"[Cc]onfidence[:\s]+(\d*\.?\d+)", text)
        if match:
            try:
                return min(1.0, max(0.0, float(match.group(1))))
            except ValueError:
                pass
        return 0.5

    def _extract_summary(self, text: str) -> str:
        """Extract summary from response text."""
        if "Summary:" in text:
            return text.split("Summary:")[-1].strip().split("\n")[0]
        return ""

    def _extract_doc_ids(self, text: str) -> list[str]:
        """Extract document IDs from response text."""
        import re

        matches = re.findall(r"\[?[Dd]oc(?:ument)?[\s_-]*(\w+)\]?", text)
        return list(set(matches))

    def _extract_evidence(self, text: str) -> str:
        """Extract evidence quote from response text."""
        if "Evidence:" in text:
            return text.split("Evidence:")[-1].strip().split("\n")[0]
        return ""
