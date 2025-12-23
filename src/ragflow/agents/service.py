"""
Agentic RAG service implementation.

Implements multi-step reasoning with various strategies
for complex query handling.
"""

import logging
from typing import Any

from ragflow.agents.models import (
    AgentAction,
    AgentPlan,
    AgentResult,
    AgentState,
    AgenticConfig,
    ReasoningStep,
    ReasoningStrategy,
    SubQuestion,
)
from ragflow.core.protocols import LLMProviderProtocol, SearchProviderProtocol

logger = logging.getLogger(__name__)


class AgenticRAGService:
    """Service for agentic RAG with multi-step reasoning.

    Implements several reasoning strategies:
    - SINGLE_STEP: Direct retrieval and answer
    - MULTI_STEP: Decompose query into sub-questions
    - CHAIN_OF_THOUGHT: Show reasoning process
    - REACT: Reason + Act loop
    - REFLEXION: Self-reflection and retry

    Example:
        >>> service = AgenticRAGService(llm, search)
        >>> result = await service.process(
        ...     query="Compare Python and Rust performance",
        ...     strategy=ReasoningStrategy.MULTI_STEP,
        ... )
    """

    def __init__(
        self,
        llm_provider: LLMProviderProtocol,
        search_provider: SearchProviderProtocol | None = None,
        config: AgenticConfig | None = None,
    ):
        """Initialize agentic RAG service.

        Args:
            llm_provider: LLM provider for reasoning.
            search_provider: Search provider for retrieval.
            config: Configuration for agentic behavior.
        """
        self.llm = llm_provider
        self.search = search_provider
        self.config = config or AgenticConfig()

    async def process(
        self,
        query: str,
        strategy: ReasoningStrategy | None = None,
        context: list[dict[str, Any]] | None = None,
    ) -> AgentResult:
        """Process a query using agentic reasoning.

        Args:
            query: User query to process.
            strategy: Reasoning strategy (uses default if not specified).
            context: Optional pre-retrieved context.

        Returns:
            AgentResult with answer and reasoning trace.
        """
        strategy = strategy or self.config.default_strategy

        # Initialize state
        state = AgentState(query=query)
        if context:
            state.context = context

        # Create plan
        state.plan = await self._create_plan(query, strategy)

        # Execute based on strategy
        if strategy == ReasoningStrategy.SINGLE_STEP:
            return await self._single_step(state)
        elif strategy == ReasoningStrategy.MULTI_STEP:
            return await self._multi_step(state)
        elif strategy == ReasoningStrategy.CHAIN_OF_THOUGHT:
            return await self._chain_of_thought(state)
        elif strategy == ReasoningStrategy.REACT:
            return await self._react_loop(state)
        elif strategy == ReasoningStrategy.REFLEXION:
            return await self._reflexion(state)
        else:
            return await self._single_step(state)

    async def _create_plan(
        self,
        query: str,
        strategy: ReasoningStrategy,
    ) -> AgentPlan:
        """Create execution plan based on strategy."""
        plan = AgentPlan(
            goal=query,
            strategy=strategy,
            max_steps=self.config.max_reasoning_steps,
        )

        # For multi-step, decompose into sub-questions
        if strategy in [ReasoningStrategy.MULTI_STEP, ReasoningStrategy.PLAN_AND_SOLVE]:
            sub_questions = await self._decompose_query(query)
            plan.sub_questions = sub_questions

        return plan

    async def _decompose_query(self, query: str) -> list[SubQuestion]:
        """Decompose a complex query into sub-questions."""
        prompt = f"""Decompose this question into simpler sub-questions.

Question: {query}

Rules:
1. Generate 2-5 sub-questions
2. Order them logically (dependencies first)
3. Each should be independently answerable
4. Together they should answer the main question

Format:
Q1: [sub-question]
DEP: [dependency, e.g., "Q1" or "none"]

Q2: [sub-question]
DEP: [dependency]"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.3, max_tokens=500)
            text = result.get("content", "")
            return self._parse_sub_questions(text)
        except Exception as e:
            logger.warning(f"Error decomposing query: {e}")
            return [SubQuestion(question=query)]

    def _parse_sub_questions(self, text: str) -> list[SubQuestion]:
        """Parse sub-questions from LLM output."""
        import re

        questions = []
        pattern = r"Q(\d+):\s*(.+?)(?:\n|$)DEP:\s*(\w+)"
        matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)

        for idx, (num, q_text, dep) in enumerate(matches):
            dep_idx = None
            if dep.lower() not in ["none", "n/a", "-"]:
                dep_match = re.search(r"Q(\d+)", dep, re.IGNORECASE)
                if dep_match:
                    dep_idx = int(dep_match.group(1)) - 1

            questions.append(
                SubQuestion(
                    question=q_text.strip(),
                    dependency=dep_idx,
                )
            )

        return questions[: self.config.max_sub_questions]

    async def _single_step(self, state: AgentState) -> AgentResult:
        """Single-step direct answering."""
        # Retrieve if needed
        if not state.context and self.search:
            state.context = await self._retrieve(state.query)

        # Generate answer
        step = ReasoningStep(
            step_number=1,
            action=AgentAction.ANSWER,
            thought="Generating direct answer from context",
        )

        answer = await self._generate_answer(state.query, state.context)
        step.observation = answer
        step.confidence = 0.8
        state.add_step(step)

        return AgentResult(
            answer=answer,
            reasoning_trace=state.steps,
            confidence=step.confidence,
            steps_taken=1,
            strategy_used=ReasoningStrategy.SINGLE_STEP,
        )

    async def _multi_step(self, state: AgentState) -> AgentResult:
        """Multi-step query decomposition and synthesis."""
        assert state.plan is not None

        sub_answers = {}

        # Answer each sub-question
        for i, sub_q in enumerate(state.plan.sub_questions):
            # Check dependencies
            if sub_q.dependency is not None:
                dep_q = state.plan.sub_questions[sub_q.dependency]
                if not dep_q.is_resolved:
                    continue  # Skip if dependency not resolved

            # Retrieve for this sub-question
            context = await self._retrieve(sub_q.question) if self.search else []

            # Generate answer
            step = ReasoningStep(
                step_number=i + 1,
                action=AgentAction.REASON,
                thought=f"Answering sub-question: {sub_q.question}",
            )

            answer = await self._generate_answer(sub_q.question, context)
            sub_q.answer = answer
            sub_q.confidence = 0.8
            sub_answers[sub_q.question] = answer

            step.observation = answer
            step.confidence = sub_q.confidence
            state.add_step(step)

        # Synthesize final answer
        final_step = ReasoningStep(
            step_number=len(state.steps) + 1,
            action=AgentAction.SYNTHESIZE,
            thought="Synthesizing final answer from sub-answers",
        )

        final_answer = await self._synthesize_answer(state.query, sub_answers)
        final_step.observation = final_answer
        final_step.confidence = 0.85
        state.add_step(final_step)

        return AgentResult(
            answer=final_answer,
            reasoning_trace=state.steps,
            sub_answers=sub_answers,
            confidence=final_step.confidence,
            steps_taken=len(state.steps),
            strategy_used=ReasoningStrategy.MULTI_STEP,
        )

    async def _chain_of_thought(self, state: AgentState) -> AgentResult:
        """Chain-of-thought reasoning with visible steps."""
        # Retrieve context
        if not state.context and self.search:
            state.context = await self._retrieve(state.query)

        # Generate CoT response
        prompt = f"""Answer this question step by step.

Question: {state.query}

Context:
{self._format_context(state.context)}

Think through this step by step:
1. First, understand what is being asked
2. Identify relevant information from context
3. Reason through the answer
4. Provide the final answer

Show your reasoning:"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(
                messages, temperature=0.3, max_tokens=1000
            )
            full_response = result.get("content", "")

            # Parse steps from response
            steps = self._parse_cot_steps(full_response)
            state.steps = steps

            # Extract final answer
            answer = self._extract_final_answer(full_response)

            return AgentResult(
                answer=answer,
                reasoning_trace=steps,
                confidence=0.85,
                steps_taken=len(steps),
                strategy_used=ReasoningStrategy.CHAIN_OF_THOUGHT,
            )
        except Exception as e:
            logger.error(f"Error in chain-of-thought: {e}")
            return await self._single_step(state)

    async def _react_loop(self, state: AgentState) -> AgentResult:
        """ReAct: Reason + Act loop."""
        step_num = 0
        max_steps = self.config.max_reasoning_steps

        while step_num < max_steps:
            step_num += 1

            # Decide next action
            action, thought = await self._decide_action(state)

            step = ReasoningStep(
                step_number=step_num,
                action=action,
                thought=thought,
            )

            # Execute action
            if action == AgentAction.SEARCH:
                results = await self._retrieve(thought)
                state.context.extend(results)
                step.observation = f"Found {len(results)} results"

            elif action == AgentAction.REASON:
                reasoning = await self._reason(state.query, state.context)
                step.observation = reasoning

            elif action == AgentAction.VERIFY:
                verification = await self._verify_context(state.context)
                step.observation = verification

            elif action == AgentAction.ANSWER:
                answer = await self._generate_answer(state.query, state.context)
                step.observation = answer
                step.confidence = 0.85
                state.add_step(step)
                state.current_answer = answer
                break

            elif action == AgentAction.ABORT:
                step.observation = "Unable to answer with available information"
                state.add_step(step)
                break

            state.add_step(step)

        return AgentResult(
            answer=state.current_answer or "Unable to answer",
            reasoning_trace=state.steps,
            confidence=0.8 if state.current_answer else 0.3,
            steps_taken=step_num,
            strategy_used=ReasoningStrategy.REACT,
        )

    async def _reflexion(self, state: AgentState) -> AgentResult:
        """Reflexion: Generate, reflect, and retry."""
        # First attempt with CoT
        result = await self._chain_of_thought(state)

        # Reflect and retry if confidence is low
        while (
            result.confidence < self.config.min_confidence_for_answer
            and state.reflection_count < self.config.max_reflections
        ):
            state.reflection_count += 1

            # Generate reflection
            reflection = await self._reflect(state.query, result.answer, state.context)

            # Add reflection step
            ref_step = ReasoningStep(
                step_number=len(state.steps) + 1,
                action=AgentAction.VERIFY,
                thought=f"Reflection {state.reflection_count}",
                observation=reflection,
            )
            state.add_step(ref_step)

            # Retry with reflection context
            retry_answer = await self._retry_with_reflection(
                state.query, result.answer, reflection, state.context
            )

            # Update result
            result.answer = retry_answer
            result.confidence = min(result.confidence + 0.1, 0.95)
            result.reasoning_trace = state.steps
            result.steps_taken = len(state.steps)

        result.strategy_used = ReasoningStrategy.REFLEXION
        return result

    async def _retrieve(self, query: str) -> list[dict[str, Any]]:
        """Retrieve relevant documents."""
        if not self.search:
            return []

        try:
            results = await self.search.search(query, limit=5)
            return results
        except Exception as e:
            logger.warning(f"Retrieval error: {e}")
            return []

    async def _generate_answer(
        self,
        query: str,
        context: list[dict[str, Any]],
    ) -> str:
        """Generate answer from context."""
        context_text = self._format_context(context)

        prompt = f"""Answer this question based on the context.

Question: {query}

Context:
{context_text}

Answer:"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.3, max_tokens=500)
            return result.get("content", "Unable to generate answer")
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return "Error generating answer"

    async def _synthesize_answer(
        self,
        query: str,
        sub_answers: dict[str, str],
    ) -> str:
        """Synthesize final answer from sub-answers."""
        sub_text = "\n".join(
            f"Q: {q}\nA: {a}" for q, a in sub_answers.items()
        )

        prompt = f"""Synthesize a comprehensive answer to the main question.

Main question: {query}

Sub-questions and answers:
{sub_text}

Synthesized answer:"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.3, max_tokens=500)
            return result.get("content", "Unable to synthesize answer")
        except Exception as e:
            logger.error(f"Error synthesizing answer: {e}")
            return "Error synthesizing answer"

    async def _decide_action(
        self,
        state: AgentState,
    ) -> tuple[AgentAction, str]:
        """Decide next action in ReAct loop."""
        context_summary = f"Context: {len(state.context)} documents"
        steps_summary = "\n".join(
            f"Step {s.step_number}: {s.action.value} - {s.thought[:50]}"
            for s in state.steps[-3:]
        )

        prompt = f"""Decide the next action to answer this question.

Question: {state.query}
{context_summary}

Recent steps:
{steps_summary if steps_summary else "No steps yet"}

Available actions:
- SEARCH: Search for more information (provide search query)
- REASON: Reason about the current context
- VERIFY: Verify the information we have
- ANSWER: Provide the final answer (if ready)
- ABORT: Cannot answer (if impossible)

Decide:
ACTION: [action]
THOUGHT: [reasoning for this action]"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.3, max_tokens=150)
            text = result.get("content", "")
            return self._parse_action(text)
        except Exception:
            # Default to answer if we have context, otherwise search
            if state.context:
                return AgentAction.ANSWER, "Attempting to answer"
            return AgentAction.SEARCH, state.query

    def _parse_action(self, text: str) -> tuple[AgentAction, str]:
        """Parse action from LLM output."""
        import re

        action = AgentAction.REASON
        thought = "Continuing reasoning"

        action_match = re.search(r"ACTION:\s*(\w+)", text, re.IGNORECASE)
        if action_match:
            action_str = action_match.group(1).upper()
            try:
                action = AgentAction(action_str.lower())
            except ValueError:
                pass

        thought_match = re.search(r"THOUGHT:\s*(.+?)(?:\n|$)", text, re.IGNORECASE)
        if thought_match:
            thought = thought_match.group(1).strip()

        return action, thought

    async def _reason(
        self,
        query: str,
        context: list[dict[str, Any]],
    ) -> str:
        """Generate reasoning about the context."""
        prompt = f"""Reason about what we know for this question.

Question: {query}

Context:
{self._format_context(context)}

What do we know? What's missing? What can we conclude?"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.3, max_tokens=300)
            return result.get("content", "Unable to reason")
        except Exception:
            return "Error during reasoning"

    async def _verify_context(self, context: list[dict[str, Any]]) -> str:
        """Verify the quality and relevance of context."""
        prompt = f"""Evaluate the quality of this context.

Context:
{self._format_context(context)}

Is this context:
1. Relevant to answering questions?
2. Consistent (no contradictions)?
3. Sufficient for answering?

Evaluation:"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.3, max_tokens=200)
            return result.get("content", "Unable to verify")
        except Exception:
            return "Error during verification"

    async def _reflect(
        self,
        query: str,
        answer: str,
        context: list[dict[str, Any]],
    ) -> str:
        """Reflect on an answer to identify issues."""
        prompt = f"""Reflect on this answer. What could be improved?

Question: {query}
Answer: {answer}

Context:
{self._format_context(context)}

Reflection (identify any issues, inaccuracies, or missing information):"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.4, max_tokens=300)
            return result.get("content", "No issues identified")
        except Exception:
            return "Error during reflection"

    async def _retry_with_reflection(
        self,
        query: str,
        previous_answer: str,
        reflection: str,
        context: list[dict[str, Any]],
    ) -> str:
        """Retry answering incorporating reflection feedback."""
        prompt = f"""Generate an improved answer based on reflection.

Question: {query}

Previous answer: {previous_answer}

Reflection (issues identified): {reflection}

Context:
{self._format_context(context)}

Improved answer:"""

        messages = [{"role": "user", "content": prompt}]

        try:
            result = await self.llm.generate(messages, temperature=0.3, max_tokens=500)
            return result.get("content", previous_answer)
        except Exception:
            return previous_answer

    def _format_context(self, context: list[dict[str, Any]]) -> str:
        """Format context documents for prompts."""
        if not context:
            return "No context available."

        parts = []
        for i, doc in enumerate(context[:5]):
            content = doc.get("content", doc.get("text", ""))
            parts.append(f"[{i + 1}] {content[:500]}")

        return "\n\n".join(parts)

    def _parse_cot_steps(self, response: str) -> list[ReasoningStep]:
        """Parse reasoning steps from CoT response."""
        import re

        steps = []
        # Try to find numbered steps
        pattern = r"(\d+)[.):]\s*(.+?)(?=\n\d+[.):]\s*|\n\n|$)"
        matches = re.findall(pattern, response, re.DOTALL)

        for i, (num, content) in enumerate(matches):
            steps.append(
                ReasoningStep(
                    step_number=i + 1,
                    action=AgentAction.REASON,
                    thought=content.strip()[:200],
                    observation="",
                    confidence=0.8,
                )
            )

        if not steps:
            # Create single step if no structure found
            steps.append(
                ReasoningStep(
                    step_number=1,
                    action=AgentAction.REASON,
                    thought=response[:500],
                    confidence=0.7,
                )
            )

        return steps

    def _extract_final_answer(self, response: str) -> str:
        """Extract final answer from CoT response."""
        # Look for common answer markers
        markers = [
            "Final answer:",
            "Answer:",
            "Therefore,",
            "In conclusion,",
            "To summarize,",
        ]

        for marker in markers:
            if marker.lower() in response.lower():
                idx = response.lower().index(marker.lower())
                return response[idx:].strip()

        # Return last paragraph if no marker
        paragraphs = response.strip().split("\n\n")
        return paragraphs[-1] if paragraphs else response
