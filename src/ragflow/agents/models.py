"""
Agentic RAG models.

Defines data models for multi-step agentic reasoning in RAG.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ReasoningStrategy(str, Enum):
    """Strategy for agentic reasoning."""

    SINGLE_STEP = "single_step"  # Direct answer
    MULTI_STEP = "multi_step"  # Decompose into steps
    CHAIN_OF_THOUGHT = "chain_of_thought"  # Show reasoning
    REACT = "react"  # Reason + Act loop
    REFLEXION = "reflexion"  # Self-reflection and retry
    PLAN_AND_SOLVE = "plan_and_solve"  # Plan then execute


class AgentAction(str, Enum):
    """Actions an agent can take."""

    SEARCH = "search"
    RETRIEVE = "retrieve"
    REASON = "reason"
    VERIFY = "verify"
    SYNTHESIZE = "synthesize"
    CLARIFY = "clarify"
    ANSWER = "answer"
    ABORT = "abort"


@dataclass
class ReasoningStep:
    """A single step in the reasoning process.

    Attributes:
        step_number: Order of this step.
        action: Action taken in this step.
        thought: Reasoning behind the action.
        observation: Result of the action.
        confidence: Confidence in this step.
    """

    step_number: int
    action: AgentAction
    thought: str
    observation: str = ""
    confidence: float = 0.0

    @property
    def is_terminal(self) -> bool:
        """Check if this is a terminal step."""
        return self.action in [AgentAction.ANSWER, AgentAction.ABORT]


@dataclass
class SubQuestion:
    """A decomposed sub-question for complex queries.

    Attributes:
        question: The sub-question text.
        dependency: Index of question this depends on (if any).
        answer: Answer once resolved.
        confidence: Confidence in the answer.
        sources: Sources used for the answer.
    """

    question: str
    dependency: int | None = None
    answer: str | None = None
    confidence: float = 0.0
    sources: list[str] = field(default_factory=list)

    @property
    def is_resolved(self) -> bool:
        """Check if question has been answered."""
        return self.answer is not None


@dataclass
class AgentPlan:
    """Execution plan for agentic RAG.

    Attributes:
        goal: The main goal to achieve.
        strategy: Reasoning strategy to use.
        sub_questions: Decomposed sub-questions.
        current_step: Current step in execution.
        max_steps: Maximum steps allowed.
    """

    goal: str
    strategy: ReasoningStrategy
    sub_questions: list[SubQuestion] = field(default_factory=list)
    current_step: int = 0
    max_steps: int = 10

    @property
    def is_complete(self) -> bool:
        """Check if plan is complete."""
        return all(q.is_resolved for q in self.sub_questions)

    @property
    def progress(self) -> float:
        """Get progress as fraction."""
        if not self.sub_questions:
            return 0.0
        resolved = sum(1 for q in self.sub_questions if q.is_resolved)
        return resolved / len(self.sub_questions)


@dataclass
class AgentState:
    """Current state of the agentic RAG process.

    Attributes:
        query: Original user query.
        plan: Execution plan.
        steps: Reasoning steps taken.
        context: Accumulated context.
        current_answer: Current best answer.
        reflection_count: Number of reflections done.
        total_tokens: Tokens used so far.
    """

    query: str
    plan: AgentPlan | None = None
    steps: list[ReasoningStep] = field(default_factory=list)
    context: list[dict[str, Any]] = field(default_factory=list)
    current_answer: str | None = None
    reflection_count: int = 0
    total_tokens: int = 0

    def add_step(self, step: ReasoningStep) -> None:
        """Add a reasoning step."""
        self.steps.append(step)

    @property
    def is_terminal(self) -> bool:
        """Check if we've reached a terminal state."""
        if not self.steps:
            return False
        return self.steps[-1].is_terminal


@dataclass
class AgentResult:
    """Final result of agentic RAG.

    Attributes:
        answer: Final synthesized answer.
        reasoning_trace: Full reasoning trace.
        sub_answers: Answers to sub-questions.
        sources: Sources used.
        confidence: Overall confidence.
        steps_taken: Number of steps taken.
        strategy_used: Strategy that was used.
    """

    answer: str
    reasoning_trace: list[ReasoningStep] = field(default_factory=list)
    sub_answers: dict[str, str] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)
    confidence: float = 0.0
    steps_taken: int = 0
    strategy_used: ReasoningStrategy = ReasoningStrategy.SINGLE_STEP


@dataclass
class AgenticConfig:
    """Configuration for agentic RAG.

    Attributes:
        enabled: Whether agentic mode is enabled.
        default_strategy: Default reasoning strategy.
        max_reasoning_steps: Max steps for reasoning.
        max_sub_questions: Max sub-questions for decomposition.
        enable_reflection: Enable self-reflection.
        max_reflections: Max reflection iterations.
        timeout_per_step_ms: Timeout per reasoning step.
        min_confidence_for_answer: Min confidence to finalize answer.
    """

    enabled: bool = True
    default_strategy: ReasoningStrategy = ReasoningStrategy.CHAIN_OF_THOUGHT
    max_reasoning_steps: int = 10
    max_sub_questions: int = 5
    enable_reflection: bool = True
    max_reflections: int = 2
    timeout_per_step_ms: int = 10000
    min_confidence_for_answer: float = 0.7
