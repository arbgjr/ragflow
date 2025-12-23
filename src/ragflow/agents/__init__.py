"""
Agentic RAG module.

Implements multi-step agentic reasoning for complex queries.
Supports various reasoning strategies including ReAct, Reflexion,
and Chain-of-Thought.

Research origins:
- Yao et al. (2023) "ReAct: Synergizing Reasoning and Acting"
- Shinn et al. (2023) "Reflexion: Language Agents with Verbal Reinforcement"
"""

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
from ragflow.agents.service import AgenticRAGService

__all__ = [
    # Enums
    "ReasoningStrategy",
    "AgentAction",
    # Models
    "ReasoningStep",
    "SubQuestion",
    "AgentPlan",
    "AgentState",
    "AgentResult",
    "AgenticConfig",
    # Service
    "AgenticRAGService",
]
