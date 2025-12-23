# RAGFlow

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

**RAGFlow** is an advanced Retrieval-Augmented Generation (RAG) framework that implements state-of-the-art techniques for reducing hallucinations and improving response quality.

## Features

### Core Components

- **Self-RAG**: Self-Reflective RAG with ISREL/ISSUP tokens for automatic retrieval decisions and claim verification
- **IDK Tokens**: Confidence-gated answering that acknowledges uncertainty instead of hallucinating
- **Chain-of-Verification (CoVe)**: Multi-step verification pipeline for fact-checking responses
- **Agentic RAG**: Multi-agent reasoning with conflict detection and knowledge gap analysis

### Anti-Hallucination Techniques

| Technique | Research Origin | Impact |
|-----------|-----------------|--------|
| Self-RAG | Asai et al. (2023) | 30-40% retrieval reduction, 20% hallucination reduction |
| IDK Tokens | Kadavath et al. (2022), Lin et al. (2022) | 40-60% hallucination reduction |
| Chain-of-Verification | Dhuliawala et al. (2023) | 30-40% additional hallucination reduction |
| Agentic RAG | Multi-agent reasoning patterns | Improved complex query handling |

## Installation

```bash
pip install ragflow
```

### With Optional Dependencies

```bash
# With OpenAI support
pip install ragflow[openai]

# With Cohere reranking support  
pip install ragflow[cohere]

# Full installation
pip install ragflow[all]
```

## Quick Start

### Basic RAG with Self-Reflection

```python
from ragflow import RAGService, RAGConfig
from ragflow.self_rag import SelfRAGService

# Initialize services
config = RAGConfig(
    self_rag_enabled=True,
    idk_enabled=True,
    cove_enabled=True,
)

rag = RAGService(config=config)

# Process a query with automatic reflection
response = await rag.query(
    query="What security protocols does AWS use?",
    session_id="user-123",
)

print(response.answer)
print(f"Confidence: {response.confidence}")
print(f"Sources: {len(response.sources)}")
```

### Self-RAG Reflection Tokens

```python
from ragflow.self_rag import (
    SelfRAGService,
    RetrieveToken,
    ISRELToken,
    ISSUPToken,
)

self_rag = SelfRAGService()

# Decide if retrieval is needed
retrieve_decision = await self_rag.should_retrieve(query)
if retrieve_decision.token == RetrieveToken.YES:
    # Retrieve documents
    docs = await retrieve_documents(query)
    
    # Evaluate relevance (ISREL)
    for doc in docs:
        relevance = await self_rag.evaluate_relevance(query, doc)
        if relevance.token == ISRELToken.RELEVANT:
            # Verify factual support (ISSUP)
            support = await self_rag.verify_support(response, doc)
```

### IDK (I Don't Know) Tokens

```python
from ragflow.idk import (
    IDKService,
    ConfidenceLevel,
    CalibrationTarget,
)

idk = IDKService()

# Assess confidence before responding
assessment = await idk.assess_confidence(
    query=query,
    retrieved_sources=sources,
    target=CalibrationTarget.BALANCED,  # 0.75 threshold
)

if not assessment.should_answer:
    # Generate helpful IDK response
    idk_response = await idk.generate_response(
        query=query,
        uncertainty_type=assessment.uncertainty_type,
    )
    print(idk_response.message)
    print(f"Suggestions: {idk_response.suggestions}")
```

### Chain-of-Verification (CoVe)

```python
from ragflow.verification import ChainOfVerificationService

cove = ChainOfVerificationService()

# Verify and correct response
verified = await cove.verify_response(
    response=initial_response,
    query=query,
    sources=sources,
)

if verified.inconsistencies_found > 0:
    print(f"Corrected {verified.inconsistencies_found} inconsistencies")
    print(f"Verified response: {verified.verified_response}")
    print(f"Confidence: {verified.confidence_score}")
```

### Agentic RAG with Multi-Step Reasoning

```python
from ragflow.agents import (
    AgenticRAGService,
    ReasoningStrategy,
)

agentic = AgenticRAGService(
    strategy=ReasoningStrategy.MULTI_STEP,
)

# Process with agentic reasoning
result = await agentic.process_with_reasoning(
    query="Compare AWS and Azure security features",
    session_id="user-123",
)

print(f"Answer: {result.answer}")
print(f"Reasoning trace: {result.reasoning_trace}")
print(f"Conflicts detected: {len(result.conflicts)}")
print(f"Knowledge gaps: {len(result.knowledge_gaps)}")
```

## Architecture

```
ragflow/
├── core/                    # Core RAG service and configuration
│   ├── config.py           # RAGConfig, SessionConfig
│   ├── service.py          # Main RAGService orchestrator
│   └── protocols.py        # Protocol definitions
├── self_rag/               # Self-RAG implementation (Sprint 9)
│   ├── models.py           # RetrieveToken, ISRELToken, ISSUPToken
│   ├── retrieve_token.py   # Retrieval decision generator
│   ├── isrel_evaluator.py  # Document relevance evaluator
│   ├── issup_verifier.py   # Claim support verifier
│   └── service.py          # SelfRAGService
├── idk/                    # IDK Tokens (Sprint 10)
│   ├── models.py           # ConfidenceLevel, UncertaintyAssessment
│   ├── confidence.py       # ConfidenceAssessor
│   ├── generator.py        # IDKResponseGenerator
│   └── service.py          # IDKService
├── verification/           # Chain-of-Verification
│   ├── models.py           # VerificationQuestion, VerifiedResponse
│   └── service.py          # ChainOfVerificationService
├── agents/                 # Agentic RAG (Multi-agent reasoning)
│   ├── models.py           # ReasoningStrategy, KnowledgeSource
│   ├── validator.py        # SourceValidator
│   ├── reasoning.py        # ReasoningAgent
│   ├── synthesizer.py      # KnowledgeSynthesizer
│   └── service.py          # AgenticRAGService
└── models/                 # Shared models
    └── common.py           # Shared dataclasses
```

## Configuration

```python
from ragflow import RAGConfig

config = RAGConfig(
    # Self-RAG settings
    self_rag_enabled=True,
    relevance_threshold=0.5,
    utility_min_threshold=3,
    
    # IDK settings
    idk_enabled=True,
    default_confidence_threshold=0.75,
    conservative_threshold=0.9,
    liberal_threshold=0.5,
    
    # CoVe settings
    cove_enabled=True,
    max_verification_questions=5,
    regeneration_threshold=0.7,
    
    # Agentic settings
    agentic_enabled=True,
    default_reasoning_strategy="multi_step",
    max_reasoning_steps=5,
)
```

## Research References

1. **Self-RAG**: Asai, A., et al. (2023). "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection"
2. **Language Model Calibration**: Kadavath, S., et al. (2022). "Language Models (Mostly) Know What They Know"
3. **Uncertainty Expression**: Lin, S., et al. (2022). "Teaching Models to Express Their Uncertainty in Words"
4. **Chain-of-Verification**: Dhuliawala, S., et al. (2023). "Chain-of-Verification Reduces Hallucination in Large Language Models"

## License

MIT License - see [LICENSE](LICENSE) for details.
