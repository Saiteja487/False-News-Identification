"""
LLM Integration Module for Fake News Detection.
Handles GPT-based explanation generation, disputed classification,
and intelligent routing based on ML confidence thresholds.
"""

from .llm_handler import (
    LLMConfig,
    LLMHandler,
    HybridClassifier,
    create_llm_handler,
    create_hybrid_classifier
)

__all__ = [
    'LLMConfig',
    'LLMHandler',
    'HybridClassifier',
    'create_llm_handler',
    'create_hybrid_classifier'
]
