"""
Evaluation Module for Fake News Detection.
Provides comprehensive model evaluation, comparison, and visualization.
"""

from .evaluator import (
    ModelEvaluator,
    CrossValidator,
    ModelComparator,
    evaluate_model,
    compare_models
)

__all__ = [
    'ModelEvaluator',
    'CrossValidator',
    'ModelComparator',
    'evaluate_model',
    'compare_models'
]
