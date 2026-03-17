"""
Explainability module for Fake News Detection.
"""

from .explainer import (
    ExplanationResult,
    SHAPExplainer,
    LIMEExplainer,
    SimpleWordImportance,
    ModelExplainer,
    create_explainer,
    SHAP_AVAILABLE,
    LIME_AVAILABLE
)

__all__ = [
    'ExplanationResult',
    'SHAPExplainer',
    'LIMEExplainer',
    'SimpleWordImportance',
    'ModelExplainer',
    'create_explainer',
    'SHAP_AVAILABLE',
    'LIME_AVAILABLE'
]
