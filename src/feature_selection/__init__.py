"""
Feature Selection Module for Fake News Detection.
Implements Information Gain and Sequential Forward Selection.
"""

from .selector import (
    InformationGainSelector,
    SequentialForwardSelector,
    FeatureSelectionPipeline,
    select_features
)

__all__ = [
    'InformationGainSelector',
    'SequentialForwardSelector',
    'FeatureSelectionPipeline',
    'select_features'
]
