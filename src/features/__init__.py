"""
Features module for Fake News Detection.
"""

from .feature_extractor import (
    FeatureConfig,
    TFIDFExtractor,
    Word2VecExtractor,
    StyleFeatureExtractor,
    BERTFeatureExtractor,
    FeatureEngineer
)

from .advanced_features import (
    ReadabilityExtractor,
    URLFeatureExtractor,
    POSTagExtractor,
    MisspellingDetector,
    ComprehensiveFeatureExtractor
)

__all__ = [
    'FeatureConfig',
    'TFIDFExtractor',
    'Word2VecExtractor', 
    'StyleFeatureExtractor',
    'BERTFeatureExtractor',
    'FeatureEngineer',
    'ReadabilityExtractor',
    'URLFeatureExtractor',
    'POSTagExtractor',
    'MisspellingDetector',
    'ComprehensiveFeatureExtractor'
]
