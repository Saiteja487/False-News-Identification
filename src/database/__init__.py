"""
Database module for Fake News Detection.
"""

from .db import (
    Base,
    Prediction,
    ModelMetric,
    FeedbackLog,
    Database,
    get_database,
    init_database
)

__all__ = [
    'Base',
    'Prediction',
    'ModelMetric',
    'FeedbackLog',
    'Database',
    'get_database',
    'init_database'
]
