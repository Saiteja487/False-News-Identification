"""
Political Sensitivity Detection Module.

Rule-based heuristic layer that detects politically sensitive, opinion-heavy,
or controversial content where a binary Fake/Real decision is not sufficient.
"""

from .detector import PoliticalSensitivityDetector, SensitivityResult

__all__ = ['PoliticalSensitivityDetector', 'SensitivityResult']
