"""
Source module initialization for Fake News Detection System.
Advanced Techniques for False News Identification.
"""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
SRC_DIR = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

__version__ = "2.0.0"
__author__ = "Fake News Detection Team"
