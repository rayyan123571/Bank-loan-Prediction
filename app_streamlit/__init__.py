"""
Bank Personal Loan Prediction Web Application
Package initialization
"""

__version__ = "1.0.0"
__author__ = "ML Team"
__description__ = "Production-grade Streamlit application for bank loan prediction"

from .utils import (
    ModelLoader,
    PredictionEngine,
    DataValidator,
    ResultFormatter,
    RiskAnalysis,
    create_summary_stats,
)
from .config import *

__all__ = [
    "ModelLoader",
    "PredictionEngine",
    "DataValidator",
    "ResultFormatter",
    "RiskAnalysis",
    "create_summary_stats",
]
