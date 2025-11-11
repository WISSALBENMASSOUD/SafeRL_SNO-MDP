"""
U-TRAX-ICS: Unsupervised Online Learning IDS for Industrial Control Systems
A phase-aware, risk-controlled, explainable intrusion detection system for SWaT dataset.
"""

__version__ = "1.0.0"
__author__ = "U-TRAX-ICS Team"

from .pipeline.streaming_pipeline import StreamingPipeline

__all__ = ["StreamingPipeline"]
