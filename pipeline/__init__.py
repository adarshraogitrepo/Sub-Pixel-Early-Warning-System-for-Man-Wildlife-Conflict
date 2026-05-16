"""
Bannerghatta ESZ — Pipeline Package

Core processing modules for the Sub-Pixel Early Warning System:
- gee_extractor: Google Earth Engine data acquisition
- lsma_engine: Linear Spectral Mixture Analysis unmixing
- change_detection: Multi-temporal fractional change analysis
- conflict_geocoder: Elephant conflict event dataset builder
"""

from pipeline.gee_extractor import GEEExtractor
from pipeline.lsma_engine import LSMAEngine
from pipeline.change_detection import ChangeDetector
from pipeline.conflict_geocoder import ConflictGeocoder

__all__ = [
    "GEEExtractor",
    "LSMAEngine",
    "ChangeDetector",
    "ConflictGeocoder",
]
