"""
ROLE C — Testing & Validation Lead
Pytest unit test suite for LSMA unmixing algorithm validation.
"""

import os
import sys
from typing import Generator

import numpy as np
import pytest

# Ensure project root is in path for imports
sys.path.insert(0, str(os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))))

from config.settings import REFERENCE_ENDMEMBERS, NUM_BANDS
from pipeline.lsma_engine import LSMAEngine, unmix_pixel, unmix_image


@pytest.fixture
def endmembers() -> np.ndarray:
    """Fixture returning the reference endmember matrix.

    Returns:
        Numpy array of shape (10, 3) where columns are [Concrete, Canopy, Soil] signatures.
    """
    return REFERENCE_ENDMEMBERS.T.copy()


@pytest.fixture
def engine(endmembers: np.ndarray) -> LSMAEngine:
    """Fixture returning an initialized LSMAEngine.

    Args:
        endmembers: The endmember matrix.

    Returns:
        LSMAEngine instance.
    """
    return LSMAEngine(endmembers.T)


def test_unmix_pure_concrete_pixel(endmembers: np.ndarray) -> None:
    """A pixel identical to the concrete endmember should return [1.0, 0.0, 0.0]."""
    pixel = endmembers[:, 0].copy()
    fractions = unmix_pixel(pixel, endmembers)
    assert np.allclose(fractions, [1.0, 0.0, 0.0], atol=1e-5)


def test_unmix_pure_canopy_pixel(endmembers: np.ndarray) -> None:
    """A pixel identical to the canopy endmember should return [0.0, 1.0, 0.0]."""
    pixel = endmembers[:, 1].copy()
    fractions = unmix_pixel(pixel, endmembers)
    assert np.allclose(fractions, [0.0, 1.0, 0.0], atol=1e-5)


def test_unmix_pure_soil_pixel(endmembers: np.ndarray) -> None:
    """A pixel identical to the soil endmember should return [0.0, 0.0, 1.0]."""
    pixel = endmembers[:, 2].copy()
    fractions = unmix_pixel(pixel, endmembers)
    assert np.allclose(fractions, [0.0, 0.0, 1.0], atol=1e-5)


def test_unmix_known_mixture(endmembers: np.ndarray) -> None:
    """A pixel mixed as 30% concrete, 50% canopy, 20% soil should unmix to the same.

    Args:
        endmembers: The endmember matrix.
    """
    true_fractions = np.array([0.3, 0.5, 0.2], dtype=np.float64)
    pixel = endmembers @ true_fractions
    fractions = unmix_pixel(pixel, endmembers)
    assert np.allclose(fractions, true_fractions, atol=0.05)


def test_fractions_sum_to_one(endmembers: np.ndarray) -> None:
    """Any valid random pixel must produce fractions summing to 1.0.

    Args:
        endmembers: The endmember matrix.
    """
    rng = np.random.default_rng(seed=42)
    for _ in range(50):
        pixel = rng.uniform(0, 5000, size=(NUM_BANDS,))
        fractions = unmix_pixel(pixel, endmembers)
        assert np.isclose(np.sum(fractions), 1.0, atol=1e-9)


def test_fractions_non_negative(endmembers: np.ndarray) -> None:
    """No fraction may be negative.

    Args:
        endmembers: The endmember matrix.
    """
    rng = np.random.default_rng(seed=42)
    for _ in range(50):
        pixel = rng.uniform(-1000, 5000, size=(NUM_BANDS,))
        fractions = unmix_pixel(pixel, endmembers)
        assert np.all(fractions >= 0.0)


def test_image_array_shape(endmembers: np.ndarray) -> None:
    """unmix_image output shape should be (3, rows, cols) given (10, rows, cols) input.

    Args:
        endmembers: The endmember matrix.
    """
    rows, cols = 15, 20
    rng = np.random.default_rng(seed=42)
    image_array = rng.uniform(0, 4000, size=(NUM_BANDS, rows, cols))
    output = unmix_image(image_array, endmembers)
    assert output.shape == (3, rows, cols)


def test_soil_not_misclassified_as_concrete(endmembers: np.ndarray) -> None:
    """A dry barren soil pixel (high SWIR, low NDVI) must yield concrete_frac < 0.25.

    This ensures we minimize false-positive urban encroachment alerts from dry soils.

    Args:
        endmembers: The endmember matrix.
    """
    # Create a dry barren soil pixel using the soil endmember signature with some added noise
    # specifically biased towards dry soil profiles (elevated SWIR, low visible/NIR)
    rng = np.random.default_rng(seed=42)
    soil_base = endmembers[:, 2].copy()
    
    # Let's add slight variations while preserving the soil profile
    noise = rng.normal(0, 50, size=soil_base.shape)
    soil_pixel = np.clip(soil_base + noise, 0, None)
    
    fractions = unmix_pixel(soil_pixel, endmembers)
    concrete_frac = fractions[0]
    
    assert concrete_frac < 0.25, f"Dry soil misclassified as concrete! concrete_frac={concrete_frac:.4f}"
