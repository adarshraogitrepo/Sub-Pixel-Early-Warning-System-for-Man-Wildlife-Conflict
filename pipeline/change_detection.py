"""
ROLE D (partial) — Change Detection Module
Multi-temporal fractional change analysis between 2021 and 2026.

Computes the difference in fractional abundance cubes and identifies
concrete-growth hotspot pixels that indicate new encroachment.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    CHANGE_CONCRETE_THRESHOLD, CHANGE_TOP_HOTSPOTS, PROCESSED_DIR,
)

logger = logging.getLogger(__name__)


class ChangeDetector:
    """Multi-temporal fractional change detection engine.

    Compares fractional abundance cubes from two time periods to identify
    pixels with significant concrete growth — the primary indicator of
    new encroachment in the Bannerghatta ESZ.

    Attributes:
        fractions_t1: Fractional cube for period 1, shape (3, rows, cols).
        fractions_t2: Fractional cube for period 2, shape (3, rows, cols).
        change_matrix: Difference matrix (t2 - t1), shape (3, rows, cols).
    """

    def __init__(
        self,
        fractions_t1: np.ndarray,
        fractions_t2: np.ndarray,
    ) -> None:
        """Initialize the change detector with two fractional cubes.

        Args:
            fractions_t1: Fractional abundance cube for period 1 (e.g., 2021).
                Shape: (3, rows, cols).
            fractions_t2: Fractional abundance cube for period 2 (e.g., 2026).
                Shape: (3, rows, cols).

        Raises:
            ValueError: If the two cubes have different shapes.
        """
        if fractions_t1.shape != fractions_t2.shape:
            raise ValueError(
                f"Shape mismatch: t1={fractions_t1.shape}, t2={fractions_t2.shape}"
            )

        self.fractions_t1 = fractions_t1
        self.fractions_t2 = fractions_t2
        self.change_matrix: Optional[np.ndarray] = None
        self._hotspot_mask: Optional[np.ndarray] = None
        self._concrete_growth: Optional[np.ndarray] = None

        logger.info(
            "ChangeDetector initialized. Image shape: %s", fractions_t1.shape
        )

    def compute_change(self) -> np.ndarray:
        """Compute the fractional change matrix between two time periods.

        Returns:
            Change matrix of shape (3, rows, cols). Positive values in
            channel 0 (concrete) indicate new encroachment.
        """
        self.change_matrix = self.fractions_t2 - self.fractions_t1
        self._concrete_growth = self.change_matrix[0, :, :]

        logger.info(
            "Change matrix computed. Concrete growth — "
            "mean: %.4f, max: %.4f, min: %.4f",
            np.mean(self._concrete_growth),
            np.max(self._concrete_growth),
            np.min(self._concrete_growth),
        )
        return self.change_matrix

    def get_hotspots(
        self, threshold: float = CHANGE_CONCRETE_THRESHOLD,
    ) -> Tuple[np.ndarray, List[Tuple[int, int, float]]]:
        """Identify hotspot pixels where concrete growth exceeds threshold.

        Args:
            threshold: Minimum concrete fraction growth to flag as hotspot.
                Default: 0.10 (10% growth).

        Returns:
            Tuple of:
            - hotspot_mask: Boolean array shape (rows, cols), True at hotspots.
            - top_hotspots: List of (row, col, growth_value) tuples for the
              top-N hotspot pixels, sorted by growth descending.

        Raises:
            RuntimeError: If compute_change() has not been called.
        """
        if self._concrete_growth is None:
            raise RuntimeError("Call compute_change() first.")

        self._hotspot_mask = self._concrete_growth > threshold
        hotspot_count = int(np.sum(self._hotspot_mask))

        logger.info(
            "Hotspot detection (threshold=%.2f): %d pixels flagged (%.2f%%)",
            threshold, hotspot_count,
            100.0 * hotspot_count / self._concrete_growth.size,
        )

        # Get top hotspot coordinates sorted by growth value
        hotspot_rows, hotspot_cols = np.where(self._hotspot_mask)
        growth_values = self._concrete_growth[hotspot_rows, hotspot_cols]

        sorted_indices = np.argsort(growth_values)[::-1]
        top_n = min(CHANGE_TOP_HOTSPOTS, len(sorted_indices))

        top_hotspots = [
            (
                int(hotspot_rows[sorted_indices[i]]),
                int(hotspot_cols[sorted_indices[i]]),
                float(growth_values[sorted_indices[i]]),
            )
            for i in range(top_n)
        ]

        for rank, (r, c, val) in enumerate(top_hotspots, 1):
            logger.info("Hotspot #%d: pixel (%d, %d), growth = +%.4f", rank, r, c, val)

        return self._hotspot_mask, top_hotspots

    def export_change_raster(self, filepath: Optional[str] = None) -> str:
        """Save the change matrix as a .npy file.

        Args:
            filepath: Output path. Defaults to data/processed/change_matrix.npy.

        Returns:
            The path to the saved file.

        Raises:
            RuntimeError: If compute_change() has not been called.
        """
        if self.change_matrix is None:
            raise RuntimeError("Call compute_change() first.")

        if filepath is None:
            filepath = str(PROCESSED_DIR / "change_matrix.npy")

        filepath = str(Path(filepath))
        np.save(filepath, self.change_matrix)
        logger.info("Change matrix saved to: %s", filepath)
        return filepath

    def get_concrete_growth_map(self) -> np.ndarray:
        """Return the concrete growth layer from the change matrix.

        Returns:
            2D array shape (rows, cols) — positive = new concrete.

        Raises:
            RuntimeError: If compute_change() has not been called.
        """
        if self._concrete_growth is None:
            raise RuntimeError("Call compute_change() first.")
        return self._concrete_growth

    def get_summary_stats(self) -> dict:
        """Get summary statistics for the change detection results.

        Returns:
            Dict with concrete, canopy, soil change statistics.
        """
        if self.change_matrix is None:
            raise RuntimeError("Call compute_change() first.")

        labels = ["concrete", "canopy", "soil"]
        stats = {}
        for i, label in enumerate(labels):
            layer = self.change_matrix[i]
            stats[label] = {
                "mean_change": float(np.mean(layer)),
                "max_growth": float(np.max(layer)),
                "max_loss": float(np.min(layer)),
                "std": float(np.std(layer)),
            }
        return stats
